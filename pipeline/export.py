"""Turn the walk-forward model output into ml.json for the Gridiron ML dashboard.

Edge probabilities are *calibrated on the out-of-sample backtest*, not taken from the raw model:
  - spread: logistic fit of "pick won" on the gap, then KEY-NUMBER adjusted: the value of getting
    -2.5 instead of -3 (or the risk of a push at -3) comes from the historical distribution of final
    margins, so the line shop prices each book's own half-point correctly.
  - total: logistic fit of "pick won" on the size of the model-vs-line gap
  - moneyline: logistic fit of home win on logit(market) + logit(model)
so the EV numbers reflect how often edges of that size actually cashed 2006-2025.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"


def american_prob(o):
    o = np.asarray(o, float)
    o = np.where(o == 0, -110, o)
    return np.where(o > 0, 100 / (o + 100), -o / (-o + 100))


def payout(o):
    o = np.asarray(o, float)
    return np.where(o > 0, o / 100, 100 / -o)


class KeySpread:
    """Half-point value from key numbers. NFL margins pile up on 3, 7, 10, 6, 14..., so moving from -2.5 to -3
    or -3.5 is worth far more than moving from -5 to -5.5. The model's edge itself still comes from the
    backtest calibration (how often gaps of this size cashed); this class only prices the difference
    between the consensus line and whatever line a given book offers, plus the chance of a push."""

    def __init__(self, games: pd.DataFrame, bw: float = 0.75):
        g = games[games.result.notna() & games.spread_line.notna()]
        self.S, self.R, self.bw = g.spread_line.to_numpy(float), g.result.to_numpy(float), bw

    def probs(self, mu, line):
        """P(home covers), P(push) for a game the market prices at mu (nfldata convention: expected home
        margin; home covers if result > line), from historical games with a closing spread near mu."""
        w = np.exp(-0.5 * ((self.S - mu) / self.bw) ** 2)
        tw = w.sum()
        return float((w * (self.R > line)).sum() / tw), float((w * (self.R == line)).sum() / tw)

    def side(self, p_cal, consensus, line, home):
        """(p_win, p_push) betting home (home=True) or away at `line`, given p_cal = calibrated win prob
        (pushes excluded) at the consensus line."""
        hw_c, pp_c = self.probs(consensus, consensus)
        hw_l, pp_l = self.probs(consensus, line)
        if home:
            shift = hw_l - hw_c
        else:
            shift = (1 - hw_l - pp_l) - (1 - hw_c - pp_c)
        pw = float(np.clip(p_cal * (1 - pp_c) + shift, 0.01, 0.99 - pp_l))
        return pw, pp_l


def ev_push(p_win, p_push, odds):
    return 100 * (p_win * float(payout(odds)) - (1 - p_win - p_push))


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def r(x, n=1):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


def main():
    pr = pd.read_parquet(OUT / "predictions.parquet")
    rep = json.loads((OUT / "report.json").read_text())
    current = int(pr.season.max())
    done = pr[pr.result.notna()].copy()
    hist = done[done.season < current].copy()

    for c, d in (("home_spread_odds", -110), ("away_spread_odds", -110), ("over_odds", -110), ("under_odds", -110)):
        pr[c] = pr[c].fillna(d)
        hist[c] = hist[c].fillna(d)

    # ---- calibrators ---------------------------------------------------------------------------
    sp = hist[(hist.result != hist.spread_line)]
    gap = (sp.pred_margin - sp.spread_line).abs().to_numpy()
    won = np.where(sp.pred_margin > sp.spread_line, sp.result > sp.spread_line, sp.result < sp.spread_line)
    cal_sp = LogisticRegression().fit(gap.reshape(-1, 1), won.astype(int))
    key = KeySpread(pd.read_parquet(ROOT / "data" / "games.parquet"))

    to = hist[(hist.total != hist.total_line)]
    gap_t = (to.pred_total - to.total_line).abs().to_numpy()
    won_t = np.where(to.pred_total > to.total_line, to.total > to.total_line, to.total < to.total_line)
    cal_to = LogisticRegression().fit(gap_t.reshape(-1, 1), won_t.astype(int))

    def mkt_home(df):
        ph, pa = american_prob(df.home_moneyline), american_prob(df.away_moneyline)
        return ph / (ph + pa)

    ml = hist[hist.home_moneyline.notna() & hist.away_moneyline.notna() & (hist.result != 0)].copy()
    ml["mkt"] = mkt_home(ml)
    X = np.c_[logit(ml.mkt), logit(ml.p_home)]
    cal_ml = LogisticRegression(C=100).fit(X, (ml.result > 0).astype(int))

    # ---- calibration table (model win prob vs reality) -----------------------------------------
    ml["bin"] = pd.cut(ml.p_home, np.linspace(0, 1, 11))
    calib = (ml.groupby("bin", observed=True)
               .agg(pred=("p_home", "mean"), mkt=("mkt", "mean"), actual=("result", lambda s: (s > 0).mean()), n=("p_home", "size"))
               .reset_index(drop=True))
    calib = [{k: r(v, 3) if k != "n" else int(v) for k, v in row.items()} for row in calib.to_dict("records")]

    # ---- cumulative units by season, edge >= 3 -------------------------------------------------
    def pnl_spread(df, thr=3):
        e = df.pred_margin - df.spread_line
        home = e > 0
        cov = np.sign(df.result - df.spread_line)
        w = np.where(home, cov > 0, cov < 0)
        odds = np.where(home, df.home_spread_odds, df.away_spread_odds)
        p = np.where(cov == 0, 0, np.where(w, payout(odds), -1))
        return pd.Series(np.where(e.abs() >= thr, p, 0), index=df.index)

    def pnl_total(df, thr=3):
        e = df.pred_total - df.total_line
        over = e > 0
        side = np.sign(df.total - df.total_line)
        w = np.where(over, side > 0, side < 0)
        odds = np.where(over, df.over_odds, df.under_odds)
        p = np.where(side == 0, 0, np.where(w, payout(odds), -1))
        return pd.Series(np.where(e.abs() >= thr, p, 0), index=df.index)

    hist["u_sp"], hist["u_to"] = pnl_spread(hist), pnl_total(hist)
    by = hist.groupby("season")[["u_sp", "u_to"]].sum()
    curve = [{"season": int(s), "spread": r(a), "total": r(b), "spread_cum": r(ca), "total_cum": r(cb)}
             for s, a, b, ca, cb in zip(by.index, by.u_sp, by.u_to, by.u_sp.cumsum(), by.u_to.cumsum())]

    # ---- game cards ------------------------------------------------------------------------------
    def card(g):
        sl, tl = g.spread_line, g.total_line
        e_sp = g.pred_margin - sl if pd.notna(sl) else np.nan
        e_to = g.pred_total - tl if pd.notna(tl) else np.nan
        o = {
            "id": g.game_id, "week": int(g.week), "type": g.game_type, "day": str(g.gameday)[:10], "weekday": g.weekday,
            "time": g.gametime, "home": g.home_team, "away": g.away_team,
            "home_qb": g.home_qb_name, "away_qb": g.away_qb_name, "stadium": g.stadium, "roof": g.roof,
            "pred_home": r(g.pred_home), "pred_away": r(g.pred_away), "margin": r(g.pred_margin), "total": r(g.pred_total),
            "p_home": r(g.p_home, 3), "spread_line": r(sl), "total_line": r(tl),
            "home_ml": r(g.home_moneyline, 0), "away_ml": r(g.away_moneyline, 0),
            "home_sp_odds": r(g.home_spread_odds, 0), "away_sp_odds": r(g.away_spread_odds, 0),
            "over_odds": r(g.over_odds, 0), "under_odds": r(g.under_odds, 0),
            "home_score": r(g.home_score, 0), "away_score": r(g.away_score, 0), "final": bool(pd.notna(g.result)),
            "bets": [],
        }
        if pd.notna(e_sp) and abs(e_sp) >= 0.5:
            home = e_sp > 0
            pw, pp = key.side(float(cal_sp.predict_proba([[abs(e_sp)]])[0, 1]), sl, sl, home)
            p = pw / (1 - pp)                                   # win prob, excluding pushes
            odds = g.home_spread_odds if home else g.away_spread_odds
            team = g.home_team if home else g.away_team
            line = sl if home else -sl  # nfldata spread_line = expected home margin; bet line is minus that for the home side
            o["bets"].append({"market": "Spread", "pick": f"{team} {(-line):+g}" if line else f"{team} PK", "edge": r(abs(e_sp)),
                              "unit": "pts", "prob": r(p, 3), "push": r(pp, 3), "odds": r(odds, 0),
                              "ev": r(ev_push(pw, pp, odds), 1)})
            if o["final"]:
                cov = np.sign(g.result - sl)
                o["bets"][-1]["result"] = "P" if cov == 0 else ("W" if (cov > 0) == home else "L")
        if pd.notna(e_to) and abs(e_to) >= 0.5:
            over = e_to > 0
            p = float(cal_to.predict_proba([[abs(e_to)]])[0, 1])
            odds = g.over_odds if over else g.under_odds
            o["bets"].append({"market": "Total", "pick": f"{'Over' if over else 'Under'} {tl:g}", "edge": r(abs(e_to)),
                              "unit": "pts", "prob": r(p, 3), "odds": r(odds, 0),
                              "ev": r(100 * (p * float(payout(odds)) - (1 - p)), 1)})
            if o["final"]:
                s = np.sign(g.total - tl)
                o["bets"][-1]["result"] = "P" if s == 0 else ("W" if (s > 0) == over else "L")
        if pd.notna(g.home_moneyline) and pd.notna(g.away_moneyline):
            mk = float(mkt_home(pd.DataFrame([g]))[0])
            fair = float(cal_ml.predict_proba([[logit(mk), logit(g.p_home)]])[0, 1])
            o["mkt_home"] = r(mk, 3)
            o["fair_home"] = r(fair, 3)
            home = fair > mk
            p = fair if home else 1 - fair
            odds = g.home_moneyline if home else g.away_moneyline
            o["bets"].append({"market": "Moneyline", "pick": f"{g.home_team if home else g.away_team} ML",
                              "edge": r(100 * abs(fair - mk)), "unit": "%", "prob": r(p, 3), "odds": r(odds, 0),
                              "ev": r(100 * (p * float(payout(odds)) - (1 - p)), 1)})
            if o["final"] and g.result != 0:
                o["bets"][-1]["result"] = "W" if (g.result > 0) == home else "L"
        return o

    season = pr[pr.season == current].sort_values(["gameday", "gametime", "game_id"])
    upcoming = season[season.result.isna()]
    next_week = int(upcoming.week.min()) if len(upcoming) else None
    cards = [card(g) for g in season.itertuples(index=False)]

    # YTD record of the model's own picks this season (same rules as the backtest: edge >= 3 / >= 3 / >= 5%)
    ytd = {}
    for mk, thr in (("Spread", 3), ("Total", 3), ("Moneyline", 5)):
        res = [b for c in cards if c["final"] for b in c["bets"] if b["market"] == mk and b["edge"] >= thr and "result" in b]
        units = 0.0
        for b in res:
            units += 0 if b["result"] == "P" else (float(payout(b["odds"])) if b["result"] == "W" else -1)
        ytd[mk] = {"w": sum(b["result"] == "W" for b in res), "l": sum(b["result"] == "L" for b in res),
                   "p": sum(b["result"] == "P" for b in res), "units": round(units, 2)}

    out = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "season": current, "next_week": next_week,
        "data_through": str(done.gameday.max())[:10],
        "train_games": int(pd.read_parquet(ROOT / "data" / "games.parquet").query("is_final").shape[0]), "first_season": 1999,
        "metrics": rep["metrics"], "backtest": rep["backtest"], "ats_by_season": rep["ats_by_season"],
        "importance": rep["importance"], "split": rep.get("split"), "calibration": calib, "curve": curve,
        "edge_curve": {
            "spread": [{"edge": e, "prob": r(cal_sp.predict_proba([[e]])[0, 1], 3)} for e in range(0, 9)],
            "total": [{"edge": e, "prob": r(cal_to.predict_proba([[e]])[0, 1], 3)} for e in range(0, 9)],
        },
        "games": cards, "ytd": ytd,
    }
    # ---- closing line value: did the market move toward our flagged plays after we posted them? --------
    import picks_log  # noqa: E402  (same folder)
    log = picks_log.load()
    n_new = picks_log.update(log, cards, datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"))
    picks_log.save(log)
    gms = pd.read_parquet(ROOT / "data" / "games.parquet")
    out["clv"] = picks_log.clv(log, gms)
    # the season record is graded on the frozen posted plays, so it never shifts when the model changes
    allg = picks_log.graded(log, gms)
    out["record"] = [q for q in allg if q["market"] != "SU"]
    su = [q for q in allg if q["market"] == "SU"]
    out["record_su"] = {"w": sum(q["result"] == "W" for q in su), "l": sum(q["result"] == "L" for q in su),
                        "first_week": min((q["week"] for q in su), default=None)}
    rec = {}
    for mk in ("Spread", "Total", "Moneyline"):
        z = [q for q in out["record"] if q["market"] == mk]
        rec[mk] = {"w": sum(q["result"] == "W" for q in z), "l": sum(q["result"] == "L" for q in z),
                   "p": sum(q["result"] == "P" for q in z), "units": round(sum(q["units"] for q in z), 2)}
    out["ytd"] = rec
    print(f"record (posted plays): {rec}")

    # ---- hindsight test: TODAY's model over every 2026 game (trained only on 2025 and earlier, pre-game
    #      features, graded at nflverse closing lines). Not what was posted; shows how the current model would have done.
    thr = {"Spread": 3, "Total": 3, "Moneyline": 5}
    wk = {}
    for c in cards:
        if not c["final"]:
            continue
        w = wk.setdefault(c["week"], {"week": c["week"], **{m: {"w": 0, "l": 0, "p": 0, "units": 0.0} for m in (*thr, "SU")}})
        if c["home_score"] != c["away_score"] and c["p_home"] is not None:
            w["SU"]["w" if (c["home_score"] > c["away_score"]) == (c["p_home"] >= .5) else "l"] += 1
        for b in c["bets"]:
            if b["edge"] is None or b["edge"] < thr[b["market"]] or "result" not in b:
                continue
            x = w[b["market"]]
            x[{"W": "w", "L": "l", "P": "p"}[b["result"]]] += 1
            x["units"] += 0 if b["result"] == "P" else (float(payout(b["odds"])) if b["result"] == "W" else -1)
    weeks = [wk[k] for k in sorted(wk)]
    tot = {m: {k: sum(w[m][k] for w in weeks) for k in ("w", "l", "p", "units")} for m in (*thr, "SU")}
    for d in [w for w in weeks] + [tot]:
        for m in (*thr, "SU"):
            d[m]["units"] = round(d[m]["units"], 2)
    out["season_sim"] = {"weeks": weeks, "total": tot}
    print(f"hindsight 2026 (current model): {tot}")
    print(f"picks log: {len(log)} plays ({n_new} new); CLV {out['clv']['summary']}")

    # ---- line shopping: model vs every sportsbook's own line and price -----------------------------
    bo_path = ROOT / "raw" / "book_odds.json"
    if bo_path.exists():
        bo = json.loads(bo_path.read_text())
        open_games = {f"{g.away_team}@{g.home_team}": g for g in upcoming.itertuples(index=False)}
        shop = []
        for row in bo["rows"]:
            g = open_games.get(row["game"])
            if g is None:
                continue
            a, h = row["game"].split("@")
            if row.get("home_spread") is not None:
                e = g.pred_margin + row["home_spread"]           # >0: home covers by e points in the model
                home = e > 0
                price = row["home_sp_price"] if home else row["away_sp_price"]
                line = row["home_spread"] if home else -row["home_spread"]
                vegas = g.spread_line if pd.notna(g.spread_line) else -row["home_spread"]
                gap_c = g.pred_margin - vegas                                   # model edge vs consensus...
                p_cal = float(cal_sp.predict_proba([[abs(gap_c)]])[0, 1])
                p_cal = p_cal if (gap_c > 0) == home else 1 - p_cal
                pw, pp = key.side(p_cal, vegas, -row["home_spread"], home)      # ...priced at this book's line
                p = pw / (1 - pp)
                shop.append({"game": row["game"], "week": int(g.week), "day": str(g.gameday)[:10], "market": "Spread",
                             "side": h if home else a, "pick": f"{h if home else a} {line:+g}" if line else f"{h if home else a} PK",
                             "line": line, "book": row["book"], "price": price, "edge": r(abs(e)), "prob": r(p, 3),
                             "push": r(pp, 3), "ev": r(ev_push(pw, pp, price), 1)})
            if row.get("total") is not None:
                e = g.pred_total - row["total"]
                over = e > 0
                price = row["over_price"] if over else row["under_price"]
                p = float(cal_to.predict_proba([[abs(e)]])[0, 1])
                shop.append({"game": row["game"], "week": int(g.week), "day": str(g.gameday)[:10], "market": "Total",
                             "side": "Over" if over else "Under", "pick": f"{'Over' if over else 'Under'} {row['total']:g}",
                             "line": row["total"], "book": row["book"], "price": price, "edge": r(abs(e)), "prob": r(p, 3),
                             "ev": r(100 * (p * float(payout(price)) - (1 - p)), 1)})
            if row.get("home_ml") is not None and pd.notna(g.home_moneyline):
                mk = float(mkt_home(pd.DataFrame([g]))[0])
                fair = float(cal_ml.predict_proba([[logit(mk), logit(g.p_home)]])[0, 1])
                home = fair > mk
                price = row["home_ml"] if home else row["away_ml"]
                p = fair if home else 1 - fair
                shop.append({"game": row["game"], "week": int(g.week), "day": str(g.gameday)[:10], "market": "Moneyline",
                             "side": h if home else a, "pick": f"{h if home else a} ML", "line": None, "book": row["book"],
                             "price": price, "edge": r(100 * abs(fair - mk)), "prob": r(p, 3),
                             "ev": r(100 * (p * float(payout(price)) - (1 - p)), 1)})
        out["shop"] = {"fetched_at": bo.get("fetched_at"), "source": bo.get("source"),
                       "books": sorted({x["book"] for x in bo["rows"]}), "rows": shop}

    teams = pd.read_csv(ROOT / "raw" / "teams.csv")
    out["teams"] = {t: {"name": n, "color": c} for t, n, c in zip(teams.team, teams.team_name, teams.color)}
    def clean(v):
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, list):
            return [clean(x) for x in v]
        if isinstance(v, float) and not np.isfinite(v):
            return None
        return v
    (OUT / "ml.json").write_text(json.dumps(clean(out), separators=(",", ":"), allow_nan=False))
    print("ml.json:", len(cards), "games; next week", next_week, "; ytd", ytd)


if __name__ == "__main__":
    main()
