"""Pre-game feature engineering for every NFL game since 1999.

Every feature for a game is computed ONLY from games played before it
(no leakage): exponentially-weighted team efficiency that carries across
seasons with regression to the mean, quarterback form, Elo, rest, weather,
and injury-adjusted lineup strength.

Accuracy upgrades (Dec 2026), each switchable with an env var for ablation tests:
  GARBAGE_W   weight on garbage-time plays (2nd half, win prob <10% or >90%). 1 = off.
  OPP_ADJ     1 = schedule-adjust efficiency (credit offenses for facing good defenses and vice versa)
  QB_GAP      a QB with little history is shrunk toward league average MINUS this (EPA/dropback),
              so backups aren't treated as average starters
  inj_*       injuries split by position group, Out/Doubtful/Questionable weighted by how often they sit
  coach_new   first season with a new head coach
  hfa_pts     home-field advantage estimated from the last ~3 seasons instead of a fixed constant
  forecast    upcoming games use a weather forecast (raw/forecast.json, from weather.py)

Output: data/team_games.parquet  (one row per team per game, team vs opponent)
        data/games.parquet       (one row per game with Vegas lines + results)
"""
from __future__ import annotations

import math
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "raw", ROOT / "data"
OUT.mkdir(exist_ok=True)
FRANCHISE = {"OAK": "LV", "SD": "LAC", "STL": "LA"}

HALF_LIFE = 8            # games; recent games count more
DECAY = 0.5 ** (1 / HALF_LIFE)
SEASON_CARRY = 0.45      # share of last season's evidence kept into the new season
PRIOR_WEIGHT = 4         # pseudo-games of league average blended into every rate
GARBAGE_W = float(os.environ.get("GARBAGE_W", "1.0"))   # tested 0.25 and 0.6: both hurt accuracy, so off
OPP_ADJ = int(os.environ.get("OPP_ADJ", "1"))
QB_GAP = float(os.environ.get("QB_GAP", "0.0"))   # tested 0.10: no gain (qb_exp already captures it)
QB_PRIOR_DB = 150        # dropbacks of prior behind every QB rating
RETRACTABLE = ("ATL97", "DAL00", "HOU00", "IND00", "PHO00")
HFA_GAMES = 768          # ~3 seasons of games for the rolling home-field estimate

PBP_COLS = ["game_id", "season", "week", "season_type", "posteam", "defteam", "home_team", "away_team",
            "play_type", "pass", "rush", "qb_dropback", "epa", "success", "yards_gained", "sack",
            "interception", "fumble_lost", "down", "yardline_100", "third_down_converted",
            "third_down_failed", "pass_oe", "passer_player_id", "passer_player_name",
            "fixed_drive", "fixed_drive_result", "posteam_score", "posteam_score_post",
            "penalty", "penalty_team", "penalty_yards", "special_teams_play", "touchdown", "wp", "qtr"]


# ------------------------------------------------------------------ 1. play-by-play -> team-game stats
def team_game_stats() -> tuple[pd.DataFrame, pd.DataFrame]:
    off_rows, qb_rows = [], []
    for f in sorted(RAW.glob("pbp_*.parquet")):
        avail = pd.read_parquet(f, columns=None).columns
        cols = [c for c in PBP_COLS if c in avail]
        p = pd.read_parquet(f, columns=cols)
        for c in set(PBP_COLS) - set(cols):
            p[c] = np.nan
        p = p[p.season_type.isin(["REG", "POST"])]

        scr = p[((p["pass"] == 1) | (p["rush"] == 1)) & p.epa.notna() & p.posteam.notna()
                & ~p.play_type.isin(["qb_kneel", "qb_spike", "no_play"])].copy()
        scr["is_pass"] = (scr["pass"] == 1).astype(float)
        scr["is_rush"] = 1 - scr.is_pass
        scr["early"] = scr.down.isin([1, 2]).astype(float)
        scr["third"] = (scr.down == 3).astype(float)
        scr["explosive"] = (((scr.is_pass == 1) & (scr.yards_gained >= 20))
                            | ((scr.is_rush == 1) & (scr.yards_gained >= 10))).astype(float)
        scr["dropback"] = scr.qb_dropback.fillna(scr.is_pass)
        for c in ("success", "sack", "interception", "fumble_lost", "third_down_converted", "pass_oe"):
            scr[c] = scr[c].fillna(0)
        # garbage time: once the game is decided, offenses and defenses play differently -> downweight
        garbage = (scr.qtr >= 3) & ((scr.wp < 0.10) | (scr.wp > 0.90))
        gw = np.where(garbage, GARBAGE_W, 1.0)
        n_raw = scr.groupby(["game_id", "posteam"]).size()
        raw = scr.groupby(["game_id", "posteam"]).agg(epa_raw=("epa", "sum"), sacks_raw=("sack", "sum"),
                                                     int_raw=("interception", "sum"), fum_raw=("fumble_lost", "sum"))
        scr["ip"], scr["ir"], scr["ie"] = scr.is_pass, scr.is_rush, scr.early   # unweighted masks for products
        for c in ("epa", "is_pass", "is_rush", "early", "third", "explosive", "dropback", "success", "sack",
                  "interception", "fumble_lost", "third_down_converted", "pass_oe"):
            scr[c] = scr[c] * gw
        scr["w"] = gw
        g = scr.groupby(["game_id", "posteam"])
        a = pd.DataFrame({
            "plays": g.w.sum(), "plays_raw": n_raw,
            "epa": g.epa.sum(),
            "pass_plays": g.is_pass.sum(), "pass_epa": g.apply(lambda d: (d.epa * d.ip).sum(), include_groups=False),
            "rush_plays": g.is_rush.sum(), "rush_epa": g.apply(lambda d: (d.epa * d.ir).sum(), include_groups=False),
            "success": g.success.sum(),
            "explosive": g.explosive.sum(),
            "dropbacks": g.dropback.sum(), "sacks": g.sack.sum(),
            "giveaways": g.interception.sum() + g.fumble_lost.sum(),
            "early_plays": g.early.sum(), "early_epa": g.apply(lambda d: (d.epa * d.ie).sum(), include_groups=False),
            "third_att": g.third.sum(), "third_conv": g.third_down_converted.sum(),
            "proe": g.pass_oe.sum(),
        }).join(raw).reset_index().rename(columns={"posteam": "team"})
        a["give_raw"] = a.pop("int_raw") + a.pop("fum_raw")

        # drives: points per drive and red zone TD rate
        d = p[p.posteam.notna() & p.fixed_drive.notna()].groupby(["game_id", "fixed_drive", "posteam"]).agg(
            res=("fixed_drive_result", "last"), s0=("posteam_score", "min"), s1=("posteam_score_post", "max"),
            yl=("yardline_100", "min")).reset_index()
        d["pts"] = (d.s1 - d.s0).clip(0, 8).fillna(0)
        d["rz"] = (d.yl <= 20).astype(float)
        d["rz_td"] = ((d.yl <= 20) & (d.res == "Touchdown")).astype(float)
        dd = d.groupby(["game_id", "posteam"]).agg(drives=("pts", "size"), drive_pts=("pts", "sum"),
                                                   rz_trips=("rz", "sum"), rz_tds=("rz_td", "sum")).reset_index()
        a = a.merge(dd.rename(columns={"posteam": "team"}), on=["game_id", "team"], how="left")

        # special teams EPA (kicking/punting/returns, credited to the possession team)
        st = p[(p.special_teams_play == 1) & p.epa.notna() & p.posteam.notna()]
        stt = st.groupby(["game_id", "posteam"]).epa.sum().rename("st_epa").reset_index().rename(columns={"posteam": "team"})
        a = a.merge(stt, on=["game_id", "team"], how="left")
        # penalties committed
        pen = p[(p.penalty == 1) & p.penalty_team.notna()].groupby(["game_id", "penalty_team"]).penalty_yards.sum()
        a = a.merge(pen.rename("pen_yds").reset_index().rename(columns={"penalty_team": "team"}),
                    on=["game_id", "team"], how="left")
        off_rows.append(a.fillna({"st_epa": 0, "pen_yds": 0, "drives": 0, "drive_pts": 0, "rz_trips": 0, "rz_tds": 0}))

        # quarterbacks: EPA per dropback by passer
        q = scr[scr.passer_player_id.notna() & (scr.dropback > 0)]
        qa = q.groupby(["game_id", "posteam", "passer_player_id"]).agg(
            qb_db=("dropback", "sum"), qb_epa=("epa", "sum"), qb_name=("passer_player_name", "last")).reset_index()
        qb_rows.append(qa.rename(columns={"posteam": "team"}))
        print(f"  {f.name}: {len(a)} team-games")
    tg = pd.concat(off_rows, ignore_index=True)
    tg["team"] = tg.team.replace(FRANCHISE)
    qb = pd.concat(qb_rows, ignore_index=True)
    qb["team"] = qb.team.replace(FRANCHISE)
    return tg, qb


# ------------------------------------------------------------------ 2. games table
def load_games() -> pd.DataFrame:
    g = pd.read_csv(RAW / "games.csv")
    for c in ("home_team", "away_team"):
        g[c] = g[c].replace(FRANCHISE)
    g["gameday"] = pd.to_datetime(g.gameday)
    g = g.sort_values(["gameday", "game_id"]).reset_index(drop=True)
    g["is_final"] = g.home_score.notna()
    g["neutral"] = (g.location == "Neutral").astype(int)
    g["playoff"] = (g.game_type != "REG").astype(int)
    # upcoming games at retractable-roof stadiums have no roof listed; historically ~90% are played closed
    g.loc[~g.is_final & g.roof.isna() & g.stadium_id.isin(RETRACTABLE), "roof"] = "closed"
    g["dome"] = g.roof.isin(["dome", "closed"]).astype(int)
    g["grass"] = g.surface.fillna("").str.contains("grass").astype(int)
    # upcoming games have no recorded weather -> use the forecast written by weather.py, if any
    fc_path = RAW / "forecast.json"
    if fc_path.exists():
        fc = json.loads(fc_path.read_text()).get("games", {})
        up = ~g.is_final & g.game_id.isin(fc)
        g.loc[up, "temp"] = g.loc[up, "game_id"].map(lambda x: fc[x]["temp_f"])
        g.loc[up, "wind"] = g.loc[up, "game_id"].map(lambda x: fc[x]["wind_mph"])
        print(f"  forecast weather applied to {int(up.sum())} upcoming games")
    g["temp_f"] = np.where(g.dome == 1, 70, g.temp.fillna(60))
    g["wind_mph"] = np.where(g.dome == 1, 0, g.wind.fillna(8))
    # home-field advantage: average home margin over the previous ~3 seasons (pre-game only)
    m = np.where(g.is_final & (g.neutral == 0), g.home_score - g.away_score, np.nan)
    hm = pd.Series(m).shift(1).rolling(HFA_GAMES, min_periods=200).mean()
    g["hfa_pts"] = hm.ffill().fillna(2.5).clip(0, 4).to_numpy()
    return g


# ------------------------------------------------------------------ 3. rolling (pre-game) team ratings
RATE_SPECS = {  # name: (numerator col, denominator col)
    "epa_pp": ("epa", "plays"), "pass_epa_pp": ("pass_epa", "pass_plays"), "rush_epa_pp": ("rush_epa", "rush_plays"),
    "sr": ("success", "plays"), "expl": ("explosive", "plays"), "sack_rate": ("sacks", "dropbacks"),
    "give_rate": ("giveaways", "plays"), "early_epa": ("early_epa", "early_plays"),
    "third_rate": ("third_conv", "third_att"), "ppd": ("drive_pts", "drives"), "rz_td": ("rz_tds", "rz_trips"),
    "proe": ("proe", "dropbacks"), "pass_rate": ("pass_plays", "plays"),
    "plays_pg": ("plays_raw", "one"), "st_pg": ("st_epa", "one"), "pen_pg": ("pen_yds", "one"),
    "pts_pg": ("points", "one"),
}


ADJ_KEYS = ["epa_pp", "pass_epa_pp", "rush_epa_pp", "sr", "early_epa", "expl", "ppd", "pts_pg"]


def _roll(frame: pd.DataFrame, side: str, key: str, league: dict, pw: dict) -> pd.DataFrame:
    """EWMA of every rate for each team (key column), recorded BEFORE each game, plus a NEXT row."""
    frame = frame.sort_values(["gameday", "game_id"])
    out = []
    for team, d in frame.groupby(key, sort=False):
        st = {k: [0.0, 0.0] for k in RATE_SPECS}
        last_season, n_games = None, 0.0
        recs = []
        for r in d.itertuples(index=False):
            if last_season is not None and r.season != last_season:
                for k in st:
                    st[k][0] *= SEASON_CARRY; st[k][1] *= SEASON_CARRY
                n_games *= SEASON_CARRY
            rec = {"game_id": r.game_id, "team": team}
            for k, (num, den) in RATE_SPECS.items():
                rec[f"{side}_{k}"] = (st[k][0] + league[k] * pw[k]) / (st[k][1] + pw[k])
            rec[f"{side}_games"] = n_games
            recs.append(rec)
            for k, (num, den) in RATE_SPECS.items():
                nv, dv = getattr(r, num), getattr(r, den)
                if pd.notna(nv) and pd.notna(dv):
                    st[k][0] = st[k][0] * DECAY + nv
                    st[k][1] = st[k][1] * DECAY + dv
            n_games = n_games * DECAY + 1
            last_season = r.season
        # state AFTER the team's latest game -> used for its next (unplayed) game
        nxt = {"game_id": "NEXT", "team": team, f"{side}_games": n_games}
        for k in RATE_SPECS:
            nxt[f"{side}_{k}"] = (st[k][0] + league[k] * pw[k]) / (st[k][1] + pw[k])
        recs.append(nxt)
        out.append(pd.DataFrame(recs))
    return pd.concat(out, ignore_index=True)


def rolling_ratings(games: pd.DataFrame, tg: pd.DataFrame) -> pd.DataFrame:
    """For every team-game, the team's offensive and defensive rates entering that game.

    With OPP_ADJ, a second pass schedule-adjusts: each game's offensive output is credited for how
    good the opposing defense was entering that game (and vice versa), then the EWMA is re-run.
    Opponent ratings used for the adjustment are themselves pre-game, so there is still no leakage."""
    gm = games[["game_id", "season", "gameday", "home_team", "away_team", "home_score", "away_score"]]
    tg = tg.merge(gm, on="game_id", how="inner")
    tg["opp"] = np.where(tg.team == tg.home_team, tg.away_team, tg.home_team)
    tg["points"] = np.where(tg.team == tg.home_team, tg.home_score, tg.away_score)
    tg["one"] = 1.0
    league = {k: tg[n].sum() / tg[d].sum() for k, (n, d) in RATE_SPECS.items()}
    pw = {k: PRIOR_WEIGHT * (1.0 if d == "one" else tg[d].mean()) for k, (n, d) in RATE_SPECS.items()}

    def both(off_frame, def_frame):
        off = _roll(off_frame, "off", "team", league, pw)
        de = _roll(def_frame, "def", "opp", league, pw)   # what offenses did AGAINST this team
        return off.merge(de, on=["game_id", "team"], how="outer")

    rates = both(tg, tg)
    if not OPP_ADJ:
        return rates
    r = rates[rates.game_id != "NEXT"].set_index(["game_id", "team"])
    opp_def = r[[f"def_{k}" for k in ADJ_KEYS]].reindex(pd.MultiIndex.from_arrays([tg.game_id, tg.opp])).to_numpy()
    own_off = r[[f"off_{k}" for k in ADJ_KEYS]].reindex(pd.MultiIndex.from_arrays([tg.game_id, tg.team])).to_numpy()
    off_adj, def_adj = tg.copy(), tg.copy()
    for i, k in enumerate(ADJ_KEYS):
        num, den = RATE_SPECS[k]
        dv = tg[den].to_numpy()
        # offense faced a defense that allows (opp_def - league) more per play than average -> remove that
        off_adj[num] = tg[num] - (np.nan_to_num(opp_def[:, i], nan=league[k]) - league[k]) * dv
        # defense faced an offense that produces (own_off - league) more than average -> remove that
        def_adj[num] = tg[num] - (np.nan_to_num(own_off[:, i], nan=league[k]) - league[k]) * dv
    return both(off_adj, def_adj)


# ------------------------------------------------------------------ 4. Elo (MOV-adjusted)
def elo(games: pd.DataFrame, k=20, revert=1 / 3, elo_per_pt=25) -> pd.DataFrame:
    r, seen, rows = {}, {}, []
    for g in games.itertuples():
        for t in (g.home_team, g.away_team):
            if t not in r:
                r[t], seen[t] = 1505.0, g.season
            elif seen[t] != g.season:
                r[t] = r[t] * (1 - revert) + 1505 * revert; seen[t] = g.season
        rows.append((g.game_id, r[g.home_team], r[g.away_team]))
        if not g.is_final:
            continue
        diff = r[g.home_team] - r[g.away_team] + (0 if g.neutral else g.hfa_pts * elo_per_pt)
        exp = 1 / (1 + 10 ** (-diff / 400))
        m = g.home_score - g.away_score
        act = 1.0 if m > 0 else 0.0 if m < 0 else 0.5
        wd = diff if m > 0 else -diff
        mult = math.log(abs(m) + 1) * 2.2 / (wd * 0.001 + 2.2) if m else 1.0
        sh = k * mult * (act - exp)
        r[g.home_team] += sh; r[g.away_team] -= sh
    return pd.DataFrame(rows, columns=["game_id", "elo_home", "elo_away"])


# ------------------------------------------------------------------ 5. quarterback form
def qb_form(games: pd.DataFrame, qb: pd.DataFrame) -> pd.DataFrame:
    """Starter's EWMA EPA/dropback and experience entering each game. Starter = most dropbacks;
    for unplayed games, the team's most recent starter (or listed QB if nflverse provides one)."""
    qb = qb.merge(games[["game_id", "gameday", "season"]], on="game_id")
    starters = qb.sort_values("qb_db").groupby(["game_id", "team"]).tail(1)[["game_id", "team", "passer_player_id"]]
    hist = qb.sort_values(["gameday", "game_id"])
    league = hist.qb_epa.sum() / hist.qb_db.sum()
    state, career, last_season = {}, {}, {}
    pre = {}
    for gid, d in hist.groupby("game_id", sort=False):
        for r in d.itertuples():
            pre[(gid, r.passer_player_id)] = state.get(r.passer_player_id)
        for r in d.itertuples():
            pid = r.passer_player_id
            n, s = state.get(pid, (0.0, 0.0))
            if last_season.get(pid) not in (None, r.season):
                n, s = n * 0.6, s * 0.6
            state[pid] = (n * 0.93 + r.qb_db, s * 0.93 + r.qb_epa)
            career[pid] = career.get(pid, 0) + r.qb_db
            last_season[pid] = r.season
    # starter for each team-game
    rows = []
    last_starter = {}
    st_map = {(r.game_id, r.team): r.passer_player_id for r in starters.itertuples()}
    car_pre = {}
    cum = {}
    for gid, d in hist.groupby("game_id", sort=False):
        for r in d.itertuples():
            car_pre[(gid, r.passer_player_id)] = cum.get(r.passer_player_id, 0)
        for r in d.itertuples():
            cum[r.passer_player_id] = cum.get(r.passer_player_id, 0) + r.qb_db
    for g in games.itertuples():
        for side, team, listed in (("home", g.home_team, g.home_qb_id), ("away", g.away_team, g.away_qb_id)):
            pid = st_map.get((g.game_id, team))
            if pid is None:
                pid = listed if isinstance(listed, str) else last_starter.get(team)
            usual = last_starter.get(team)
            if g.is_final and (g.game_id, pid) in pre:
                stt = pre[(g.game_id, pid)]
                exp = car_pre.get((g.game_id, pid), 0)
            else:
                stt = state.get(pid)
                exp = cum.get(pid, 0)
            n, s = stt if stt else (0.0, 0.0)
            # shrink toward a prior: league average for veterans, below average for QBs with little
            # career history (backups/rookies) -- fades out by ~1,500 career dropbacks
            prior = league - QB_GAP * max(0.0, 1 - exp / 1500)
            rating = (s + prior * QB_PRIOR_DB) / (n + QB_PRIOR_DB)
            rows.append({"game_id": g.game_id, "team": team, "qb_epa": rating,
                         "qb_exp": math.log1p(exp), "qb_new": int(usual is not None and pid != usual)})
            if g.is_final and pid:
                last_starter[team] = pid
    return pd.DataFrame(rows)


INJ_COLS = ["inj_off", "inj_def", "inj_qb", "inj_ol", "inj_skill", "inj_front", "inj_db"]


# ------------------------------------------------------------------ 6. injuries (2012+ when snaps exist)
def injuries(games: pd.DataFrame) -> pd.DataFrame:
    inj = pd.concat([pd.read_parquet(f) for f in sorted(RAW.glob("inj_*.parquet"))], ignore_index=True)
    snaps = pd.concat([pd.read_parquet(f) for f in sorted(RAW.glob("snap_*.parquet"))], ignore_index=True)
    inj = inj[inj.season.notna() & inj.week.notna()]
    for df in (inj, snaps):
        df["team"] = df.team.replace(FRANCHISE)
        df["season"] = df.season.astype("int64")
        df["week"] = df.week.astype("int64")
    norm = lambda s: s.str.lower().str.replace(r"[^a-z]", "", regex=True).str.replace(r"(jr|sr|ii|iii|iv)$", "", regex=True)
    snaps["key"] = norm(snaps.player)
    inj["key"] = norm(inj.full_name)
    snaps = snaps.sort_values(["season", "week"])
    # each player's average snap share over his team's previous 4 games
    snaps["share"] = snaps[["offense_pct", "defense_pct"]].max(axis=1)
    snaps["unit"] = np.where(snaps.offense_pct >= snaps.defense_pct, "off", "def")
    snaps["is_qb"] = (snaps.position == "QB").astype(int)
    snaps["share_prev"] = snaps.groupby(["team", "key"]).share.transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean())
    last_share = snaps.groupby(["season", "team", "key"]).agg(share=("share", "mean"), unit=("unit", "last"),
                                                               is_qb=("is_qb", "max")).reset_index()
    # how likely each designation is to sit: Out ~always, Doubtful ~nearly always, Questionable ~1 in 5
    status_w = {"Out": 1.0, "Doubtful": 0.9, "Questionable": float(os.environ.get("INJ_Q", "0.2"))}
    out = inj[inj.report_status.isin(list(status_w))].copy()
    out["sw"] = out.report_status.map(status_w)
    # share from the same season (prior weeks), fallback: last season
    s1 = snaps[["season", "week", "team", "key", "share_prev", "unit", "is_qb"]]
    out = out.merge(s1, on=["season", "week", "team", "key"], how="left")
    fb = last_share.assign(season=last_share.season + 1).rename(columns={"share": "share_ly", "unit": "unit_ly", "is_qb": "qb_ly"})
    out = out.merge(fb, on=["season", "team", "key"], how="left")
    # if the player didn't play this week, there's no snap row; use his season-to-date share
    # most recent snap share from weeks BEFORE this one (player may have missed the current week)
    snaps["share_roll"] = snaps.groupby(["season", "team", "key"]).share.transform(lambda s: s.rolling(4, min_periods=1).mean())
    prior = snaps[["season", "week", "team", "key", "share_roll"]].copy()
    prior["week"] = prior.week.astype("int64")
    out["week"] = out.week.astype("int64")
    out = out.sort_values("week")
    out = pd.merge_asof(out, prior.rename(columns={"week": "pw"}).sort_values("pw"), left_on="week", right_on="pw",
                        by=["season", "team", "key"], allow_exact_matches=False, direction="backward")
    out["w"] = out.share_prev.fillna(out.share_roll).fillna(out.share_ly).fillna(0)
    default_unit = pd.Series(np.where(out.position.isin(["QB", "RB", "WR", "TE", "T", "G", "C", "OL", "FB"]), "off", "def"), index=out.index)
    out["u"] = out.unit.fillna(out.unit_ly).fillna(default_unit)
    out["qb_out"] = ((out.position == "QB") & (out.w >= 0.5)) * out.sw
    out["v"] = out.w.clip(0, 1) * out.sw                  # expected snap share lost
    grp = {**{p: "ol" for p in ("T", "G", "C", "OL", "OT", "OG")},
           **{p: "skill" for p in ("WR", "TE", "RB", "FB")},
           **{p: "front" for p in ("DE", "DT", "NT", "DL", "LB", "OLB", "ILB", "MLB", "EDGE")},
           **{p: "db" for p in ("CB", "S", "SS", "FS", "DB")}}
    out["grp"] = out.position.map(grp)
    for gname in ("ol", "skill", "front", "db"):
        out[f"inj_{gname}"] = np.where(out.grp == gname, out.v, 0.0)
    out["inj_off"] = np.where(out.u == "off", out.v, 0.0)
    out["inj_def"] = np.where(out.u == "def", out.v, 0.0)
    agg = out.groupby(["season", "week", "team"]).agg(
        inj_off=("inj_off", "sum"), inj_def=("inj_def", "sum"), inj_qb=("qb_out", "max"),
        inj_ol=("inj_ol", "sum"), inj_skill=("inj_skill", "sum"), inj_front=("inj_front", "sum"),
        inj_db=("inj_db", "sum")).reset_index()
    gm = pd.concat([games[["game_id", "season", "week", "home_team"]].rename(columns={"home_team": "team"}),
                    games[["game_id", "season", "week", "away_team"]].rename(columns={"away_team": "team"})])
    gm = gm.merge(agg, on=["season", "week", "team"], how="left")
    gm.loc[gm.season < 2012, INJ_COLS] = np.nan
    return gm[["game_id", "team"] + INJ_COLS]


# ------------------------------------------------------------------ 7. assemble
def build() -> None:
    print("1/6 play-by-play aggregation")
    tg, qb = team_game_stats()
    box = tg.drop(columns=["plays", "epa", "giveaways", "sacks"]).rename(
        columns={"plays_raw": "plays", "epa_raw": "epa", "give_raw": "giveaways", "sacks_raw": "sacks"})
    box.to_parquet(OUT / "game_stats.parquet", index=False)  # raw per-game box stats for the history explorer
    games = load_games()
    print("2/6 rolling team ratings")
    rates = rolling_ratings(games, tg)
    # ratings entering games that haven't been played yet: take each team's state after its last game
    print("3/6 Elo, QB form, injuries")
    el = elo(games)
    qf = qb_form(games, qb)
    inj = injuries(games)
    print("4/6 assembling team-perspective rows")
    rows = []
    for side, opp_side in (("home", "away"), ("away", "home")):
        g = games.copy()
        g["team"], g["opp"] = g[f"{side}_team"], g[f"{opp_side}_team"]
        g["is_home"] = np.where(g.neutral == 1, 0, 1 if side == "home" else -1)
        g["points"], g["opp_points"] = g[f"{side}_score"], g[f"{opp_side}_score"]
        g["rest"], g["opp_rest"] = g[f"{side}_rest"], g[f"{opp_side}_rest"]
        g["side"] = side
        rows.append(g)
    tgm = pd.concat(rows, ignore_index=True)
    # first season of this head coach with this team (new hires and interim coaches)
    tgm["coach"] = np.where(tgm.side == "home", tgm.home_coach, tgm.away_coach)
    first = tgm.groupby(["team", "coach"]).season.transform("min")
    tgm["coach_new"] = ((first == tgm.season) & (tgm.season > tgm.season.min())).astype(int)
    tgm = tgm.merge(el, on="game_id", how="left")
    tgm["elo"] = np.where(tgm.side == "home", tgm.elo_home, tgm.elo_away)
    tgm["opp_elo"] = np.where(tgm.side == "home", tgm.elo_away, tgm.elo_home)
    tgm = tgm.drop(columns=["elo_home", "elo_away"])
    # carry each team's latest rating into unplayed games
    nxt = rates[rates.game_id == "NEXT"].drop(columns="game_id").set_index("team")
    rates = rates[rates.game_id != "NEXT"].set_index(["game_id", "team"])
    rate_cols = list(rates.columns)
    tgm["_key"] = np.where(tgm.is_final, tgm.game_id, "NEXT")
    played = tgm[tgm.is_final].join(rates, on=["game_id", "team"])
    played = played.join(rates.add_prefix("opp_"), on=["game_id", "opp"])
    future = tgm[~tgm.is_final].join(nxt, on="team").join(nxt.add_prefix("opp_"), on="opp")
    tgm = pd.concat([played, future], ignore_index=True).drop(columns="_key").sort_values(["gameday", "game_id"])
    tgm = tgm.merge(qf, on=["game_id", "team"], how="left")
    tgm = tgm.merge(qf.rename(columns={"team": "opp", "qb_epa": "opp_qb_epa", "qb_exp": "opp_qb_exp", "qb_new": "opp_qb_new"}),
                    on=["game_id", "opp"], how="left")
    tgm = tgm.merge(inj, on=["game_id", "team"], how="left")
    tgm = tgm.merge(inj.rename(columns={"team": "opp", **{c: f"opp_{c}" for c in INJ_COLS}}),
                    on=["game_id", "opp"], how="left")
    cn = tgm[["game_id", "team", "coach_new"]].rename(columns={"team": "opp", "coach_new": "opp_coach_new"})
    tgm = tgm.merge(cn, on=["game_id", "opp"], how="left")
    for c in INJ_COLS + [f"opp_{c}" for c in INJ_COLS]:
        tgm.loc[(tgm.season >= 2012) & tgm[c].isna(), c] = 0.0
    print("5/6 writing")
    tgm.to_parquet(OUT / "team_games.parquet", index=False)
    games.to_parquet(OUT / "games.parquet", index=False)
    print(f"6/6 done: {len(tgm):,} team-game rows, {tgm.shape[1]} columns, seasons {games.season.min()}-{games.season.max()}")


if __name__ == "__main__":
    build()
