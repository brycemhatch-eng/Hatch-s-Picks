"""Log of every play the site flagged, frozen at the moment it was FIRST shown, and its closing line value.

Closing line value (CLV) = how much the line moved in our favour between posting and kickoff. If the model
has a real edge, sharp money should move lines toward its picks more often than not. CLV settles in a few
hundred bets, while win-loss needs thousands, so it's the fastest honest check on whether the model is good.

    raw/picks_log.json   one entry per (game, market), written the first time the play crosses the threshold
    python pipeline/picks_log.py --backfill   rebuild the log from the git history of docs/data/ml.json
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "raw" / "picks_log.json"
THR = {"Spread": 3.0, "Total": 3.0, "Moneyline": 5.0}   # same thresholds the site uses to flag plays


def load() -> dict:
    return json.loads(LOG.read_text()) if LOG.exists() else {}


def save(log: dict) -> None:
    LOG.write_text(json.dumps(log, indent=0, sort_keys=True))


def parse(card: dict, bet: dict) -> dict | None:
    m, pick = bet["market"], bet["pick"]
    if m == "Spread":
        team, _, ln = pick.partition(" ")
        line = 0.0 if ln == "PK" else float(ln)
        return {"side": "home" if team == card["home"] else "away", "line": line}
    if m == "Total":
        side, _, ln = pick.partition(" ")
        return {"side": side.lower(), "line": float(ln)}
    if m == "Moneyline":
        team = pick.split(" ")[0]
        return {"side": "home" if team == card["home"] else "away", "line": None}
    return None


def update(log: dict, cards: list, when: str) -> int:
    """Add plays on not-yet-played games that are flagged now and weren't logged before."""
    added = 0
    for c in cards:
        if c.get("final"):
            continue
        # straight-up winner pick for every game, frozen at first posting
        if c.get("p_home") is not None and f"{c['id']}|SU" not in log:
            home = c["p_home"] >= 0.5
            log[f"{c['id']}|SU"] = {"game_id": c["id"], "week": c["week"], "market": "SU", "posted_at": when,
                                    "pick": c["home"] if home else c["away"], "side": "home" if home else "away",
                                    "p": round(c["p_home"] if home else 1 - c["p_home"], 3), "line": None,
                                    "odds": None, "edge": None}
            added += 1
        for b in c.get("bets", []):
            if b.get("edge") is None or b["edge"] < THR.get(b["market"], 1e9):
                continue
            key = f"{c['id']}|{b['market']}"
            if key in log:
                continue
            p = parse(c, b)
            if p is None:
                continue
            log[key] = {"game_id": c["id"], "week": c["week"], "market": b["market"], "pick": b["pick"],
                        "odds": b.get("odds"), "edge": b["edge"], "posted_at": when, **p}
            added += 1
    return added


def backfill() -> dict:
    """Replay every committed docs/data/ml.json, oldest first."""
    shas = subprocess.check_output(["git", "log", "--reverse", "--format=%H %cI", "--", "docs/data/ml.json"],
                                   cwd=ROOT, text=True).split("\n")
    log = {}
    for line in filter(None, shas):
        sha, when = line.split(" ")
        try:
            d = json.loads(subprocess.check_output(["git", "show", f"{sha}:docs/data/ml.json"], cwd=ROOT))
        except Exception:
            continue
        n = update(log, d.get("games", []), when[:16].replace("T", " "))
        if n:
            print(f"  {when[:16]}: +{n}")
    return log


def implied(o):
    o = float(o)
    return 100 / (o + 100) if o > 0 else -o / (-o + 100)


def clv(log: dict, games: pd.DataFrame) -> dict:
    """Compare each logged play to the closing line in games.csv (nflverse closing lines)."""
    g = games.set_index("game_id")
    rows = []
    for e in log.values():
        if e["game_id"] not in g.index:
            continue
        x = g.loc[e["game_id"]]
        v, close = None, None
        if e["market"] == "SU":
            continue
        if e["market"] == "Spread" and pd.notna(x.spread_line):
            close = -x.spread_line if e["side"] == "home" else x.spread_line   # in the bettor's terms, e.g. -3
            v = e["line"] - close                       # got -2.5, closed -3.5 -> +1.0
        elif e["market"] == "Total" and pd.notna(x.total_line):
            close = float(x.total_line)
            v = (close - e["line"]) if e["side"] == "over" else (e["line"] - close)
        elif e["market"] == "Moneyline" and pd.notna(x.home_moneyline) and e.get("odds") is not None:
            co = x.home_moneyline if e["side"] == "home" else x.away_moneyline
            close = float(co)
            v = 100 * (implied(co) - implied(e["odds"]))  # closing price implies a higher win% than we paid
        if v is None:
            continue
        rows.append({**{k: e[k] for k in ("game_id", "week", "market", "pick", "posted_at")},
                     "posted": e["line"] if e["market"] != "Moneyline" else e.get("odds"),
                     "close": round(float(close), 1), "clv": round(float(v), 2), "final": bool(pd.notna(x.result))})
    rows.sort(key=lambda r: (r["week"], r["game_id"]))
    summ = {}
    for m in ("Spread", "Total", "Moneyline"):
        z = [r["clv"] for r in rows if r["market"] == m]
        if z:
            summ[m] = {"n": len(z), "avg": round(float(np.mean(z)), 2), "beat": round(float(np.mean([q > 0 for q in z])), 3),
                       "same": round(float(np.mean([q == 0 for q in z])), 3),
                       "unit": "%" if m == "Moneyline" else "pts"}
    return {"rows": rows, "summary": summ}


def payout(o):
    o = float(o)
    return o / 100 if o > 0 else 100 / -o


def graded(log: dict, games: pd.DataFrame) -> list:
    """The season record, graded on what the site actually showed: the pick, line and price at the moment a
    play was first posted. Unlike re-running today's model over old games, this never changes after the fact."""
    g = games.set_index("game_id")
    out = []
    for e in log.values():
        if e["game_id"] not in g.index:
            continue
        x = g.loc[e["game_id"]]
        if pd.isna(x.result):
            continue
        res = None
        if e["market"] == "SU":
            res = "P" if x.result == 0 else ("W" if (x.result > 0) == (e["side"] == "home") else "L")
            out.append({"id": e["game_id"], "week": int(e["week"]), "day": str(x.gameday)[:10], "market": "SU",
                        "pick": e["pick"], "p": e["p"], "result": res, "posted_at": e["posted_at"]})
            continue
        if e["market"] == "Spread":
            m = x.result if e["side"] == "home" else -x.result     # margin of the team we took
            v = m + e["line"]
            res = "W" if v > 0 else "L" if v < 0 else "P"
        elif e["market"] == "Total":
            v = (x.total - e["line"]) * (1 if e["side"] == "over" else -1)
            res = "W" if v > 0 else "L" if v < 0 else "P"
        elif e["market"] == "Moneyline":
            if x.result == 0:
                res = "P"
            else:
                res = "W" if (x.result > 0) == (e["side"] == "home") else "L"
        odds = e.get("odds") or -110
        out.append({"id": e["game_id"], "week": int(e["week"]), "day": str(x.gameday)[:10], "home": x.home_team,
                    "away": x.away_team, "home_score": int(x.home_score), "away_score": int(x.away_score),
                    "market": e["market"], "pick": e["pick"], "odds": odds, "edge": e["edge"],
                    "posted_at": e["posted_at"], "result": res,
                    "units": 0.0 if res == "P" else (round(payout(odds), 3) if res == "W" else -1.0)})
    out.sort(key=lambda r: (r["day"], r["id"], r["market"]), reverse=True)
    return out


if __name__ == "__main__":
    if "--backfill" in sys.argv:
        log = backfill()
        save(log)
        print(f"picks_log.json: {len(log)} plays")
