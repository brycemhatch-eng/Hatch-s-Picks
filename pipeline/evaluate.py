"""Score output/predictions.parquet, split into a tuning period and an untouched holdout.

Tune settings (env vars, feature choices) only by looking at the TUNE rows. The HOLDOUT
rows are the honest estimate of how the model will do going forward.

    python pipeline/evaluate.py            # prints a table
    python pipeline/evaluate.py --json     # machine-readable
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TUNE_END = 2019          # 2006-2019: OK to tune on.  2020+: holdout.


def american_prob(o):
    return np.where(o > 0, 100 / (o + 100), -o / (-o + 100))


def payout(o):
    return np.where(o > 0, o / 100, 100 / -o)


def wilson(w, n, z=1.96):
    """95% confidence interval for a win rate."""
    if n == 0:
        return (None, None)
    p = w / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(float(c - h), 4), round(float(c + h), 4))


def score(ev: pd.DataFrame) -> dict:
    ev = ev.copy()
    ok = ev.home_moneyline.notna() & ev.away_moneyline.notna() & (ev.result != 0)
    ph, pa = american_prob(ev.home_moneyline.fillna(-110)), american_prob(ev.away_moneyline.fillna(-110))
    ev["mkt"] = np.where(ok, ph / (ph + pa), np.nan)
    m = ev[ok]
    hw = (m.result > 0).astype(int)
    p = m.p_home.clip(1e-4, 1 - 1e-4)
    out = {
        "games": int(len(ev)),
        "margin_mae": round(float((ev.result - ev.pred_margin).abs().mean()), 3),
        "vegas_margin_mae": round(float((ev.result - ev.spread_line).abs().mean()), 3),
        "total_mae": round(float((ev.total - ev.pred_total).abs().mean()), 3),
        "vegas_total_mae": round(float((ev.total - ev.total_line).abs().mean()), 3),
        "brier": round(float(((m.p_home - hw) ** 2).mean()), 4),
        "vegas_brier": round(float(((m.mkt - hw) ** 2).mean()), 4),
        "logloss": round(float(-(hw * np.log(p) + (1 - hw) * np.log(1 - p)).mean()), 4),
        "winner_acc": round(float(((m.p_home > .5) == hw).mean()), 4),
    }
    for name, gap, res, line in (("ats", ev.pred_margin - ev.spread_line, ev.result, ev.spread_line),
                                 ("ou", ev.pred_total - ev.total_line, ev.total, ev.total_line)):
        side = np.sign(res - line)
        won = np.where(gap > 0, side > 0, side < 0)
        for thr in (0, 3):
            s = (gap.abs() >= max(thr, .5)) & (side != 0)
            w, n = int(won[s].sum()), int(s.sum())
            out[f"{name}_{thr}+"] = {"pct": round(w / n, 4) if n else None, "n": n, "ci95": wilson(w, n)}
    return out


def main():
    pr = pd.read_parquet(ROOT / "output" / "predictions.parquet")
    current = int(pr.season.max())
    ev = pr[pr.result.notna() & (pr.season < current)]
    res = {"tune_2006_2019": score(ev[ev.season <= TUNE_END]),
           f"holdout_2020_{current - 1}": score(ev[ev.season > TUNE_END]),
           "all": score(ev)}
    if "--json" in sys.argv:
        print(json.dumps(res))
        return
    rows = {}
    for k, v in res.items():
        rows[k] = {kk: (f"{vv['pct']:.3f} (n={vv['n']})" if isinstance(vv, dict) else vv) for kk, vv in v.items()}
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main()
