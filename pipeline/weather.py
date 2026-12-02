"""Weather forecast for upcoming outdoor games -> raw/forecast.json

Past games come with recorded kickoff weather in games.csv, but upcoming games don't, so without
this every live pick would assume 60°F and 8 mph wind. Uses Open-Meteo (free, no key).
Any failure just leaves the previous forecast file (or none) in place; the pipeline keeps going.
"""
import json
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw"
DAYS_AHEAD = 8

# stadium_id (nflverse) -> (lat, lon). Domes/fixed roofs are skipped, so only open-air and retractable venues matter.
STADIUMS = {
    "ATL97": (33.7554, -84.4008), "BAL00": (39.2780, -76.6227), "BOS00": (42.0909, -71.2643),
    "BUF00": (42.7738, -78.7870), "BUF01": (42.7738, -78.7870), "CAR00": (35.2258, -80.8528),
    "CHI98": (41.8623, -87.6167), "CIN00": (39.0955, -84.5161), "CLE00": (41.5061, -81.6995),
    "DAL00": (32.7473, -97.0945), "DEN00": (39.7439, -105.0201), "GNB00": (44.5013, -88.0622),
    "HOU00": (29.6847, -95.4107), "IND00": (39.7601, -86.1639), "JAX00": (30.3239, -81.6373),
    "KAN00": (39.0489, -94.4839), "MIA00": (25.9580, -80.2389), "NAS00": (36.1665, -86.7713),
    "NYC01": (40.8135, -74.0745), "PHI00": (39.9008, -75.1675), "PHO00": (33.5276, -112.2626),
    "PIT00": (40.4468, -80.0158), "SEA00": (47.5952, -122.3316), "SFO01": (37.4030, -121.9700),
    "TAM00": (27.9759, -82.5033), "WAS00": (38.9077, -76.8645), "LON00": (51.5560, -0.2796),
    "LON02": (51.6043, -0.0664), "MEX00": (19.3029, -99.1505), "GER00": (48.2188, 11.6247),
    "SAO00": (-23.5453, -46.4742), "RIO00": (-22.9121, -43.2302),
}
DOMES = ("dome", "closed")
RETRACTABLE = ("ATL97", "DAL00", "HOU00", "IND00", "PHO00")   # assumed closed (features.py does the same)


def fetch(lat, lon, start, end):
    url = ("https://api.open-meteo.com/v1/forecast?"
           f"latitude={lat}&longitude={lon}&hourly=temperature_2m,wind_speed_10m"
           "&temperature_unit=fahrenheit&wind_speed_unit=mph&timezone=America/New_York"
           f"&start_date={start}&end_date={end}")
    with urllib.request.urlopen(url, timeout=20) as r:
        return json.loads(r.read())


def kickoff_value(resp, day: str, time: str):
    """Forecast at the kickoff hour (game times in games.csv are US Eastern)."""
    hh = int(str(time or "13:00").split(":")[0])
    key = f"{day}T{hh:02d}:00"
    h = resp["hourly"]
    if key not in h["time"]:
        return None
    i = h["time"].index(key)
    t, w = h["temperature_2m"][i], h["wind_speed_10m"][i]
    return None if t is None or w is None else {"temp_f": round(t), "wind_mph": round(w)}


def main():
    g = pd.read_csv(RAW / "games.csv")
    today = datetime.now(timezone.utc).date()
    g["day"] = pd.to_datetime(g.gameday).dt.date
    up = g[g.home_score.isna() & (g.day >= today) & (g.day <= today + timedelta(days=DAYS_AHEAD))
           & ~g.roof.isin(DOMES) & ~(g.roof.isna() & g.stadium_id.isin(RETRACTABLE))]
    out, cache = {}, {}
    for r in up.itertuples(index=False):
        loc = STADIUMS.get(r.stadium_id)
        if loc is None:
            print(f"  no coordinates for {r.stadium_id} ({r.stadium}); skipping {r.game_id}")
            continue
        try:
            if loc not in cache:
                cache[loc] = fetch(*loc, today.isoformat(), (today + timedelta(days=DAYS_AHEAD)).isoformat())
            v = kickoff_value(cache[loc], str(r.day), r.gametime)
        except Exception as e:
            print(f"  forecast failed for {r.game_id}: {e}")
            continue
        if v:
            out[r.game_id] = v
    if not out and len(up):
        print("  no forecasts fetched; keeping previous forecast.json")
        return
    (RAW / "forecast.json").write_text(json.dumps(
        {"fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "games": out}, indent=1))
    print(f"  forecast for {len(out)} upcoming outdoor games")


if __name__ == "__main__":
    main()
