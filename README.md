# Hatch's Picks

**A machine-learning NFL model that projects every game's score and win probability, then prices each bet against Vegas and the major sportsbooks.**

🏈 **Live site:** https://brycemhatch-eng.github.io/Hatch-s-Picks/

Sister site to [Hatch's Hoops](https://brycemhatch-eng.github.io/Hoops/) (men's college basketball).

The site rebuilds itself every morning with GitHub Actions. It pulls the latest play-by-play data and sportsbook odds, retrains the model, and publishes new picks.

| Page | What it shows |
|---|---|
| **This Week** | Best bets, model vs Vegas win % and projected scores for every game, and full game cards |
| **Game pages** | Stat comparison of the two teams, model vs Vegas, best price across sportsbooks, and Elo history |
| **Rankings** | Sortable power rankings (Elo, offense/defense EPA, QB) plus an offense-vs-defense chart |
| **History** | Query every game since 1999 (e.g. "opponent scored 35+", home underdogs, after a loss) and get each team's record, ATS and over/under |
| **Line Shop** | The model's side of every game priced at DraftKings, FanDuel, BetMGM, Caesars and more, with book-to-book discrepancies |
| **2026 Record** | Every flagged play this season, graded live |
| **Performance** | 20-season backtest vs Vegas, calibration, and an interactive strategy simulator |

## Results (out of sample, 5,431 games)

Settings were tuned only on 2006–2019. 2020–2025 was never used to make a decision, so it's the honest forward-looking number.

| | 2006–2019 (tuned) | 2020–2025 (holdout) | Vegas closing line |
|---|---|---|---|
| Avg margin miss | 10.54 pts | 9.97 pts | 10.45 / 9.77 |
| Avg total miss | 10.69 pts | 10.32 pts | 10.63 / 10.31 |
| Against the spread, 3+ pt edges | **56.9%** (945 bets) | **53.5%** (413 bets) | break-even 52.4% |
| Totals, 3+ pt edges | **55.5%** (853 bets) | **57.0%** (374 bets) | break-even 52.4% |

Vegas is slightly more accurate game by game, which is expected. The edge comes from the games where the model disagrees strongly with the line.

**Closing line value, 2026 season:** lines moved toward the site's flagged plays by an average of +0.28 pts (spreads, 55 plays) and +0.31 pts (totals, 72 plays) between posting and kickoff. Every play is logged the moment it first appears (`raw/picks_log.json`).

## How it works

1. **Data:** [nflverse](https://github.com/nflverse) play-by-play since 1999 (~1.3M plays), injury reports, snap counts, and game results with closing lines. Live odds come from [The Odds API](https://the-odds-api.com).
2. **Features (all known before kickoff):**
   - offense and defense EPA per play (pass and rush), success rate, explosive plays, points per drive, turnovers and sacks, all exponentially weighted toward recent games
   - Elo rating
   - starting-QB form
   - schedule-adjusted: each game is credited for the strength of the opponent it was played against
   - injury load by position group (OL, skill, front seven, secondary), with Out / Doubtful / Questionable weighted by how often each actually sits
   - first season under a new head coach
   - rest days, home field (re-estimated from the last ~3 seasons, since it has shrunk since 2020) and weather, using an Open-Meteo forecast for upcoming games
3. **Model:** ridge regression plus LightGBM, blended 70/30. Each predicts a team's points from its offense against the opponent's defense. A logistic layer converts the projected margin into win probability.
4. **Testing:** walk-forward by season. Each year is predicted by a model trained only on earlier years.
5. **Edge:** the gap between the model and each book's line is converted into a win probability using how often gaps of that size actually won in the backtest. Spreads are then adjusted for key numbers (3, 7, 10...), so -2.5 vs -3 at different books, and push chances, are priced correctly. That gives expected profit at each book's price.
6. **Tracking:** every flagged play is logged when first posted and graded on closing line value, and all win rates show a 95% range, so it's clear how much of a record could be luck.

```
pipeline/
  odds.py         sportsbook odds -> raw/book_odds.json
  weather.py      kickoff forecast for upcoming outdoor games -> raw/forecast.json
  run.py          one command: download -> features -> model -> export
  features.py     play-by-play -> team-game feature table
  model.py        walk-forward training + backtest vs Vegas
  evaluate.py     scores the backtest: tuning seasons vs holdout, with 95% ranges
  export.py       game cards, edges, line shop
  picks_log.py    log of every flagged play + closing line value
  site_export.py  JSON for the website (docs/data)
docs/             the website (GitHub Pages)
.github/workflows/daily.yml   daily refresh
```

Run it locally:

```bash
pip install -r requirements.txt
export ODDS_API_KEY=your_key   # optional; skips odds if missing
python pipeline/run.py         # first run downloads ~500 MB of nflverse data
cd docs && python -m http.server   # open http://localhost:8000
```

## About

Built by **Bryce Hatch**, Business Analytics at the University of Arizona. More projects: [Hatch's Hoops (college basketball)](https://github.com/brycemhatch-eng/Hoops) · [BNAN 430 data visualization portfolio](https://github.com/Bhatch7326/Bnan_430)

*For research and entertainment. Not betting advice.*
