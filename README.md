# NBA Game Predictor

This project is now a Telegram bot.

It also now has a `/backend` Python workspace for the real ML app foundation.

It predicts winners for the remaining 2025-26 NBA season games using:

- `nba_api` for official NBA stats data
- team offensive rating
- team defensive rating
- pace
- last 5 games
- home and away record
- live game-day injury data from the official NBA injury report
- seeded head-to-head record
- seeded star player stats
- rest days
- a trainable logistic regression model over matchup features
- optional BALLDONTLIE injury data if you add a `BALLDONTLIE_API_KEY`

## Run it

Put your bot token in [.env](/Users/hridayandani/Downloads/NBA/.env):

`TELEGRAM_BOT_TOKEN=your_token_here`

Start the bot:

```bash
node bot.js
```

Or:

```bash
npm start
```

Train or retrain the model manually:

```bash
npm run train
```

Train the fuller Python ML model:

```bash
npm run train:full
```

Backtest the winner model on past games:

```bash
npm run backtest
```

Refresh NBA API data, rebuild features, and retrain:

```bash
npm run sync:data
```

Optional: add a BALLDONTLIE API key if you want to pull structured injury data into the backend:

```bash
BALLDONTLIE_API_KEY=your_key_here
python3 -m backend.sync_balldontlie_injuries --date 2026-05-26
```

You can also sync a date range of BALLDONTLIE injuries:

```bash
npm run sync:injuries -- --from-date 2026-05-18 --to-date 2026-06-10
```

Or include injuries during a full data refresh:

```bash
npm run sync:data -- --injury-from 2026-05-18 --injury-to 2026-06-10
```

Initialize the local backend database:

```bash
python3 -m backend.init_db
python3 -m backend.seed_training_data
```

## Message formats

The bot accepts both command-style and plain-text matchup requests:

- `/today`
- `/model`
- `/predict spurs vs thunder`
- then reply with `5/18/2026`
- `/result spurs 108 vs thunder 114`
- `/warriors vs lakers`
- `knicks vs cavaliers`

## Prediction flow

1. Send `/predict team vs team`
2. The bot asks: `What is the date for the game Team vs Team?`
3. Reply with a simple date like `5/18/2026`
4. The bot runs the model and returns the prediction

## Sources

- NBA API Python package: [nba_api](https://github.com/swar/nba_api)
- BALLDONTLIE NBA API: [BALLDONTLIE](https://nba.balldontlie.io/)
- Official playoffs schedule snapshot: [NBA playoffs schedule](https://www.nba.com/news/2026-nba-playoffs-schedule)
- Official injury report page: [NBA injury report](https://official.nba.com/nba-injury-report-2025-26-season/)
- Telegram Bot API: [Telegram Bot API](https://core.telegram.org/bots/api)

Note: Ballislife is a basketball media/highlight site, not a structured NBA stats API source for this model. The useful API source here is BALLDONTLIE.

## Important note

The remaining game schedule is seeded from the official NBA playoffs page as it stood on May 18, 2026, when:

- Oklahoma City vs. San Antonio was scheduled to open the West Finals on May 18, 2026
- Cleveland vs. New York was scheduled to open the East Finals on May 19, 2026

Game-day injury handling is live because the bot reads the current official injury report PDF for the requested scheduled game date.

The prediction model is a trained scikit-learn system. It is not a betting-market model yet. Stronger next versions would add:

- live team stats from an NBA stats feed
- deeper player impact estimates
- travel effects
- series-state priors
- historical model training and backtesting

## ML learning loop

The bot stores each prediction snapshot locally. The main Python pipeline trains a probability-focused sklearn model from labeled game examples.

1. Ask for a prediction before tip-off.
2. After the game, send a result message like `/result spurs 108 vs thunder 114`.
3. The bot appends that labeled example to the historical dataset.
4. The sklearn model can retrain so future predictions use the larger dataset.

Trained model weights are stored in `data/trained-model.json`.
Prediction history is stored in `data/prediction-history.json`.
Historical labeled games are stored in `data/historical-games.json`.

## Backtesting

Backtesting simulates past prediction days without letting the model see future games. The report is saved to `data/backtest-report.json` and compares models using:

- accuracy: how often the winner was correct
- log loss: whether the probabilities were honest
- Brier score: how close the probabilities were to the actual result
- calibration: whether 60% predictions actually win about 60% of the time

Current winner-model candidates:

- probability ensemble
- regularized logistic regression
- standard logistic regression
- random forest
- histogram gradient boosting
