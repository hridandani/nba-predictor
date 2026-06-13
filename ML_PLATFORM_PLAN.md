# NBA Predictor Platform Plan

## What the current bot is

- Telegram bot with a small trainable logistic regression model
- Seeded team data
- Basic local learning loop

## What a real version should become

### 1. Data layer

Store:

- schedules
- team game logs
- team advanced stats
- player game logs
- injury reports
- head-to-head history
- rest/travel context
- betting closing lines for evaluation if desired

Recommended tables:

- `teams`
- `players`
- `games`
- `game_team_stats`
- `game_player_stats`
- `injury_reports`
- `predictions`
- `training_examples`
- `trained_models`

### 2. Training pipeline

Move from a hand-seeded dataset to:

- nightly feature generation
- labeled training examples from completed games
- train/validation split
- calibration checks
- backtesting by date

Model progression:

1. logistic regression baseline
2. gradient boosted trees
3. lineup-aware model with player availability features

### 3. Serving layer

Split the app into:

- bot/web API service
- worker for data ingestion
- worker for training
- Postgres database

### 4. Prediction quality rules

- never output tied scores
- clamp score ranges to realistic NBA bands
- separate winner probability from score projection
- fall back gracefully when injury data is missing

### 5. Product flow

- Telegram bot for chat UX
- admin dashboard for retraining and monitoring
- API endpoint for predictions

## Suggested build order

1. ingest real historical NBA game data
2. build proper feature tables
3. backtest logistic regression baseline
4. replace local polling bot with webhook deployment
5. add nightly retraining
6. add player-level availability and lineup features
