# Backend

This folder is the first real backend step for the ML app.

It gives us:

- a local SQLite development database
- a schema that mirrors the ML app structure
- a seed ingestion path from the existing historical training data
- a first official NBA stats ingestion script for historical games

## Files

- `config.py`: database configuration
- `db.py`: SQLite connection helper
- `schema_sqlite.sql`: local development schema
- `init_db.py`: creates the database tables
- `seed_training_data.py`: loads `data/historical-games.json` into the database
- `nba_stats_client.py`: official NBA stats client powered by the `nba_api` Python package
- `ingest_historical_games.py`: pulls real historical games from official NBA stats endpoints
- `ingest_player_game_stats.py`: pulls real player box scores for ingested games
- `balldontlie_client.py`: BALLDONTLIE NBA API client
- `sync_balldontlie_injuries.py`: imports player injury rows from BALLDONTLIE into the local DB
- `sync_data_and_train.py`: refreshes data sources, rebuilds features, and retrains the sklearn model
- `generate_training_examples.py`: builds ML-ready feature rows from real ingested games
- `export_training_examples.py`: exports DB training rows back to `data/historical-games.json`
- `team_directory.py`: team lookup metadata for seeding

Install Python dependencies:

```bash
.venv-ml/bin/pip install -r backend/requirements.txt
```

## Run locally

Initialize the database:

```bash
python3 -m backend.init_db
```

Seed the historical training examples:

```bash
python3 -m backend.seed_training_data
```

Try the real historical ingest:

```bash
python3 -m backend.ingest_historical_games
python3 -m backend.ingest_player_game_stats
```

Generate ML-ready examples from the real ingested games:

```bash
python3 -m backend.generate_training_examples
python3 -m backend.export_training_examples
```

Train the fuller Python ML model:

```bash
.venv-ml/bin/python -m backend.train_full_ml
```

Refresh NBA API data, rebuild training rows, export data, and retrain:

```bash
.venv-ml/bin/python -m backend.sync_data_and_train
```

If you have a BALLDONTLIE API key, you can also import injuries into the database:

```bash
export BALLDONTLIE_API_KEY=your_key_here
python3 -m backend.sync_balldontlie_injuries --date 2026-05-26
```

This is useful because BALLDONTLIE exposes a structured `player_injuries` endpoint, which is a better long-term training source than relying only on the official PDF scrape.

To sync an injury date range:

```bash
python3 -m backend.sync_balldontlie_injuries --from-date 2026-05-18 --to-date 2026-06-10
```

## Why SQLite first

This keeps local development simple while we build:

- real ingestion
- feature generation
- training pipelines
- prediction serving

The repo still includes [schema.sql](/Users/hridayandani/Downloads/NBA/schema.sql) as the production-style relational schema to carry into Postgres later.

## Official sources used

- `stats.nba.com/stats/leaguegamefinder`
- `stats.nba.com/stats/boxscoretraditionalv2`
- `stats.nba.com/stats/boxscoreadvancedv2`
- `api.balldontlie.io/v1/player_injuries`

Ballislife is not wired as a data source because it does not provide the structured NBA game/player/injury API this model needs. BALLDONTLIE is the basketball API source supported by this backend.
