# Schema Explanation

This is the first real backend step for the ML app.

The file [schema.sql](/Users/hridayandani/Downloads/NBA/schema.sql) creates the database structure we need.

## What each table means

### `teams`

Stores one row per NBA team.

### `players`

Stores one row per NBA player.

### `games`

Stores each scheduled or completed game:

- who played
- when they played
- final score
- whether the home team won

### `team_game_stats`

Stores team-level stats for a specific game, like:

- offensive rating
- defensive rating
- pace
- shooting efficiency

### `player_game_stats`

Stores each player’s box score for a game.

### `injury_reports`

Stores who was injured, questionable, out, etc. before a game.

### `training_examples`

This is the ML-ready table.

Each row is:

- one game
- one set of pregame features
- one label: `home_win`

This is what the model actually trains on.

### `predictions`

Stores what the bot predicted:

- winner
- probability
- projected score
- when the prediction was made

## Why this step matters

Before we train a serious model, we need a clean place to store:

- historical games
- player data
- injuries
- features
- labels

Without this, the model won’t be reliable.
