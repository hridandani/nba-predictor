# ML Target Spec

## Primary target

Predict the winner of the game.

## Modeling target

For training, represent that as:

- `home_win = 1` if the home team wins
- `home_win = 0` if the away team wins

This lets the model learn a clean binary classification problem while still answering the product question:

"Who will win the game?"

## Prediction timing

Each prediction must use only information available before tipoff.

Recommended snapshot time:

- 30 to 60 minutes before game start

## Allowed inputs

- team offensive rating before the game
- team defensive rating before the game
- pace
- last 5 games
- home record
- away record
- injuries and projected availability
- head-to-head record before the game
- star player stats before the game
- rest days

## Not allowed in training features

- final score of the target game
- in-game stats from the target game
- postgame injury updates
- any stat updated after tipoff for that same game

## Product output

The app/bot should return:

- predicted winner
- win probability
- projected score
- supporting reasons and stats

## Why this target

This is the simplest useful ML target for the product and gives us a strong baseline before we expand to:

- spread prediction
- total points prediction
- player prop prediction
- lineup-level simulation
