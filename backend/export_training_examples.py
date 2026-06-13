from __future__ import annotations

import json
from pathlib import Path

from .db import connect
from .generate_training_examples import build_training_examples, get_completed_games, get_injury_rows, get_player_game_rows


ROOT_DIR = Path(__file__).resolve().parent.parent
EXPORT_PATH = ROOT_DIR / "data" / "historical-games.json"


def main() -> None:
    with connect() as connection:
        games = get_completed_games(connection)
        player_rows = get_player_game_rows(connection)
        injury_rows = get_injury_rows(connection)
        payload = build_training_examples(games, player_rows, injury_rows)

    EXPORT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Exported {len(payload)} training examples to {EXPORT_PATH}.")


if __name__ == "__main__":
    main()
