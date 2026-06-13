from __future__ import annotations

import json
from pathlib import Path

from .db import connect
from .team_directory import TEAM_DIRECTORY


ROOT_DIR = Path(__file__).resolve().parent.parent
HISTORICAL_GAMES_PATH = ROOT_DIR / "data" / "historical-games.json"


def load_historical_games() -> list[dict]:
    return json.loads(HISTORICAL_GAMES_PATH.read_text(encoding="utf-8"))


def upsert_team(connection, team_code: str) -> None:
    details = TEAM_DIRECTORY.get(team_code, {"name": team_code, "conference": None, "city": None})
    connection.execute(
        """
        insert into teams (id, code, name, conference, city)
        values (?, ?, ?, ?, ?)
        on conflict(id) do update set
          code = excluded.code,
          name = excluded.name,
          conference = excluded.conference,
          city = excluded.city
        """,
        (team_code, team_code, details["name"], details["conference"], details["city"]),
    )


def build_game_row(example: dict) -> tuple:
    game_id = example["id"]
    season = "2025-26"
    game_date = "2026-01-01"
    home_team = example["homeTeam"]
    away_team = example["awayTeam"]
    home_win = int(example["homeWin"])
    home_score = example.get("actualHomeScore")
    away_score = example.get("actualAwayScore")
    status = "final" if home_score is not None and away_score is not None else "historical_seed"
    source = "seed_historical_games_json"

    return (
        game_id,
        season,
        game_date,
        None,
        status,
        home_team,
        away_team,
        home_score,
        away_score,
        home_win,
        0,
        None,
        source,
    )


def build_training_row(example: dict) -> tuple:
    features = example["features"]
    return (
        example["id"],
        "2025-26",
        "2026-01-01",
        example["homeTeam"],
        example["awayTeam"],
        features.get("offenseDiff"),
        features.get("defenseDiff"),
        features.get("paceDiff"),
        features.get("lastFiveMarginDiff"),
        features.get("lastFiveWinsDiff"),
        features.get("venueDiff"),
        features.get("injuryDiff"),
        features.get("headToHeadDiff"),
        features.get("starDiff"),
        features.get("restDiff"),
        int(example["homeWin"]),
    )


def main() -> None:
    examples = load_historical_games()

    with connect() as connection:
        for example in examples:
            upsert_team(connection, example["homeTeam"])
            upsert_team(connection, example["awayTeam"])

            connection.execute(
                """
                insert into games (
                  id, season, game_date, tipoff_at, status, home_team_id, away_team_id,
                  home_score, away_score, home_win, is_playoff, round, source
                )
                values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                on conflict(id) do update set
                  season = excluded.season,
                  game_date = excluded.game_date,
                  status = excluded.status,
                  home_team_id = excluded.home_team_id,
                  away_team_id = excluded.away_team_id,
                  home_score = excluded.home_score,
                  away_score = excluded.away_score,
                  home_win = excluded.home_win,
                  source = excluded.source
                """,
                build_game_row(example),
            )

            connection.execute(
                """
                insert into training_examples (
                  game_id, season, game_date, home_team_id, away_team_id,
                  offense_diff, defense_diff, pace_diff, last_five_margin_diff,
                  last_five_wins_diff, venue_diff, injury_diff, head_to_head_diff,
                  star_diff, rest_diff, home_win
                )
                values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                on conflict(game_id) do update set
                  season = excluded.season,
                  game_date = excluded.game_date,
                  home_team_id = excluded.home_team_id,
                  away_team_id = excluded.away_team_id,
                  offense_diff = excluded.offense_diff,
                  defense_diff = excluded.defense_diff,
                  pace_diff = excluded.pace_diff,
                  last_five_margin_diff = excluded.last_five_margin_diff,
                  last_five_wins_diff = excluded.last_five_wins_diff,
                  venue_diff = excluded.venue_diff,
                  injury_diff = excluded.injury_diff,
                  head_to_head_diff = excluded.head_to_head_diff,
                  star_diff = excluded.star_diff,
                  rest_diff = excluded.rest_diff,
                  home_win = excluded.home_win
                """,
                build_training_row(example),
            )

    print(f"Seeded {len(examples)} historical training examples into SQLite.")


if __name__ == "__main__":
    main()
