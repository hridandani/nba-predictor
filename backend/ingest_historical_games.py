from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime

from .db import connect
from .nba_stats_client import NbaStatsClient
from .team_directory import TEAM_DIRECTORY


DEFAULT_SEASON = "2025-26"
DEFAULT_SEASON_TYPE = "Regular Season"


def upsert_team(connection, team_code: str) -> None:
    team = TEAM_DIRECTORY.get(team_code)
    if not team:
        return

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
        (team_code, team_code, team["name"], team["conference"], team["city"]),
    )


def parse_game_date(raw: str) -> str:
    for pattern in ("%Y-%m-%d", "%b %d, %Y"):
        try:
            return datetime.strptime(raw, pattern).date().isoformat()
        except ValueError:
            continue
    raise ValueError(f"Unsupported game date format: {raw}")


def normalize_team_code(team_abbreviation: str) -> str:
    if team_abbreviation == "UTH":
        return "UTA"
    if team_abbreviation == "NOP":
        return "NOP"
    return team_abbreviation


def select_unique_games(team_game_rows: list[dict]) -> list[dict]:
    by_game_id: dict[str, list[dict]] = defaultdict(list)

    for row in team_game_rows:
        by_game_id[row["GAME_ID"]].append(row)

    unique_games: list[dict] = []
    for rows in by_game_id.values():
        if len(rows) != 2:
            continue
        unique_games.append(rows[0])

    return unique_games


def safe_float(value: object) -> float:
    if value in (None, ""):
        return 0.0
    return float(value)


def estimate_possessions(team_row: dict, opponent_row: dict) -> float:
    fga = safe_float(team_row["FGA"])
    fgm = safe_float(team_row["FGM"])
    fta = safe_float(team_row["FTA"])
    oreb = safe_float(team_row["OREB"])
    tov = safe_float(team_row["TOV"])
    dreb = safe_float(team_row["DREB"])

    opp_fga = safe_float(opponent_row["FGA"])
    opp_fgm = safe_float(opponent_row["FGM"])
    opp_fta = safe_float(opponent_row["FTA"])
    opp_oreb = safe_float(opponent_row["OREB"])
    opp_tov = safe_float(opponent_row["TOV"])
    opp_dreb = safe_float(opponent_row["DREB"])

    team_reb_denominator = oreb + opp_dreb
    opp_reb_denominator = opp_oreb + dreb
    team_orb_factor = 0 if team_reb_denominator == 0 else 1.07 * (oreb / team_reb_denominator) * (fga - fgm)
    opp_orb_factor = 0 if opp_reb_denominator == 0 else 1.07 * (opp_oreb / opp_reb_denominator) * (opp_fga - opp_fgm)

    team_possessions = fga + 0.4 * fta - team_orb_factor + tov
    opponent_possessions = opp_fga + 0.4 * opp_fta - opp_orb_factor + opp_tov
    return max(1.0, 0.5 * (team_possessions + opponent_possessions))


def estimate_pace(team_row: dict, opponent_row: dict, possessions: float) -> float:
    raw_minutes = safe_float(team_row["MIN"])
    # Team minutes are typically 240 in regulation and higher in OT.
    minutes_per_team = raw_minutes / 5 if raw_minutes else 48
    if minutes_per_team <= 0:
        minutes_per_team = 48
    return possessions * (48 / minutes_per_team)


def build_estimated_team_stats(team_row: dict, opponent_row: dict) -> dict:
    possessions = estimate_possessions(team_row, opponent_row)
    points = safe_float(team_row["PTS"])
    opponent_points = safe_float(opponent_row["PTS"])
    fgm = safe_float(team_row["FGM"])
    fg3m = safe_float(team_row["FG3M"])
    fga = safe_float(team_row["FGA"])
    fta = safe_float(team_row["FTA"])
    rebounds = safe_float(team_row["REB"])
    turnovers = safe_float(team_row["TOV"])
    offensive_rating = 100 * points / possessions
    defensive_rating = 100 * opponent_points / possessions
    effective_fg_pct = 0 if fga == 0 else (fgm + 0.5 * fg3m) / fga
    free_throw_rate = 0 if fga == 0 else fta / fga
    pace = estimate_pace(team_row, opponent_row, possessions)

    return {
        "offensive_rating": round(offensive_rating, 3),
        "defensive_rating": round(defensive_rating, 3),
        "pace": round(pace, 3),
        "effective_fg_pct": round(effective_fg_pct, 4),
        "rebound_rate": round(rebounds, 3),
        "turnover_rate": round(turnovers / possessions if possessions else 0, 4),
        "free_throw_rate": round(free_throw_rate, 4),
    }


def insert_game(connection, home_row: dict, away_row: dict, season: str, season_type: str) -> None:
    game_id = home_row["GAME_ID"]
    game_date = parse_game_date(home_row["GAME_DATE"])
    home_team = normalize_team_code(home_row["TEAM_ABBREVIATION"])
    away_team = normalize_team_code(away_row["TEAM_ABBREVIATION"])
    home_score = int(home_row["PTS"])
    away_score = int(away_row["PTS"])
    home_win = 1 if home_score > away_score else 0

    connection.execute(
        """
        insert into games (
          id, season, game_date, status, home_team_id, away_team_id,
          home_score, away_score, home_win, is_playoff, source
        )
        values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
        (
            game_id,
            season,
            game_date,
            "final",
            home_team,
            away_team,
            home_score,
            away_score,
            home_win,
            1 if season_type.lower() == "playoffs" else 0,
            f"stats.nba.com/leaguegamefinder/{season_type.lower().replace(' ', '-')}",
        ),
    )


def insert_team_game_stats(connection, game_id: str, home_row: dict, away_row: dict) -> None:
    rows = [(home_row, away_row), (away_row, home_row)]

    for team_row, opponent_row in rows:
        team_code = normalize_team_code(team_row["TEAM_ABBREVIATION"])
        estimated = build_estimated_team_stats(team_row, opponent_row)

        connection.execute(
            """
            insert into team_game_stats (
              game_id, team_id, is_home, offensive_rating, defensive_rating, pace,
              effective_fg_pct, rebound_rate, turnover_rate, free_throw_rate,
              assists, rebounds, steals, blocks, turnovers, points
            )
            values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            on conflict(game_id, team_id) do update set
              is_home = excluded.is_home,
              offensive_rating = excluded.offensive_rating,
              defensive_rating = excluded.defensive_rating,
              pace = excluded.pace,
              effective_fg_pct = excluded.effective_fg_pct,
              rebound_rate = excluded.rebound_rate,
              turnover_rate = excluded.turnover_rate,
              free_throw_rate = excluded.free_throw_rate,
              assists = excluded.assists,
              rebounds = excluded.rebounds,
              steals = excluded.steals,
              blocks = excluded.blocks,
              turnovers = excluded.turnovers,
              points = excluded.points
            """,
            (
                game_id,
                team_code,
                int(team_row["MATCHUP"].find("vs.") != -1),
                estimated["offensive_rating"],
                estimated["defensive_rating"],
                estimated["pace"],
                estimated["effective_fg_pct"],
                estimated["rebound_rate"],
                estimated["turnover_rate"],
                estimated["free_throw_rate"],
                team_row.get("AST"),
                team_row.get("REB"),
                team_row.get("STL"),
                team_row.get("BLK"),
                team_row.get("TOV"),
                team_row.get("PTS"),
            ),
        )


def ingest_season(season: str, season_type: str, limit: int | None = None) -> int:
    client = NbaStatsClient()
    team_game_rows = client.fetch_team_games(season, season_type)
    unique_games = select_unique_games(team_game_rows)

    inserted = 0
    with connect() as connection:
        for seed_row in unique_games[:limit] if limit else unique_games:
            game_id = seed_row["GAME_ID"]
            game_rows = [row for row in team_game_rows if row["GAME_ID"] == game_id]
            if len(game_rows) != 2:
                continue

            home_row = next((row for row in game_rows if row["MATCHUP"].find("vs.") != -1), None)
            away_row = next((row for row in game_rows if row["MATCHUP"].find("@") != -1), None)
            if not home_row or not away_row:
                continue

            home_team = normalize_team_code(home_row["TEAM_ABBREVIATION"])
            away_team = normalize_team_code(away_row["TEAM_ABBREVIATION"])
            upsert_team(connection, home_team)
            upsert_team(connection, away_team)
            insert_game(connection, home_row, away_row, season, season_type)

            insert_team_game_stats(connection, game_id, home_row, away_row)
            inserted += 1
        connection.commit()

    print(f"Ingested {inserted} games for {season} {season_type} from official NBA stats endpoints.")
    return inserted


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", default=DEFAULT_SEASON)
    parser.add_argument("--season-type", default=DEFAULT_SEASON_TYPE)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ingest_season(args.season, args.season_type, args.limit)


if __name__ == "__main__":
    main()
