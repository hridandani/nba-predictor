from __future__ import annotations

from .db import connect
from .nba_stats_client import NbaStatsClient


def split_name(full_name: str) -> tuple[str, str]:
    parts = full_name.strip().split(" ", 1)
    if len(parts) == 1:
        return parts[0], ""
    return parts[0], parts[1]


def safe_float(value: object) -> float | None:
    if value in (None, ""):
        return None
    if isinstance(value, str) and ":" in value:
        minutes, seconds = value.split(":")
        return int(minutes) + int(seconds) / 60
    return float(value)


def safe_int(value: object) -> int | None:
    if value in (None, ""):
        return None
    return int(float(value))


def ingest_game_player_stats(connection, client: NbaStatsClient, game_id: str) -> int:
    rows = client.fetch_boxscore_player_stats(game_id)
    inserted = 0

    for row in rows:
        player_id = row["PLAYER_ID"]
        team_code = row["TEAM_ABBREVIATION"]
        full_name = row["PLAYER_NAME"]
        first_name, last_name = split_name(full_name)

        connection.execute(
            """
            insert into players (id, team_id, full_name, first_name, last_name, position, is_active)
            values (?, ?, ?, ?, ?, ?, ?)
            on conflict(id) do update set
              team_id = excluded.team_id,
              full_name = excluded.full_name,
              first_name = excluded.first_name,
              last_name = excluded.last_name,
              position = excluded.position,
              is_active = excluded.is_active
            """,
            (
                player_id,
                team_code,
                full_name,
                first_name,
                last_name,
                row["START_POSITION"] or None,
                1,
            ),
        )

        connection.execute(
            """
            insert into player_game_stats (
              game_id, player_id, team_id, minutes, points, rebounds, assists, steals,
              blocks, turnovers, field_goal_attempts, field_goals_made,
              three_point_attempts, three_points_made, free_throw_attempts,
              free_throws_made, plus_minus, started
            )
            values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            on conflict(game_id, player_id) do update set
              team_id = excluded.team_id,
              minutes = excluded.minutes,
              points = excluded.points,
              rebounds = excluded.rebounds,
              assists = excluded.assists,
              steals = excluded.steals,
              blocks = excluded.blocks,
              turnovers = excluded.turnovers,
              field_goal_attempts = excluded.field_goal_attempts,
              field_goals_made = excluded.field_goals_made,
              three_point_attempts = excluded.three_point_attempts,
              three_points_made = excluded.three_points_made,
              free_throw_attempts = excluded.free_throw_attempts,
              free_throws_made = excluded.free_throws_made,
              plus_minus = excluded.plus_minus,
              started = excluded.started
            """,
            (
                game_id,
                player_id,
                team_code,
                safe_float(row["MIN"]),
                safe_int(row["PTS"]),
                safe_int(row["REB"]),
                safe_int(row["AST"]),
                safe_int(row["STL"]),
                safe_int(row["BLK"]),
                safe_int(row["TO"]),
                safe_int(row["FGA"]),
                safe_int(row["FGM"]),
                safe_int(row["FG3A"]),
                safe_int(row["FG3M"]),
                safe_int(row["FTA"]),
                safe_int(row["FTM"]),
                safe_int(row["PLUS_MINUS"]),
                1 if row["START_POSITION"] else 0,
            ),
        )
        inserted += 1

    return inserted


def main(limit: int | None = None) -> None:
    client = NbaStatsClient()
    with connect() as connection:
        rows = connection.execute(
            """
            select g.id
            from games g
            left join (
              select game_id, count(*) as player_count
              from player_game_stats
              group by game_id
            ) p on p.game_id = g.id
            where coalesce(p.player_count, 0) = 0
            order by g.game_date asc, g.id asc
            """
        ).fetchall()

        game_ids = [row["id"] for row in rows]
        if limit:
            game_ids = game_ids[:limit]

        game_count = 0
        player_rows = 0
        skipped_games = 0
        for game_id in game_ids:
            try:
                player_rows += ingest_game_player_stats(connection, client, game_id)
                game_count += 1
            except Exception as error:
                skipped_games += 1
                print(f"Skipped {game_id}: {error}")
                continue

            if game_count % 25 == 0:
                connection.commit()
                print(f"Committed through {game_count} games...")

        connection.commit()

    print(
        f"Ingested player game stats for {game_count} games and {player_rows} player rows. "
        f"Skipped {skipped_games} games."
    )


if __name__ == "__main__":
    main()
