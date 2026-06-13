from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, timedelta

from .balldontlie_client import BalldontlieClient
from .db import connect
from .team_directory import TEAM_DIRECTORY


TEAM_ID_BY_CODE = {
    "ATL": 1,
    "BOS": 2,
    "BKN": 3,
    "CHA": 4,
    "CHI": 5,
    "CLE": 6,
    "DAL": 7,
    "DEN": 8,
    "DET": 9,
    "GSW": 10,
    "HOU": 11,
    "IND": 12,
    "LAC": 13,
    "LAL": 14,
    "MEM": 15,
    "MIA": 16,
    "MIL": 17,
    "MIN": 18,
    "NOP": 19,
    "NYK": 20,
    "OKC": 21,
    "ORL": 22,
    "PHI": 23,
    "PHX": 24,
    "POR": 25,
    "SAC": 26,
    "SAS": 27,
    "TOR": 28,
    "UTA": 29,
    "WAS": 30,
}

TEAM_CODE_BY_ID = {value: key for key, value in TEAM_ID_BY_CODE.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", help="Date in YYYY-MM-DD format")
    parser.add_argument("--from-date", help="Start date in YYYY-MM-DD format")
    parser.add_argument("--to-date", help="End date in YYYY-MM-DD format")
    return parser.parse_args()


def iter_dates(args: argparse.Namespace) -> list[str]:
    if args.date:
        return [args.date]
    if not args.from_date or not args.to_date:
        raise SystemExit("Use --date or both --from-date and --to-date.")

    start = date.fromisoformat(args.from_date)
    end = date.fromisoformat(args.to_date)
    if end < start:
        raise SystemExit("--to-date must be on or after --from-date.")

    values = []
    current = start
    while current <= end:
        values.append(current.isoformat())
        current += timedelta(days=1)
    return values


def upsert_team_if_missing(connection, team_code: str) -> None:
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


def sync_injuries_for_date(client: BalldontlieClient, report_date: str) -> int:
    cursor = None
    all_rows: list[dict] = []

    while True:
        payload = client.list_player_injuries(dates=[report_date], per_page=100, cursor=cursor)
        all_rows.extend(payload.get("data", []))
        cursor = payload.get("meta", {}).get("next_cursor")
        if cursor is None:
            break

    inserted = 0
    grouped_counts = defaultdict(int)

    with connect() as connection:
        connection.execute(
            "delete from injury_reports where report_date = ? and source = ?",
            (report_date, "balldontlie/player_injuries"),
        )
        for row in all_rows:
            team = row.get("team") or {}
            player = row.get("player") or {}
            team_id = team.get("id")
            team_code = TEAM_CODE_BY_ID.get(team_id)
            if not team_code:
                continue

            upsert_team_if_missing(connection, team_code)
            player_id = str(player["id"]) if player.get("id") is not None else None
            player_name = " ".join(part for part in [player.get("first_name"), player.get("last_name")] if part).strip()
            status = row.get("status") or "Unknown"
            description = row.get("description") or ""

            if player_id and player_name:
                connection.execute(
                    """
                    insert into players (id, team_id, full_name, first_name, last_name, is_active)
                    values (?, ?, ?, ?, ?, 1)
                    on conflict(id) do update set
                      team_id = excluded.team_id,
                      full_name = excluded.full_name,
                      first_name = excluded.first_name,
                      last_name = excluded.last_name
                    """,
                    (player_id, team_code, player_name, player.get("first_name"), player.get("last_name")),
                )

            connection.execute(
                """
                insert into injury_reports (
                  report_date, team_id, player_id, player_name, status, reason, source
                )
                values (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report_date,
                    team_code,
                    player_id,
                    player_name or "Unknown Player",
                    status,
                    description,
                    "balldontlie/player_injuries",
                ),
            )
            inserted += 1
            grouped_counts[team_code] += 1
        connection.commit()

    print(f"Imported {inserted} injury rows for {report_date} from BALLDONTLIE.")
    if grouped_counts:
        print("Teams updated:")
        for code in sorted(grouped_counts):
            print(f"- {code}: {grouped_counts[code]}")
    return inserted


def main() -> None:
    args = parse_args()
    client = BalldontlieClient()
    report_dates = iter_dates(args)
    total = 0
    for report_date in report_dates:
        total += sync_injuries_for_date(client, report_date)
    if len(report_dates) > 1:
        print(f"Imported {total} total injury rows from BALLDONTLIE.")


if __name__ == "__main__":
    main()
