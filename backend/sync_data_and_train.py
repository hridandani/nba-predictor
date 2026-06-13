from __future__ import annotations

import argparse
from datetime import date, timedelta

from .balldontlie_client import BalldontlieClient
from .config import get_balldontlie_api_key
from .export_training_examples import main as export_training_examples
from .generate_training_examples import main as generate_training_examples
from .ingest_historical_games import ingest_season
from .ingest_player_game_stats import main as ingest_player_game_stats
from .train_full_ml import main as train_full_model
from .sync_balldontlie_injuries import sync_injuries_for_date


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Refresh NBA data sources and retrain the prediction model.")
    parser.add_argument("--season", default="2025-26", help="NBA season label, for example 2025-26.")
    parser.add_argument("--skip-nba-api", action="store_true", help="Skip nba_api game refresh.")
    parser.add_argument("--skip-player-stats", action="store_true", help="Skip missing player box-score backfill.")
    parser.add_argument("--injury-from", help="Optional BALLDONTLIE injury start date, YYYY-MM-DD.")
    parser.add_argument("--injury-to", help="Optional BALLDONTLIE injury end date, YYYY-MM-DD.")
    return parser.parse_args()


def iter_dates(start_raw: str, end_raw: str) -> list[str]:
    start = date.fromisoformat(start_raw)
    end = date.fromisoformat(end_raw)
    if end < start:
        raise SystemExit("--injury-to must be on or after --injury-from.")

    values = []
    current = start
    while current <= end:
        values.append(current.isoformat())
        current += timedelta(days=1)
    return values


def sync_balldontlie_injuries_if_configured(args: argparse.Namespace) -> None:
    if not args.injury_from and not args.injury_to:
        print("Skipping BALLDONTLIE injuries: no injury date range provided.")
        return
    if not args.injury_from or not args.injury_to:
        raise SystemExit("Use both --injury-from and --injury-to.")

    api_key = get_balldontlie_api_key()
    if not api_key:
        print("Skipping BALLDONTLIE injuries: missing BALLDONTLIE_API_KEY.")
        return

    client = BalldontlieClient(api_key=api_key)
    total = 0
    for report_date in iter_dates(args.injury_from, args.injury_to):
        total += sync_injuries_for_date(client, report_date)
    print(f"BALLDONTLIE injury rows imported: {total}")


def main() -> None:
    args = parse_args()

    if not args.skip_nba_api:
        try:
            ingest_season(args.season, "Regular Season")
            ingest_season(args.season, "Playoffs")
        except Exception as error:
            print(f"NBA API refresh failed, continuing with cached local NBA data: {error}")

    if not args.skip_player_stats:
        try:
            ingest_player_game_stats()
        except Exception as error:
            print(f"Player stat refresh failed, continuing with cached local player data: {error}")

    sync_balldontlie_injuries_if_configured(args)
    generate_training_examples()
    export_training_examples()
    train_full_model()


if __name__ == "__main__":
    main()
