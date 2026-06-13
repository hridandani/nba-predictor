from __future__ import annotations

from collections import defaultdict
from datetime import date

from .db import connect


def get_completed_games(connection) -> list[dict]:
    query = """
    select
      g.id,
      g.season,
      g.game_date,
      g.home_team_id,
      g.away_team_id,
      g.home_win,
      home_stats.offensive_rating as home_off_rating,
      home_stats.defensive_rating as home_def_rating,
      home_stats.pace as home_pace,
      home_stats.effective_fg_pct as home_efg_pct,
      home_stats.rebound_rate as home_rebound_rate,
      home_stats.turnover_rate as home_turnover_rate,
      home_stats.free_throw_rate as home_free_throw_rate,
      home_stats.assists as home_assists,
      home_stats.rebounds as home_rebounds,
      home_stats.steals as home_steals,
      home_stats.blocks as home_blocks,
      home_stats.turnovers as home_turnovers,
      home_stats.points as home_points,
      away_stats.offensive_rating as away_off_rating,
      away_stats.defensive_rating as away_def_rating,
      away_stats.pace as away_pace,
      away_stats.effective_fg_pct as away_efg_pct,
      away_stats.rebound_rate as away_rebound_rate,
      away_stats.turnover_rate as away_turnover_rate,
      away_stats.free_throw_rate as away_free_throw_rate,
      away_stats.assists as away_assists,
      away_stats.rebounds as away_rebounds,
      away_stats.steals as away_steals,
      away_stats.blocks as away_blocks,
      away_stats.turnovers as away_turnovers,
      away_stats.points as away_points
    from games g
    join team_game_stats home_stats
      on home_stats.game_id = g.id and home_stats.team_id = g.home_team_id
    join team_game_stats away_stats
      on away_stats.game_id = g.id and away_stats.team_id = g.away_team_id
    where g.home_score is not null and g.away_score is not null
    order by g.game_date asc, g.id asc
    """
    rows = connection.execute(query).fetchall()
    return [dict(row) for row in rows]


def get_player_game_rows(connection) -> list[dict]:
    rows = connection.execute(
        """
        select
          pgs.game_id,
          g.game_date,
          pgs.team_id,
          pgs.player_id,
          p.full_name,
          pgs.points,
          pgs.rebounds,
          pgs.assists,
          pgs.minutes,
          pgs.started
        from player_game_stats pgs
        join players p on p.id = pgs.player_id
        join games g on g.id = pgs.game_id
        where pgs.points is not null
        order by g.game_date asc, pgs.game_id asc
        """
    ).fetchall()
    return [dict(row) for row in rows]


def get_injury_rows(connection) -> list[dict]:
    rows = connection.execute(
        """
        select
          report_date,
          game_id,
          team_id,
          player_name,
          status
        from injury_reports
        order by report_date asc, id asc
        """
    ).fetchall()
    return [dict(row) for row in rows]


def to_iso_date(raw: str) -> date:
    return date.fromisoformat(raw)


def average(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def standard_deviation(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = average(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return variance ** 0.5


def canonicalize_name(name: str) -> str:
    return (
        name.lower()
        .replace(".", "")
        .replace("’", "'")
        .replace(",", " ")
        .replace("-", " ")
        .replace(" jr", "")
        .replace(" sr", "")
        .replace(" iii", "")
        .replace(" ii", "")
        .replace(" iv", "")
        .strip()
    )


def average_top_two_scorers(player_rows: list[dict]) -> float:
    by_player: dict[str, list[float]] = defaultdict(list)
    for row in player_rows:
        by_player[row["player_id"]].append(float(row["points"]))

    player_averages = [
        average(points)
        for points in by_player.values()
        if points
    ]
    player_averages.sort(reverse=True)
    return average(player_averages[:2]) if player_averages else 0.0


def recent_team_games(previous_games_by_team: dict[str, list[dict]], team_id: str, before_date: str, limit: int | None = None) -> list[dict]:
    candidates = [
        game for game in previous_games_by_team[team_id]
        if game["game_date"] < before_date
    ]
    return candidates[-limit:] if limit else candidates


def compute_home_away_record(games: list[dict], team_id: str, is_home: bool) -> tuple[int, int]:
    wins = 0
    total = 0
    for game in games:
        if is_home and game["home_team_id"] != team_id:
            continue
        if not is_home and game["away_team_id"] != team_id:
            continue
        total += 1
        if is_home and game["home_win"]:
            wins += 1
        if not is_home and not game["home_win"]:
            wins += 1
    return wins, total


def team_margin_for_game(game: dict, team_id: str) -> float:
    if game["home_team_id"] == team_id:
        return float(game["home_points"] - game["away_points"])
    return float(game["away_points"] - game["home_points"])


def team_points_for_game(game: dict, team_id: str) -> float:
    if game["home_team_id"] == team_id:
        return float(game["home_points"])
    return float(game["away_points"])


def team_points_against_game(game: dict, team_id: str) -> float:
    if game["home_team_id"] == team_id:
        return float(game["away_points"])
    return float(game["home_points"])


def team_stat_for_game(game: dict, team_id: str, stat_key: str) -> float:
    prefix = "home" if game["home_team_id"] == team_id else "away"
    value = game.get(f"{prefix}_{stat_key}")
    if value in (None, ""):
        return 0.0
    return float(value)


def average_team_stat(games: list[dict], team_id: str, stat_key: str) -> float:
    return average([team_stat_for_game(game, team_id, stat_key) for game in games])


def team_days_rest(games: list[dict], before_date: str) -> int:
    if not games:
        return 3
    last_game_date = to_iso_date(games[-1]["game_date"])
    current = to_iso_date(before_date)
    return max(0, (current - last_game_date).days - 1)


def days_since_last_game(games: list[dict], before_date: str) -> int | None:
    if not games:
        return None
    last_game_date = to_iso_date(games[-1]["game_date"])
    current = to_iso_date(before_date)
    return max(0, (current - last_game_date).days)


def is_back_to_back(games: list[dict], before_date: str) -> int:
    return 1 if days_since_last_game(games, before_date) == 1 else 0


def count_recent_games_in_days(games: list[dict], before_date: str, days: int) -> int:
    current = to_iso_date(before_date)
    count = 0
    for game in games:
        game_age = (current - to_iso_date(game["game_date"])).days
        if 0 < game_age <= days:
            count += 1
    return count


def head_to_head_diff(previous_games: list[dict], home_team_id: str, away_team_id: str) -> int:
    home_wins = 0
    away_wins = 0
    for game in previous_games:
        teams = {game["home_team_id"], game["away_team_id"]}
        if teams != {home_team_id, away_team_id}:
            continue
        if game["home_team_id"] == home_team_id and game["home_win"]:
            home_wins += 1
        elif game["away_team_id"] == home_team_id and not game["home_win"]:
            home_wins += 1
        else:
            away_wins += 1
    return home_wins - away_wins


def recent_player_rows(previous_player_rows_by_team: dict[str, list[dict]], team_id: str, before_date: str, limit_games: int = 10) -> list[dict]:
    relevant = [
        row for row in previous_player_rows_by_team[team_id]
        if row["game_date"] < before_date
    ]
    seen_games: list[str] = []
    filtered: list[dict] = []

    for row in reversed(relevant):
        if row["game_id"] not in seen_games:
            seen_games.append(row["game_id"])
        if len(seen_games) > limit_games:
            break
        filtered.append(row)

    return list(reversed(filtered))


def top_rotation_minutes_load(player_rows: list[dict]) -> float:
    by_game: dict[str, list[float]] = defaultdict(list)
    for row in player_rows:
        if row.get("minutes") is None:
            continue
        by_game[row["game_id"]].append(float(row["minutes"]))

    game_loads = [
        sum(sorted(minutes, reverse=True)[:7])
        for minutes in by_game.values()
        if minutes
    ]
    return average(game_loads)


def build_player_impact_map(player_rows: list[dict]) -> dict[str, float]:
    by_player: dict[str, list[dict]] = defaultdict(list)
    for row in player_rows:
        if row.get("full_name"):
            by_player[canonicalize_name(row["full_name"])].append(row)

    impacts: dict[str, float] = {}
    for name, rows in by_player.items():
        points = average([float(row.get("points") or 0) for row in rows])
        rebounds = average([float(row.get("rebounds") or 0) for row in rows])
        assists = average([float(row.get("assists") or 0) for row in rows])
        impacts[name] = points * 0.34 + rebounds * 0.12 + assists * 0.18
    return impacts


def injury_penalty_for_game(
    injury_rows_by_game: dict[str, list[dict]],
    injury_rows_by_date_team: dict[tuple[str, str], list[dict]],
    team_id: str,
    game_id: str,
    game_date: str,
    recent_players: list[dict],
) -> float:
    status_weight = {
        "out": 1.0,
        "doubtful": 0.75,
        "questionable": 0.45,
        "probable": 0.15,
    }
    reports = [
        *injury_rows_by_game.get(game_id, []),
        *injury_rows_by_date_team.get((game_date, team_id), []),
    ]
    if not reports:
        return 0.0

    impacts = build_player_impact_map(recent_players)
    penalty = 0.0
    seen: set[tuple[str, str]] = set()
    for report in reports:
        if report["team_id"] != team_id:
            continue
        key = (canonicalize_name(report["player_name"]), report["status"].lower())
        if key in seen:
            continue
        seen.add(key)
        penalty += impacts.get(key[0], 1.8) * status_weight.get(key[1], 0.0)
    return penalty


def build_training_examples(games: list[dict], player_rows: list[dict], injury_rows: list[dict] | None = None) -> list[dict]:
    previous_games_by_team: dict[str, list[dict]] = defaultdict(list)
    previous_player_rows_by_team: dict[str, list[dict]] = defaultdict(list)
    all_previous_games: list[dict] = []
    examples: list[dict] = []
    player_rows_by_game: dict[str, list[dict]] = defaultdict(list)
    injury_rows_by_game: dict[str, list[dict]] = defaultdict(list)
    injury_rows_by_date_team: dict[tuple[str, str], list[dict]] = defaultdict(list)

    for row in player_rows:
        player_rows_by_game[row["game_id"]].append(row)
    for row in injury_rows or []:
        if row.get("game_id"):
            injury_rows_by_game[row["game_id"]].append(row)
        injury_rows_by_date_team[(row["report_date"], row["team_id"])].append(row)

    for game in games:
        home_team = game["home_team_id"]
        away_team = game["away_team_id"]
        game_date = game["game_date"]

        home_recent_all = recent_team_games(previous_games_by_team, home_team, game_date)
        away_recent_all = recent_team_games(previous_games_by_team, away_team, game_date)
        home_recent_five = recent_team_games(previous_games_by_team, home_team, game_date, limit=5)
        away_recent_five = recent_team_games(previous_games_by_team, away_team, game_date, limit=5)
        home_recent_ten = recent_team_games(previous_games_by_team, home_team, game_date, limit=10)
        away_recent_ten = recent_team_games(previous_games_by_team, away_team, game_date, limit=10)
        home_recent_players = recent_player_rows(previous_player_rows_by_team, home_team, game_date, limit_games=10)
        away_recent_players = recent_player_rows(previous_player_rows_by_team, away_team, game_date, limit_games=10)
        home_recent_players_three = recent_player_rows(previous_player_rows_by_team, home_team, game_date, limit_games=3)
        away_recent_players_three = recent_player_rows(previous_player_rows_by_team, away_team, game_date, limit_games=3)

        if len(home_recent_five) < 5 or len(away_recent_five) < 5:
            previous_games_by_team[home_team].append(game)
            previous_games_by_team[away_team].append(game)
            all_previous_games.append(game)
            continue

        home_home_wins, home_home_total = compute_home_away_record(home_recent_all, home_team, is_home=True)
        away_away_wins, away_away_total = compute_home_away_record(away_recent_all, away_team, is_home=False)
        venue_diff = (
            (home_home_wins / home_home_total) if home_home_total else 0.5
        ) - (
            (away_away_wins / away_away_total) if away_away_total else 0.5
        )
        home_injury_penalty = injury_penalty_for_game(
            injury_rows_by_game,
            injury_rows_by_date_team,
            home_team,
            game["id"],
            game_date,
            home_recent_players,
        )
        away_injury_penalty = injury_penalty_for_game(
            injury_rows_by_game,
            injury_rows_by_date_team,
            away_team,
            game["id"],
            game_date,
            away_recent_players,
        )

        example = {
            "id": game["id"],
            "awayTeam": away_team,
            "homeTeam": home_team,
            "homeWin": int(game["home_win"]),
            "features": {
                "offenseDiff": average([g["home_off_rating"] if g["home_team_id"] == home_team else g["away_off_rating"] for g in home_recent_ten])
                - average([g["home_off_rating"] if g["home_team_id"] == away_team else g["away_off_rating"] for g in away_recent_ten]),
                "defenseDiff": average([g["home_def_rating"] if g["home_team_id"] == away_team else g["away_def_rating"] for g in away_recent_ten])
                - average([g["home_def_rating"] if g["home_team_id"] == home_team else g["away_def_rating"] for g in home_recent_ten]),
                "paceDiff": average([g["home_pace"] if g["home_team_id"] == home_team else g["away_pace"] for g in home_recent_ten])
                - average([g["home_pace"] if g["home_team_id"] == away_team else g["away_pace"] for g in away_recent_ten]),
                "effectiveFgDiff": average_team_stat(home_recent_ten, home_team, "efg_pct")
                - average_team_stat(away_recent_ten, away_team, "efg_pct"),
                "reboundRateDiff": average_team_stat(home_recent_ten, home_team, "rebound_rate")
                - average_team_stat(away_recent_ten, away_team, "rebound_rate"),
                "turnoverRateDiff": average_team_stat(away_recent_ten, away_team, "turnover_rate")
                - average_team_stat(home_recent_ten, home_team, "turnover_rate"),
                "freeThrowRateDiff": average_team_stat(home_recent_ten, home_team, "free_throw_rate")
                - average_team_stat(away_recent_ten, away_team, "free_throw_rate"),
                "assistDiff": average_team_stat(home_recent_ten, home_team, "assists")
                - average_team_stat(away_recent_ten, away_team, "assists"),
                "reboundDiff": average_team_stat(home_recent_ten, home_team, "rebounds")
                - average_team_stat(away_recent_ten, away_team, "rebounds"),
                "defensiveActivityDiff": (
                    average_team_stat(home_recent_ten, home_team, "steals")
                    + average_team_stat(home_recent_ten, home_team, "blocks")
                ) - (
                    average_team_stat(away_recent_ten, away_team, "steals")
                    + average_team_stat(away_recent_ten, away_team, "blocks")
                ),
                "turnoverCountDiff": average_team_stat(away_recent_ten, away_team, "turnovers")
                - average_team_stat(home_recent_ten, home_team, "turnovers"),
                "lastFiveMarginDiff": average([team_margin_for_game(g, home_team) for g in home_recent_five])
                - average([team_margin_for_game(g, away_team) for g in away_recent_five]),
                "lastFiveWinsDiff": sum(1 for g in home_recent_five if team_margin_for_game(g, home_team) > 0)
                - sum(1 for g in away_recent_five if team_margin_for_game(g, away_team) > 0),
                "venueDiff": venue_diff,
                "injuryDiff": away_injury_penalty - home_injury_penalty,
                "headToHeadDiff": head_to_head_diff(all_previous_games, home_team, away_team),
                "starDiff": average_top_two_scorers(home_recent_players) - average_top_two_scorers(away_recent_players),
                "restDiff": team_days_rest(home_recent_all, game_date) - team_days_rest(away_recent_all, game_date),
                "backToBackDiff": is_back_to_back(away_recent_all, game_date) - is_back_to_back(home_recent_all, game_date),
                "threeInFourDiff": count_recent_games_in_days(away_recent_all, game_date, 3)
                - count_recent_games_in_days(home_recent_all, game_date, 3),
                "gamesLastSevenDiff": count_recent_games_in_days(away_recent_all, game_date, 7)
                - count_recent_games_in_days(home_recent_all, game_date, 7),
                "minutesLoadDiff": top_rotation_minutes_load(away_recent_players_three)
                - top_rotation_minutes_load(home_recent_players_three),
                "recentPointsForDiff": average([team_points_for_game(g, home_team) for g in home_recent_ten])
                - average([team_points_for_game(g, away_team) for g in away_recent_ten]),
                "recentPointsAgainstDiff": average([team_points_against_game(g, away_team) for g in away_recent_ten])
                - average([team_points_against_game(g, home_team) for g in home_recent_ten]),
                "recentTotalDiff": average([team_points_for_game(g, home_team) + team_points_against_game(g, home_team) for g in home_recent_ten])
                - average([team_points_for_game(g, away_team) + team_points_against_game(g, away_team) for g in away_recent_ten]),
                "scoringVolatilityDiff": standard_deviation([team_points_for_game(g, home_team) for g in home_recent_ten])
                - standard_deviation([team_points_for_game(g, away_team) for g in away_recent_ten]),
            },
            "actualHomeScore": game["home_points"],
            "actualAwayScore": game["away_points"],
        }
        examples.append(example)

        previous_games_by_team[home_team].append(game)
        previous_games_by_team[away_team].append(game)
        all_previous_games.append(game)
        for player_row in player_rows_by_game.get(game["id"], []):
            previous_player_rows_by_team[player_row["team_id"]].append(player_row)

    return examples


def ensure_training_example_columns(connection) -> None:
    existing = {
        row["name"]
        for row in connection.execute("pragma table_info(training_examples)").fetchall()
    }
    columns = {
        "back_to_back_diff": "real",
        "three_in_four_diff": "real",
        "games_last_seven_diff": "real",
        "minutes_load_diff": "real",
        "effective_fg_diff": "real",
        "rebound_rate_diff": "real",
        "turnover_rate_diff": "real",
        "free_throw_rate_diff": "real",
        "assist_diff": "real",
        "rebound_diff": "real",
        "defensive_activity_diff": "real",
        "turnover_count_diff": "real",
    }
    for name, column_type in columns.items():
        if name not in existing:
            connection.execute(f"alter table training_examples add column {name} {column_type}")


def write_training_examples(connection, examples: list[dict]) -> int:
    ensure_training_example_columns(connection)
    connection.execute("delete from training_examples")
    inserted = 0
    for example in examples:
        features = example["features"]
        connection.execute(
            """
            insert into training_examples (
              game_id, season, game_date, home_team_id, away_team_id,
              offense_diff, defense_diff, pace_diff, last_five_margin_diff,
              last_five_wins_diff, venue_diff, injury_diff, head_to_head_diff,
              star_diff, rest_diff, back_to_back_diff, three_in_four_diff,
              games_last_seven_diff, minutes_load_diff, recent_points_for_diff,
              recent_points_against_diff, recent_total_diff, scoring_volatility_diff,
              effective_fg_diff, rebound_rate_diff, turnover_rate_diff,
              free_throw_rate_diff, assist_diff, rebound_diff,
              defensive_activity_diff, turnover_count_diff, home_win
            )
            values (?, ?, (select game_date from games where id = ?), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            on conflict(game_id) do update set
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
              back_to_back_diff = excluded.back_to_back_diff,
              three_in_four_diff = excluded.three_in_four_diff,
              games_last_seven_diff = excluded.games_last_seven_diff,
              minutes_load_diff = excluded.minutes_load_diff,
              recent_points_for_diff = excluded.recent_points_for_diff,
              recent_points_against_diff = excluded.recent_points_against_diff,
              recent_total_diff = excluded.recent_total_diff,
              scoring_volatility_diff = excluded.scoring_volatility_diff,
              effective_fg_diff = excluded.effective_fg_diff,
              rebound_rate_diff = excluded.rebound_rate_diff,
              turnover_rate_diff = excluded.turnover_rate_diff,
              free_throw_rate_diff = excluded.free_throw_rate_diff,
              assist_diff = excluded.assist_diff,
              rebound_diff = excluded.rebound_diff,
              defensive_activity_diff = excluded.defensive_activity_diff,
              turnover_count_diff = excluded.turnover_count_diff,
              home_win = excluded.home_win
            """,
            (
                example["id"],
                "2025-26",
                example["id"],
                example["homeTeam"],
                example["awayTeam"],
                features["offenseDiff"],
                features["defenseDiff"],
                features["paceDiff"],
                features["lastFiveMarginDiff"],
                features["lastFiveWinsDiff"],
                features["venueDiff"],
                features["injuryDiff"],
                features["headToHeadDiff"],
                features["starDiff"],
                features["restDiff"],
                features["backToBackDiff"],
                features["threeInFourDiff"],
                features["gamesLastSevenDiff"],
                features["minutesLoadDiff"],
                features["recentPointsForDiff"],
                features["recentPointsAgainstDiff"],
                features["recentTotalDiff"],
                features["scoringVolatilityDiff"],
                features["effectiveFgDiff"],
                features["reboundRateDiff"],
                features["turnoverRateDiff"],
                features["freeThrowRateDiff"],
                features["assistDiff"],
                features["reboundDiff"],
                features["defensiveActivityDiff"],
                features["turnoverCountDiff"],
                example["homeWin"],
            ),
        )
        inserted += 1
    return inserted


def main() -> None:
    with connect() as connection:
        games = get_completed_games(connection)
        player_rows = get_player_game_rows(connection)
        injury_rows = get_injury_rows(connection)
        examples = build_training_examples(games, player_rows, injury_rows)
        inserted = write_training_examples(connection, examples)
    print(f"Generated {inserted} training examples from real ingested games.")


if __name__ == "__main__":
    main()
