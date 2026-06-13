from __future__ import annotations

import json
import sqlite3
import sys
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from .config import get_sqlite_path
from .ml_training import predict_from_features


CURRENT_SEASON = "2025-26"
STATUS_WEIGHT = {
    "Out": 1.0,
    "Doubtful": 0.75,
    "Questionable": 0.45,
    "Probable": 0.15,
}


@dataclass
class TeamContext:
    code: str
    name: str
    offense: float
    defense: float
    pace: float
    efg: float
    rebound_rate: float
    turnover_rate: float
    free_throw_rate: float
    assists: float
    rebounds: float
    steals: float
    blocks: float
    turnovers: float
    home_win_pct: float
    away_win_pct: float
    home_record: str
    away_record: str
    recent_points_for: float
    recent_points_against: float
    recent_games: list[dict]
    star_players: list[dict]


def connect() -> sqlite3.Connection:
    connection = sqlite3.connect(get_sqlite_path())
    connection.row_factory = sqlite3.Row
    return connection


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
    )


def load_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    with connect() as connection:
        team_games = pd.read_sql_query(
            """
            select
              g.id as game_id,
              g.season,
              g.game_date,
              g.home_team_id,
              g.away_team_id,
              g.home_score,
              g.away_score,
              tgs.team_id,
              tm.name as team_name,
              tgs.is_home,
              tgs.offensive_rating,
              tgs.defensive_rating,
              tgs.pace,
              tgs.effective_fg_pct,
              tgs.rebound_rate,
              tgs.turnover_rate,
              tgs.free_throw_rate,
              tgs.assists,
              tgs.rebounds,
              tgs.steals,
              tgs.blocks,
              tgs.turnovers,
              tgs.points,
              case
                when tgs.team_id = g.home_team_id then g.home_score - g.away_score
                else g.away_score - g.home_score
              end as margin,
              case
                when tgs.team_id = g.home_team_id and g.home_score > g.away_score then 1
                when tgs.team_id = g.away_team_id and g.away_score > g.home_score then 1
                else 0
              end as win
            from games g
            join team_game_stats tgs on tgs.game_id = g.id
            join teams tm on tm.id = tgs.team_id
            where g.home_score is not null
              and g.away_score is not null
              and g.season = ?
            order by g.game_date asc, g.id asc
            """,
            connection,
            params=(CURRENT_SEASON,),
        )
        players = pd.read_sql_query(
            """
            select
              pgs.game_id,
              g.game_date,
              g.season,
              pgs.team_id,
              p.full_name,
              pgs.points,
              pgs.rebounds,
              pgs.assists,
              pgs.minutes
            from player_game_stats pgs
            join players p on p.id = pgs.player_id
            join games g on g.id = pgs.game_id
            where g.season = ?
            order by g.game_date asc, pgs.game_id asc
            """,
            connection,
            params=(CURRENT_SEASON,),
        )
        teams = pd.read_sql_query(
            """
            select id, code, name
            from teams
            order by code asc
            """,
            connection,
        )
    return team_games, players, teams


def format_record(wins: int, losses: int) -> str:
    return f"{wins}-{losses}"


def team_games_before(team_games: pd.DataFrame, team_code: str, before_date: str) -> pd.DataFrame:
    return team_games[(team_games["team_id"] == team_code) & (team_games["game_date"] < before_date)].copy()


def recent_star_players(players: pd.DataFrame, team_code: str, before_date: str, limit_games: int = 10) -> list[dict]:
    team_players = players[(players["team_id"] == team_code) & (players["game_date"] < before_date)].copy()
    if team_players.empty:
      return []

    recent_game_ids = team_players["game_id"].drop_duplicates().tail(limit_games).tolist()
    recent_players = team_players[team_players["game_id"].isin(recent_game_ids)].copy()
    grouped = (
        recent_players.groupby("full_name", as_index=False)[["points", "rebounds", "assists"]]
        .mean()
        .sort_values(["points", "rebounds", "assists"], ascending=False)
    )
    top = grouped.head(2)
    return [
        {
            "name": row["full_name"],
            "points": round(float(row["points"]), 1),
            "rebounds": round(float(row["rebounds"]), 1),
            "assists": round(float(row["assists"]), 1),
        }
        for _, row in top.iterrows()
    ]


def build_team_context(team_games: pd.DataFrame, players: pd.DataFrame, teams: pd.DataFrame, team_code: str, before_date: str) -> TeamContext:
    df = team_games_before(team_games, team_code, before_date)
    name = teams.loc[teams["code"] == team_code, "name"].iloc[0]
    recent10 = df.tail(10)
    recent5 = df.tail(5)
    home_games = df[df["is_home"] == 1]
    away_games = df[df["is_home"] == 0]

    home_wins = int(home_games["win"].sum()) if not home_games.empty else 0
    away_wins = int(away_games["win"].sum()) if not away_games.empty else 0
    home_losses = int(len(home_games) - home_wins)
    away_losses = int(len(away_games) - away_wins)

    recent_games = []
    for _, row in recent5.iterrows():
        opponent = row["away_team_id"] if row["team_id"] == row["home_team_id"] else row["home_team_id"]
        recent_games.append(
            {
                "opponent": opponent,
                "result": "W" if int(row["win"]) == 1 else "L",
                "margin": round(float(row["margin"]), 1),
            }
        )

    return TeamContext(
        code=team_code,
        name=name,
        offense=round(float(recent10["offensive_rating"].mean()), 1) if not recent10.empty else 113.0,
        defense=round(float(recent10["defensive_rating"].mean()), 1) if not recent10.empty else 113.0,
        pace=round(float(recent10["pace"].mean()), 1) if not recent10.empty else 98.0,
        efg=round(float(recent10["effective_fg_pct"].mean() * 100), 1) if not recent10.empty else 55.0,
        rebound_rate=round(float(recent10["rebound_rate"].mean()), 1) if not recent10.empty else 50.0,
        turnover_rate=round(float(recent10["turnover_rate"].mean() * 100), 1) if not recent10.empty else 13.0,
        free_throw_rate=round(float(recent10["free_throw_rate"].mean()), 4) if not recent10.empty else 0.25,
        assists=round(float(recent10["assists"].mean()), 1) if not recent10.empty else 25.0,
        rebounds=round(float(recent10["rebounds"].mean()), 1) if not recent10.empty else 43.0,
        steals=round(float(recent10["steals"].mean()), 1) if not recent10.empty else 7.5,
        blocks=round(float(recent10["blocks"].mean()), 1) if not recent10.empty else 5.0,
        turnovers=round(float(recent10["turnovers"].mean()), 1) if not recent10.empty else 13.0,
        home_win_pct=round(float(home_games["win"].mean()), 3) if not home_games.empty else 0.5,
        away_win_pct=round(float(away_games["win"].mean()), 3) if not away_games.empty else 0.5,
        home_record=format_record(home_wins, home_losses),
        away_record=format_record(away_wins, away_losses),
        recent_points_for=round(float(recent10["points"].mean()), 1) if not recent10.empty else 112.0,
        recent_points_against=round(float(recent10["points"].mean() - recent10["margin"].mean()), 1) if not recent10.empty else 112.0,
        recent_games=recent_games,
        star_players=recent_star_players(players, team_code, before_date),
    )


def average_margin(recent_games: list[dict]) -> float:
    return float(np.mean([game["margin"] for game in recent_games])) if recent_games else 0.0


def recent_wins(recent_games: list[dict]) -> int:
    return int(sum(1 for game in recent_games if game["result"] == "W"))


def head_to_head(team_games: pd.DataFrame, away_code: str, home_code: str, before_date: str) -> dict:
    df = team_games[
        (team_games["game_date"] < before_date)
        & (
            ((team_games["team_id"] == away_code) & (team_games["home_team_id"] == home_code))
            | ((team_games["team_id"] == away_code) & (team_games["away_team_id"] == home_code))
            | ((team_games["team_id"] == home_code) & (team_games["home_team_id"] == away_code))
            | ((team_games["team_id"] == home_code) & (team_games["away_team_id"] == away_code))
        )
    ][["game_id", "team_id", "win"]].drop_duplicates()
    if df.empty:
        return {"awayWins": 0, "homeWins": 0, "edgeForAway": 0}

    wins = df.groupby("team_id")["win"].sum().to_dict()
    away_wins = int(wins.get(away_code, 0))
    home_wins = int(wins.get(home_code, 0))
    return {"awayWins": away_wins, "homeWins": home_wins, "edgeForAway": away_wins - home_wins}


def rest_days(team_games: pd.DataFrame, team_code: str, before_date: str) -> int:
    df = team_games_before(team_games, team_code, before_date)
    if df.empty:
        return 3
    last_date = date.fromisoformat(df.iloc[-1]["game_date"])
    current = date.fromisoformat(before_date)
    return max(0, (current - last_date).days - 1)


def days_since_last_game(team_games: pd.DataFrame, team_code: str, before_date: str) -> int | None:
    df = team_games_before(team_games, team_code, before_date)
    if df.empty:
        return None
    last_date = date.fromisoformat(df.iloc[-1]["game_date"])
    current = date.fromisoformat(before_date)
    return max(0, (current - last_date).days)


def is_back_to_back(team_games: pd.DataFrame, team_code: str, before_date: str) -> int:
    return 1 if days_since_last_game(team_games, team_code, before_date) == 1 else 0


def count_games_in_days(team_games: pd.DataFrame, team_code: str, before_date: str, days: int) -> int:
    df = team_games_before(team_games, team_code, before_date)
    if df.empty:
        return 0
    current = date.fromisoformat(before_date)
    ages = df["game_date"].apply(lambda value: (current - date.fromisoformat(value)).days)
    return int(((ages > 0) & (ages <= days)).sum())


def top_rotation_minutes_load(players: pd.DataFrame, team_code: str, before_date: str, limit_games: int = 3) -> float:
    team_players = players[(players["team_id"] == team_code) & (players["game_date"] < before_date)].copy()
    if team_players.empty or "minutes" not in team_players:
        return 0.0
    recent_game_ids = team_players["game_id"].drop_duplicates().tail(limit_games).tolist()
    recent = team_players[team_players["game_id"].isin(recent_game_ids)].copy()
    if recent.empty:
        return 0.0
    game_loads = []
    for _, group in recent.groupby("game_id"):
        minutes = sorted([float(value) for value in group["minutes"].dropna().tolist()], reverse=True)
        if minutes:
            game_loads.append(sum(minutes[:7]))
    return float(np.mean(game_loads)) if game_loads else 0.0


def build_player_impact_map(players: pd.DataFrame, team_code: str, before_date: str) -> dict[str, float]:
    team_players = players[(players["team_id"] == team_code) & (players["game_date"] < before_date)].copy()
    if team_players.empty:
        return {}
    recent_game_ids = team_players["game_id"].drop_duplicates().tail(10).tolist()
    recent = team_players[team_players["game_id"].isin(recent_game_ids)].copy()
    grouped = recent.groupby("full_name", as_index=False)[["points", "rebounds", "assists"]].mean()
    grouped["impact"] = grouped["points"] * 0.34 + grouped["rebounds"] * 0.12 + grouped["assists"] * 0.18
    return {
        canonicalize_name(row["full_name"]): float(row["impact"])
        for _, row in grouped.iterrows()
    }


def lookup_player_impact(canonical_name: str, player_impacts: dict[str, float]) -> float:
    if canonical_name in player_impacts:
        return player_impacts[canonical_name]

    name_tokens = set(canonical_name.split())
    best_score = 0
    best_impact = None
    for known_name, impact in player_impacts.items():
        known_tokens = set(known_name.split())
        if not known_tokens:
            continue
        overlap = len(name_tokens & known_tokens)
        if overlap > best_score and (canonical_name in known_name or known_name in canonical_name or overlap >= 2):
            best_score = overlap
            best_impact = impact

    return float(best_impact) if best_impact is not None else 1.8


def compute_injury_penalty(team_context: TeamContext, injury_entries: dict, player_impacts: dict[str, float]) -> float:
    players = injury_entries.get("players", []) if injury_entries else []
    if not players:
        return 0.0

    star_names = {canonicalize_name(player["name"]) for player in team_context.star_players}
    penalty = 0.0
    for player in players:
        canonical = canonicalize_name(player["name"])
        impact = lookup_player_impact(canonical, player_impacts)
        if canonical in star_names:
            impact = max(impact, 8.5)
        penalty += impact * STATUS_WEIGHT.get(player["status"], 0.0)
    return float(penalty)


def adjusted_star_score(team_context: TeamContext, injury_entries: dict) -> float:
    players = injury_entries.get("players", []) if injury_entries else []
    unavailable = {
        canonicalize_name(player["name"])
        for player in players
        if player["status"] in {"Out", "Doubtful", "Questionable"}
    }
    if not team_context.star_players:
        return 0.0
    adjusted = []
    for player in team_context.star_players:
        baseline = player["points"] * 0.58 + player["rebounds"] * 0.17 + player["assists"] * 0.25
        if canonicalize_name(player["name"]) in unavailable:
            baseline *= 0.35
        adjusted.append(baseline)
    return float(np.mean(adjusted))


def factor_reasons() -> list[dict]:
    return [
        {"label": "Offensive rating", "key": "offenseDiff"},
        {"label": "Defensive rating", "key": "defenseDiff"},
        {"label": "Last 5 games", "key": "lastFiveMarginDiff"},
        {"label": "Home/away record", "key": "venueDiff"},
        {"label": "Injuries", "key": "injuryDiff"},
        {"label": "Head-to-head", "key": "headToHeadDiff"},
        {"label": "Star player stats", "key": "starDiff"},
        {"label": "Rest days", "key": "restDiff"},
        {"label": "Back-to-back fatigue", "key": "backToBackDiff"},
        {"label": "Schedule density", "key": "threeInFourDiff"},
        {"label": "Rotation minutes load", "key": "minutesLoadDiff"},
    ]


def build_reason(winner_name: str, label: str) -> str:
    mapping = {
        "Offensive rating": f"{winner_name} has the stronger offensive engine",
        "Defensive rating": f"{winner_name} has the more reliable defense",
        "Last 5 games": f"{winner_name} enters in stronger recent form over the last five games",
        "Home/away record": f"{winner_name} brings the more favorable venue split into this matchup",
        "Injuries": f"{winner_name} benefits from the softer injury outlook",
        "Head-to-head": f"{winner_name} has handled this matchup better head-to-head",
        "Star player stats": f"{winner_name} gets higher-end production from its lead stars",
        "Rest days": f"{winner_name} comes in with the better rest profile",
        "Back-to-back fatigue": f"{winner_name} has the cleaner back-to-back fatigue spot",
        "Schedule density": f"{winner_name} has the lighter recent schedule load",
        "Rotation minutes load": f"{winner_name} has the fresher high-minute rotation",
    }
    return mapping[label]


def project_top_scorer_points(player: dict, team_projected_score: int, team_offense: float) -> int:
    baseline_share = np.clip(player["points"] / max(team_offense, 1), 0.16, 0.34)
    return int(round(np.clip(team_projected_score * baseline_share, 14, 45)))


def build_prediction_bundle(payload: dict) -> dict:
    away_code = payload["awayCode"]
    home_code = payload["homeCode"]
    game_date = payload["gameDate"]
    injury_report = payload.get("injuryReport") or {"teams": {}, "submitted": False}

    team_games, players, teams = load_frames()
    away_context = build_team_context(team_games, players, teams, away_code, game_date)
    home_context = build_team_context(team_games, players, teams, home_code, game_date)

    away_injuries = injury_report.get("teams", {}).get(away_context.name, {"players": [], "submitted": injury_report.get("submitted", False)})
    home_injuries = injury_report.get("teams", {}).get(home_context.name, {"players": [], "submitted": injury_report.get("submitted", False)})
    away_impacts = build_player_impact_map(players, away_code, game_date)
    home_impacts = build_player_impact_map(players, home_code, game_date)
    away_penalty = compute_injury_penalty(away_context, away_injuries, away_impacts)
    home_penalty = compute_injury_penalty(home_context, home_injuries, home_impacts)

    head = head_to_head(team_games, away_code, home_code, game_date)
    away_rest = rest_days(team_games, away_code, game_date)
    home_rest = rest_days(team_games, home_code, game_date)
    away_back_to_back = is_back_to_back(team_games, away_code, game_date)
    home_back_to_back = is_back_to_back(team_games, home_code, game_date)
    away_three_in_four = count_games_in_days(team_games, away_code, game_date, 3)
    home_three_in_four = count_games_in_days(team_games, home_code, game_date, 3)
    away_games_last_seven = count_games_in_days(team_games, away_code, game_date, 7)
    home_games_last_seven = count_games_in_days(team_games, home_code, game_date, 7)
    away_minutes_load = top_rotation_minutes_load(players, away_code, game_date)
    home_minutes_load = top_rotation_minutes_load(players, home_code, game_date)
    away_star_score = adjusted_star_score(away_context, away_injuries)
    home_star_score = adjusted_star_score(home_context, home_injuries)

    features = {
        "offenseDiff": round(home_context.offense - away_context.offense, 4),
        "defenseDiff": round(away_context.defense - home_context.defense, 4),
        "paceDiff": round(home_context.pace - away_context.pace, 4),
        "effectiveFgDiff": round(home_context.efg - away_context.efg, 4),
        "reboundRateDiff": round(home_context.rebound_rate - away_context.rebound_rate, 4),
        "turnoverRateDiff": round(away_context.turnover_rate - home_context.turnover_rate, 4),
        "freeThrowRateDiff": round(home_context.free_throw_rate - away_context.free_throw_rate, 4),
        "assistDiff": round(home_context.assists - away_context.assists, 4),
        "reboundDiff": round(home_context.rebounds - away_context.rebounds, 4),
        "defensiveActivityDiff": round((home_context.steals + home_context.blocks) - (away_context.steals + away_context.blocks), 4),
        "turnoverCountDiff": round(away_context.turnovers - home_context.turnovers, 4),
        "lastFiveMarginDiff": round(average_margin(home_context.recent_games) - average_margin(away_context.recent_games), 4),
        "lastFiveWinsDiff": recent_wins(home_context.recent_games) - recent_wins(away_context.recent_games),
        "venueDiff": round(home_context.home_win_pct - away_context.away_win_pct, 4),
        "injuryDiff": round(away_penalty - home_penalty, 4),
        "headToHeadDiff": int(head["homeWins"] - head["awayWins"]),
        "starDiff": round(home_star_score - away_star_score, 4),
        "restDiff": int(home_rest - away_rest),
        "backToBackDiff": away_back_to_back - home_back_to_back,
        "threeInFourDiff": away_three_in_four - home_three_in_four,
        "gamesLastSevenDiff": away_games_last_seven - home_games_last_seven,
        "minutesLoadDiff": round(away_minutes_load - home_minutes_load, 4),
        "recentPointsForDiff": round(home_context.recent_points_for - away_context.recent_points_for, 4),
        "recentPointsAgainstDiff": round(away_context.recent_points_against - home_context.recent_points_against, 4),
        "recentTotalDiff": round(
            (home_context.recent_points_for + home_context.recent_points_against)
            - (away_context.recent_points_for + away_context.recent_points_against),
            4,
        ),
        "scoringVolatilityDiff": round(
            float(np.std([game["margin"] for game in home_context.recent_games])) - float(np.std([game["margin"] for game in away_context.recent_games])),
            4,
        ) if home_context.recent_games and away_context.recent_games else 0.0,
    }

    prediction = predict_from_features(features)
    home_win_probability = float(np.clip(prediction["homeWinProbability"], 0.18, 0.82))
    model_projected_total = float(prediction["projectedTotalScore"])
    model_projected_margin = float(prediction["projectedMargin"])
    expected_pace_factor = np.clip((home_context.pace + away_context.pace) / (2 * 99.0), 0.94, 1.06)
    home_schedule_penalty = (
        home_back_to_back * 1.6
        + max(0, home_three_in_four - 1) * 0.8
        + max(0, home_games_last_seven - 3) * 0.35
        + max(0, home_minutes_load - 205) * 0.04
    )
    away_schedule_penalty = (
        away_back_to_back * 1.6
        + max(0, away_three_in_four - 1) * 0.8
        + max(0, away_games_last_seven - 3) * 0.35
        + max(0, away_minutes_load - 205) * 0.04
    )
    empirical_home_score = (
        home_context.recent_points_for * 0.56
        + away_context.recent_points_against * 0.44
        + 1.4
        + home_rest * 0.25
        - home_penalty * 0.18
        - home_schedule_penalty
    ) * expected_pace_factor
    empirical_away_score = (
        away_context.recent_points_for * 0.56
        + home_context.recent_points_against * 0.44
        - 1.1
        + away_rest * 0.2
        - away_penalty * 0.18
        - away_schedule_penalty
    ) * expected_pace_factor
    empirical_total = empirical_home_score + empirical_away_score
    empirical_margin = (
        empirical_home_score
        - empirical_away_score
        + features["lastFiveMarginDiff"] * 0.18
        + features["starDiff"] * 0.12
        + features["injuryDiff"] * 0.28
        + features["restDiff"] * 0.35
        + features["backToBackDiff"] * 1.4
        + features["threeInFourDiff"] * 0.8
        + features["gamesLastSevenDiff"] * 0.35
        + features["minutesLoadDiff"] * 0.03
        + features["venueDiff"] * 10
    )
    projected_total = float(np.clip(model_projected_total * 0.45 + empirical_total * 0.55, 202, 246))
    projected_margin = float(
        np.clip(abs(model_projected_margin * 0.4 + empirical_margin * 0.6), 1, 20)
    )
    winner_is_home = home_win_probability >= 0.5
    signed_margin = projected_margin if winner_is_home else -projected_margin
    projected_home_score = int(round(np.clip((projected_total + signed_margin) / 2, 92, 134)))
    projected_away_score = int(round(np.clip((projected_total - signed_margin) / 2, 92, 134)))
    if projected_home_score == projected_away_score:
        if winner_is_home:
            projected_home_score += 1
        else:
            projected_away_score += 1

    factor_edges = {
        "offenseDiff": features["offenseDiff"],
        "defenseDiff": features["defenseDiff"],
        "lastFiveMarginDiff": features["lastFiveMarginDiff"] + features["lastFiveWinsDiff"],
        "venueDiff": features["venueDiff"],
        "injuryDiff": features["injuryDiff"],
        "headToHeadDiff": features["headToHeadDiff"],
        "starDiff": features["starDiff"],
        "restDiff": features["restDiff"],
        "backToBackDiff": features["backToBackDiff"],
        "threeInFourDiff": features["threeInFourDiff"],
        "minutesLoadDiff": features["minutesLoadDiff"],
    }
    winner_code = home_code if winner_is_home else away_code
    winner_name = home_context.name if winner_is_home else away_context.name
    sorted_factors = sorted(
        [
            factor
            for factor in factor_reasons()
            if abs(factor_edges[factor["key"]]) > 0.01
            and ((winner_is_home and factor_edges[factor["key"]] > 0) or ((not winner_is_home) and factor_edges[factor["key"]] < 0))
        ],
        key=lambda factor: abs(factor_edges[factor["key"]]),
        reverse=True,
    )[:3]
    reasons = [build_reason(winner_name, factor["label"]) for factor in sorted_factors]

    away_top = away_context.star_players[0] if away_context.star_players else {"name": "Top scorer", "points": 22, "rebounds": 5, "assists": 4}
    home_top = home_context.star_players[0] if home_context.star_players else {"name": "Top scorer", "points": 22, "rebounds": 5, "assists": 4}

    return {
        "awayTeam": {
            "code": away_context.code,
            "name": away_context.name,
            "offense": away_context.offense,
            "defense": away_context.defense,
            "pace": away_context.pace,
            "recentPointsFor": away_context.recent_points_for,
            "recentPointsAgainst": away_context.recent_points_against,
            "homeWinPct": away_context.home_win_pct,
            "awayWinPct": away_context.away_win_pct,
            "homeRecord": away_context.home_record,
            "awayRecord": away_context.away_record,
            "recentGames": away_context.recent_games,
            "starPlayers": away_context.star_players,
        },
        "homeTeam": {
            "code": home_context.code,
            "name": home_context.name,
            "offense": home_context.offense,
            "defense": home_context.defense,
            "pace": home_context.pace,
            "recentPointsFor": home_context.recent_points_for,
            "recentPointsAgainst": home_context.recent_points_against,
            "homeWinPct": home_context.home_win_pct,
            "awayWinPct": home_context.away_win_pct,
            "homeRecord": home_context.home_record,
            "awayRecord": home_context.away_record,
            "recentGames": home_context.recent_games,
            "starPlayers": home_context.star_players,
        },
        "winner": {"code": winner_code, "name": winner_name},
        "loser": {"code": away_code if winner_is_home else home_code, "name": away_context.name if winner_is_home else home_context.name},
        "homeWinProbability": round(home_win_probability * 100, 1),
        "winnerProbability": round((home_win_probability if winner_is_home else 1 - home_win_probability) * 100, 1),
        "score": {"away": projected_away_score, "home": projected_home_score},
        "features": features,
        "headToHead": {"teamAWins": head["awayWins"], "teamBWins": head["homeWins"], "edgeForTeamA": head["edgeForAway"]},
        "reasons": reasons,
        "awayRestDays": away_rest,
        "homeRestDays": home_rest,
        "awayInjuries": away_injuries,
        "homeInjuries": home_injuries,
        "topScorers": {
            "away": {"name": away_top["name"], "projectedPoints": project_top_scorer_points(away_top, projected_away_score, away_context.offense)},
            "home": {"name": home_top["name"], "projectedPoints": project_top_scorer_points(home_top, projected_home_score, home_context.offense)},
        },
    }


def main() -> None:
    payload = json.loads(sys.stdin.read())
    bundle = build_prediction_bundle(payload)
    sys.stdout.write(json.dumps(bundle))


if __name__ == "__main__":
    main()
