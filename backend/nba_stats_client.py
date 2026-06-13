from __future__ import annotations

import json
import ssl
import time
import urllib.parse
import urllib.request
from urllib.error import URLError

from nba_api.stats.endpoints import BoxScoreAdvancedV3, BoxScoreTraditionalV3, LeagueGameFinder


NBA_STATS_BASE = "https://stats.nba.com/stats"

DEFAULT_HEADERS = {
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Connection": "keep-alive",
    "Host": "stats.nba.com",
    "Origin": "https://www.nba.com",
    "Referer": "https://www.nba.com/",
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/136.0.0.0 Safari/537.36"
    ),
    "x-nba-stats-origin": "stats",
    "x-nba-stats-token": "true",
}


class NbaStatsClient:
    def __init__(self, retries: int = 3, retry_delay_seconds: float = 1.5) -> None:
        self.retries = retries
        self.retry_delay_seconds = retry_delay_seconds
        self._ssl_context = ssl.create_default_context()
        self._fallback_ssl_context = ssl._create_unverified_context()

    def _call_with_retries(self, factory):
        last_error: Exception | None = None
        for attempt in range(self.retries):
            try:
                return factory()
            except Exception as error:
                last_error = error
                if attempt < self.retries - 1:
                    time.sleep(self.retry_delay_seconds * (attempt + 1))
        raise last_error

    @staticmethod
    def _dataset_rows(dataset) -> list[dict]:
        dataframe = dataset.get_data_frame()
        if dataframe.empty:
            return []
        return dataframe.to_dict(orient="records")

    def _get_json(self, endpoint: str, params: dict[str, str]) -> dict:
        query = urllib.parse.urlencode(params)
        url = f"{NBA_STATS_BASE}/{endpoint}?{query}"
        request = urllib.request.Request(url, headers=DEFAULT_HEADERS)
        try:
            with urllib.request.urlopen(request, context=self._ssl_context, timeout=30) as response:
                return json.loads(response.read().decode("utf-8"))
        except URLError as error:
            if "CERTIFICATE_VERIFY_FAILED" not in str(error):
                raise

        with urllib.request.urlopen(request, context=self._fallback_ssl_context, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))

    @staticmethod
    def _result_set_to_rows(result_set: dict) -> list[dict]:
        headers = result_set["headers"]
        return [dict(zip(headers, row)) for row in result_set["rowSet"]]

    def fetch_team_games(self, season: str, season_type: str = "Regular Season") -> list[dict]:
        try:
            endpoint = self._call_with_retries(
                lambda: LeagueGameFinder(
                    league_id_nullable="00",
                    player_or_team_abbreviation="T",
                    season_nullable=season,
                    season_type_nullable=season_type,
                )
            )
            return self._dataset_rows(endpoint.league_game_finder_results)
        except Exception:
            payload = self._get_json(
                "leaguegamefinder",
                {
                    "LeagueID": "00",
                    "PlayerOrTeam": "T",
                    "Season": season,
                    "SeasonType": season_type,
                },
            )
            return self._result_set_to_rows(payload["resultSets"][0])

    def fetch_boxscore_traditional(self, game_id: str) -> list[dict]:
        try:
            endpoint = self._call_with_retries(lambda: BoxScoreTraditionalV3(game_id=game_id))
            rows = self._dataset_rows(endpoint.team_stats)
        except Exception:
            return self._fetch_boxscore_traditional_direct(game_id)
        mapped_rows: list[dict] = []
        for row in rows:
            mapped_rows.append(
                {
                    "TEAM_ABBREVIATION": row.get("teamTricode"),
                    "AST": row.get("assists"),
                    "REB": row.get("reboundsTotal"),
                    "STL": row.get("steals"),
                    "BLK": row.get("blocks"),
                    "TO": row.get("turnovers"),
                    "PTS": row.get("points"),
                }
            )
        return mapped_rows

    def fetch_boxscore_player_stats(self, game_id: str) -> list[dict]:
        try:
            endpoint = self._call_with_retries(lambda: BoxScoreTraditionalV3(game_id=game_id))
            rows = self._dataset_rows(endpoint.player_stats)
        except Exception:
            return self._fetch_boxscore_player_stats_direct(game_id)
        mapped_rows: list[dict] = []
        for row in rows:
            mapped_rows.append(
                {
                    "GAME_ID": game_id,
                    "TEAM_ABBREVIATION": row.get("teamTricode"),
                    "PLAYER_ID": str(row.get("personId")),
                    "PLAYER_NAME": f"{row.get('firstName', '')} {row.get('familyName', '')}".strip(),
                    "START_POSITION": row.get("position") or "",
                    "MIN": row.get("minutes"),
                    "PTS": row.get("points"),
                    "REB": row.get("reboundsTotal"),
                    "AST": row.get("assists"),
                    "STL": row.get("steals"),
                    "BLK": row.get("blocks"),
                    "TO": row.get("turnovers"),
                    "FGA": row.get("fieldGoalsAttempted"),
                    "FGM": row.get("fieldGoalsMade"),
                    "FG3A": row.get("threePointersAttempted"),
                    "FG3M": row.get("threePointersMade"),
                    "FTA": row.get("freeThrowsAttempted"),
                    "FTM": row.get("freeThrowsMade"),
                    "PLUS_MINUS": row.get("plusMinusPoints"),
                    "IS_HOME": row.get("teamId") == rows[-1].get("teamId") if rows else False,
                }
            )
        return mapped_rows

    def fetch_boxscore_advanced(self, game_id: str) -> list[dict]:
        try:
            endpoint = self._call_with_retries(lambda: BoxScoreAdvancedV3(game_id=game_id))
            rows = self._dataset_rows(endpoint.team_stats)
        except Exception:
            return self._fetch_boxscore_advanced_direct(game_id)
        mapped_rows: list[dict] = []
        for row in rows:
            mapped_rows.append(
                {
                    "TEAM_ABBREVIATION": row.get("teamTricode"),
                    "OFF_RATING": row.get("offensiveRating"),
                    "DEF_RATING": row.get("defensiveRating"),
                    "PACE": row.get("pace"),
                    "EFG_PCT": row.get("effectiveFieldGoalPercentage"),
                    "REB_PCT": row.get("reboundPercentage"),
                    "TOV_PCT": row.get("turnoverPercentage"),
                    "FT_RATE": row.get("freeThrowAttemptRate"),
                }
            )
        return mapped_rows

    def _fetch_boxscore_traditional_direct(self, game_id: str) -> list[dict]:
        payload = self._get_json("boxscoretraditionalv3", {"GameID": game_id})
        data = payload["boxScoreTraditional"]
        home_team = data["homeTeam"]
        away_team = data["awayTeam"]
        return [
            {
                "TEAM_ABBREVIATION": away_team["teamTricode"],
                "AST": away_team["statistics"].get("assists"),
                "REB": away_team["statistics"].get("reboundsTotal"),
                "STL": away_team["statistics"].get("steals"),
                "BLK": away_team["statistics"].get("blocks"),
                "TO": away_team["statistics"].get("turnovers"),
                "PTS": away_team["statistics"].get("points"),
            },
            {
                "TEAM_ABBREVIATION": home_team["teamTricode"],
                "AST": home_team["statistics"].get("assists"),
                "REB": home_team["statistics"].get("reboundsTotal"),
                "STL": home_team["statistics"].get("steals"),
                "BLK": home_team["statistics"].get("blocks"),
                "TO": home_team["statistics"].get("turnovers"),
                "PTS": home_team["statistics"].get("points"),
            },
        ]

    def _fetch_boxscore_player_stats_direct(self, game_id: str) -> list[dict]:
        payload = self._get_json("boxscoretraditionalv3", {"GameID": game_id})
        data = payload["boxScoreTraditional"]
        home_team = data["homeTeam"]
        away_team = data["awayTeam"]

        def flatten(team: dict, is_home: bool) -> list[dict]:
            rows: list[dict] = []
            for player in team["players"]:
                rows.append(
                    {
                        "GAME_ID": game_id,
                        "TEAM_ABBREVIATION": team["teamTricode"],
                        "PLAYER_ID": str(player["personId"]),
                        "PLAYER_NAME": f"{player['firstName']} {player['familyName']}".strip(),
                        "START_POSITION": player.get("position") or "",
                        "MIN": player["statistics"].get("minutes"),
                        "PTS": player["statistics"].get("points"),
                        "REB": player["statistics"].get("reboundsTotal"),
                        "AST": player["statistics"].get("assists"),
                        "STL": player["statistics"].get("steals"),
                        "BLK": player["statistics"].get("blocks"),
                        "TO": player["statistics"].get("turnovers"),
                        "FGA": player["statistics"].get("fieldGoalsAttempted"),
                        "FGM": player["statistics"].get("fieldGoalsMade"),
                        "FG3A": player["statistics"].get("threePointersAttempted"),
                        "FG3M": player["statistics"].get("threePointersMade"),
                        "FTA": player["statistics"].get("freeThrowsAttempted"),
                        "FTM": player["statistics"].get("freeThrowsMade"),
                        "PLUS_MINUS": player["statistics"].get("plusMinusPoints"),
                        "IS_HOME": is_home,
                    }
                )
            return rows

        return flatten(away_team, False) + flatten(home_team, True)

    def _fetch_boxscore_advanced_direct(self, game_id: str) -> list[dict]:
        payload = self._get_json("boxscoreadvancedv3", {"GameID": game_id})
        data = payload["boxScoreAdvanced"]
        home_team = data["homeTeam"]
        away_team = data["awayTeam"]
        return [
            {
                "TEAM_ABBREVIATION": away_team["teamTricode"],
                "OFF_RATING": away_team["statistics"].get("offensiveRating"),
                "DEF_RATING": away_team["statistics"].get("defensiveRating"),
                "PACE": away_team["statistics"].get("pace"),
                "EFG_PCT": away_team["statistics"].get("effectiveFieldGoalPercentage"),
                "REB_PCT": away_team["statistics"].get("reboundPercentage"),
                "TOV_PCT": away_team["statistics"].get("turnoverPercentage"),
                "FT_RATE": away_team["statistics"].get("freeThrowAttemptRate"),
            },
            {
                "TEAM_ABBREVIATION": home_team["teamTricode"],
                "OFF_RATING": home_team["statistics"].get("offensiveRating"),
                "DEF_RATING": home_team["statistics"].get("defensiveRating"),
                "PACE": home_team["statistics"].get("pace"),
                "EFG_PCT": home_team["statistics"].get("effectiveFieldGoalPercentage"),
                "REB_PCT": home_team["statistics"].get("reboundPercentage"),
                "TOV_PCT": home_team["statistics"].get("turnoverPercentage"),
                "FT_RATE": home_team["statistics"].get("freeThrowAttemptRate"),
            },
        ]
