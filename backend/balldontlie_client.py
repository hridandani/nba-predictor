from __future__ import annotations

import json
import urllib.parse
import urllib.request

from .config import get_balldontlie_api_key


API_ROOT = "https://api.balldontlie.io/v1"


class BalldontlieClient:
    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or get_balldontlie_api_key()
        if not self.api_key:
            raise ValueError("Missing BALLDONTLIE_API_KEY environment variable.")

    def _get_json(self, path: str, params: dict[str, object] | None = None) -> dict:
        query = urllib.parse.urlencode({k: v for k, v in (params or {}).items() if v is not None}, doseq=True)
        url = f"{API_ROOT}{path}"
        if query:
            url = f"{url}?{query}"

        request = urllib.request.Request(
            url,
            headers={
                "Authorization": self.api_key,
                "Accept": "application/json",
                "User-Agent": "nba-ml-bot/1.0",
            },
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))

    def list_games(self, *, dates: list[str] | None = None, seasons: list[int] | None = None, postseason: bool | None = None, per_page: int = 100, cursor: int | None = None) -> dict:
        return self._get_json(
            "/games",
            {
                "dates[]": dates,
                "seasons[]": seasons,
                "postseason": str(postseason).lower() if postseason is not None else None,
                "per_page": per_page,
                "cursor": cursor,
            },
        )

    def list_stats(self, *, game_ids: list[int] | None = None, player_ids: list[int] | None = None, per_page: int = 100, cursor: int | None = None) -> dict:
        return self._get_json(
            "/stats",
            {
                "game_ids[]": game_ids,
                "player_ids[]": player_ids,
                "per_page": per_page,
                "cursor": cursor,
            },
        )

    def list_player_injuries(self, *, dates: list[str] | None = None, player_ids: list[int] | None = None, team_ids: list[int] | None = None, per_page: int = 100, cursor: int | None = None) -> dict:
        return self._get_json(
            "/player_injuries",
            {
                "dates[]": dates,
                "player_ids[]": player_ids,
                "team_ids[]": team_ids,
                "per_page": per_page,
                "cursor": cursor,
            },
        )

    def list_team_season_averages(self, *, season: int, team_ids: list[int] | None = None) -> dict:
        return self._get_json(
            "/team_season_averages",
            {
                "season": season,
                "team_ids[]": team_ids,
            },
        )
