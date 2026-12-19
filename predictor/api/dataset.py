"""Read-only access to the committed match dataset.

The dataset is a static file of 5,000 rows that only changes on a redeploy, so
it is parsed once and kept in memory instead of being imported into the DB.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from functools import lru_cache

from django.conf import settings

DATA_DIR = settings.BASE_DIR / "data" / "processed"


def _rows(filename: str) -> list[dict[str, str]]:
    with open(DATA_DIR / filename, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@lru_cache(maxsize=1)
def matches_by_id() -> dict[str, dict]:
    """Every match keyed by id, newest first."""
    elo = {row["match_id"]: row for row in _rows("elo_features.csv")}
    matches = []
    for row in _rows("matches.csv"):
        ratings = elo.get(row["match_id"])
        matches.append(
            {
                "match_id": row["match_id"],
                "finished_at": datetime.fromisoformat(row["date"]).replace(tzinfo=timezone.utc),
                "winner": "team_a" if row["label"] == "1" else "team_b",
                "elo_a": float(ratings["faceit_elo_a"]) if ratings else None,
                "elo_b": float(ratings["faceit_elo_b"]) if ratings else None,
                "kd_diff": float(row["kd_diff"]),
                "adr_diff": float(row["adr_diff"]),
                "hs_percent_diff": float(row["hs_percent_diff"]),
                "win_rate_diff": float(row["win_rate_diff"]),
            }
        )
    matches.sort(key=lambda m: (m["finished_at"], m["match_id"]), reverse=True)
    return {m["match_id"]: m for m in matches}
