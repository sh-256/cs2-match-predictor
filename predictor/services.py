"""Service layer between the Django views and the ML package in ``src/``.

This is where the production-relevant engineering lives:

* The trained model is loaded **once** and reused (not re-read per request).
* Each player's FACEIT stats are **cached**, so repeat predictions don't
  re-hit the rate-limited FACEIT API. Caching the slow external call is the
  single most important scaling decision for this app.

The actual scoring is delegated to ``src.predict.predict_from_stats`` so the
web path and the CLI path compute predictions identically.
"""

from __future__ import annotations

import json

from django.conf import settings
from django.core.cache import cache

from src.faceit_api import FaceitError, get_player_stats
from src.predict import load_model, predict_from_stats

from .models import PredictionLog

MODEL_PATH = settings.BASE_DIR / "data" / "processed" / "best_model.joblib"
METRICS_PATH = settings.BASE_DIR / "data" / "processed" / "metrics.json"

_model = None  # module-level singleton, populated on first use
_metrics = None  # held-out model-vs-Elo accuracy, loaded once


class LineupError(FaceitError):
    """Some players in a line-up could not be fetched.

    ``failures`` maps each nickname to the FaceitError it raised, so callers can
    tell an unknown player from a FACEIT outage.
    """

    def __init__(self, failures: dict[str, FaceitError]):
        self.failures = failures
        reasons = "\n".join(f"{name}: {exc}" for name, exc in failures.items())
        super().__init__(f"Could not fetch these players:\n{reasons}")


def get_metrics() -> dict | None:
    """Out-of-time model-vs-FACEIT-Elo results for the site's 'track record'.

    Loaded once from metrics.json (written by `python -m src.evaluate --metrics`).
    Returns None if the file is missing, so the template can hide the section.
    """
    global _metrics
    if _metrics is None and METRICS_PATH.exists():
        _metrics = json.loads(METRICS_PATH.read_text())
    return _metrics


def get_model():
    """Return the trained model, loading it from disk only once."""
    global _model
    if _model is None:
        _model = load_model(MODEL_PATH)
    return _model


def _cache_key(name: str) -> str:
    return f"faceit:stats:{name.strip().lower()}"


def cached_player_stats(name: str) -> dict:
    """Return a player's recent stats, using the cache to avoid repeat API calls.

    Raises FaceitError (propagated from get_player_stats) on a cache miss when
    the player can't be fetched.
    """
    key = _cache_key(name)
    stats = cache.get(key)
    if stats is None:
        stats = get_player_stats(name)
        cache.set(key, stats, settings.PLAYER_STATS_TTL)
    return stats


def run_prediction(team_a: list[str], team_b: list[str]) -> dict:
    """Fetch (cached) stats for all 10 players and score the matchup.

    Returns the dict from ``predict_from_stats`` (prob_a, vector, avg_a, avg_b).
    Raises LineupError listing every nickname that could not be resolved.
    """
    a_stats: list[dict] = []
    b_stats: list[dict] = []
    failures: dict[str, FaceitError] = {}
    for names, bucket in ((team_a, a_stats), (team_b, b_stats)):
        for name in names:
            try:
                bucket.append(cached_player_stats(name))
            except FaceitError as exc:
                failures[name] = exc

    if failures:
        raise LineupError(failures)

    result = predict_from_stats(a_stats, b_stats, get_model())
    # Per-player nickname + Elo, so the page can show *why* a team is favored.
    result["players_a"] = _player_rows(a_stats)
    result["players_b"] = _player_rows(b_stats)
    return result


def save_prediction(team_a: list[str], team_b: list[str], prob_a: float) -> PredictionLog:
    """Store a prediction; shared by the website and the REST API."""
    return PredictionLog.objects.create(
        team_a=", ".join(team_a),
        team_b=", ".join(team_b),
        prob_a=prob_a,
        favored="Team A" if prob_a >= 0.5 else "Team B",
        confidence=max(prob_a, 1 - prob_a),
    )


def _player_rows(stats: list[dict]) -> list[dict]:
    """Nickname + rounded Elo per player (Elo None if FACEIT didn't expose it)."""
    return [
        {"name": s.get("username"), "elo": round(s["elo"]) if s.get("elo") else None}
        for s in stats
    ]
