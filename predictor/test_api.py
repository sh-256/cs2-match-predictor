from unittest.mock import patch

from django.core.cache import cache
from django.test import override_settings
from rest_framework.test import APITestCase
from rest_framework.throttling import SimpleRateThrottle

from src.faceit_api import FaceitError, PlayerNotFound

from .models import PredictionLog
from .tests import FAKE_STATS, TEAM_A, TEAM_B

KEY = "test-key"
LINEUP = {"team_a": TEAM_A, "team_b": TEAM_B}
QUERY = {"team_a": ",".join(TEAM_A), "team_b": ",".join(TEAM_B)}


def fake_stats(name):
    return {**FAKE_STATS, "username": name}


@override_settings(API_KEYS=["other-key", KEY])
class ApiTestCase(APITestCase):
    def setUp(self):
        cache.clear()  # player stats and rate-limit counters
        patcher = patch("predictor.services.get_player_stats", side_effect=fake_stats)
        self.faceit = patcher.start()
        self.addCleanup(patcher.stop)

    def use_key(self, key=KEY):
        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {key}")


class PlayerTests(ApiTestCase):
    def test_returns_stats(self):
        response = self.client.get("/api/v1/players/someone")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["nickname"], "someone")
        self.assertEqual(response.json()["elo"], 1500)

    def test_unknown_player_is_404(self):
        self.faceit.side_effect = PlayerNotFound("nope")
        self.assertEqual(self.client.get("/api/v1/players/ghost").status_code, 404)

    def test_faceit_failure_is_502_without_internal_details(self):
        self.faceit.side_effect = FaceitError("check that FACEIT_API_KEY is valid")
        response = self.client.get("/api/v1/players/someone")
        self.assertEqual(response.status_code, 502)
        self.assertNotIn("FACEIT_API_KEY", response.content.decode())


class PredictTests(ApiTestCase):
    def test_predicts_without_saving(self):
        response = self.client.get("/api/v1/predict", QUERY)
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(0 <= body["prob_a"] <= 1)
        self.assertEqual(body["prob_a_elo"], 0.5)
        self.assertEqual([p["name"] for p in body["players_b"]], TEAM_B)
        self.assertEqual(PredictionLog.objects.count(), 0)

    def test_stronger_team_is_favored(self):
        self.faceit.side_effect = lambda name: {
            **fake_stats(name),
            "elo": 2500.0 if name in TEAM_B else 1000.0,
        }
        body = self.client.get("/api/v1/predict", QUERY).json()
        self.assertEqual(body["favored"], "team_b")
        self.assertLess(body["prob_a"], 0.5)

    def test_invalid_lineups_are_400_and_never_reach_faceit(self):
        for bad in (
            {},
            {**QUERY, "team_a": "a1,a2"},
            {**QUERY, "team_a": "a1,a2,a3,a4,a5,a6"},
            {**QUERY, "team_a": "a1,a2,a3,a4,B1"},  # also on team B
            {**QUERY, "team_a": "a1,a2,a3,a4," + "x" * 33},
        ):
            with self.subTest(bad):
                self.assertEqual(self.client.get("/api/v1/predict", bad).status_code, 400)
        self.faceit.assert_not_called()

    def test_unknown_players_are_422_and_named(self):
        def stats(name):
            if name in ("a2", "b4"):
                raise PlayerNotFound("nope")
            return fake_stats(name)

        self.faceit.side_effect = stats
        response = self.client.get("/api/v1/predict", QUERY)
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["players"], ["a2", "b4"])

    def test_faceit_failure_is_502(self):
        self.faceit.side_effect = FaceitError("down")
        self.assertEqual(self.client.get("/api/v1/predict", QUERY).status_code, 502)


class PredictionTests(ApiTestCase):
    def test_key_is_required(self):
        for key in (None, "wrong", "wrong extra", "clé"):
            with self.subTest(key):
                if key:
                    self.use_key(key)
                for response in (
                    self.client.get("/api/v1/predictions"),
                    self.client.get("/api/v1/predictions/1"),
                    self.client.post("/api/v1/predictions", LINEUP, format="json"),
                ):
                    self.assertEqual(response.status_code, 401)
                    self.assertEqual(response["WWW-Authenticate"], "Bearer")
        self.assertEqual(PredictionLog.objects.count(), 0)

    @override_settings(API_KEYS=[])
    def test_no_configured_keys_rejects_everyone(self):
        self.use_key()
        self.assertEqual(self.client.get("/api/v1/predictions").status_code, 401)

    def test_create_then_fetch(self):
        self.use_key()
        created = self.client.post("/api/v1/predictions", LINEUP, format="json")
        self.assertEqual(created.status_code, 201)
        self.assertEqual(created.json()["team_a"], TEAM_A)
        fetched = self.client.get(created["Location"])
        self.assertEqual(fetched.status_code, 200)
        self.assertEqual(fetched.json(), created.json())

    def test_bad_bodies_save_nothing(self):
        self.use_key()
        url = "/api/v1/predictions"
        comma = {**LINEUP, "team_a": ["a1", "a2", "a3", "a4", "a5,a6"]}
        self.assertEqual(self.client.post(url, comma, format="json").status_code, 400)
        self.assertEqual(self.client.post(url, [1], format="json").status_code, 400)
        malformed = self.client.post(url, "{", content_type="application/json")
        self.assertEqual(malformed.status_code, 400)
        form = self.client.post(url, "a=1", content_type="application/x-www-form-urlencoded")
        self.assertEqual(form.status_code, 415)
        self.assertEqual(PredictionLog.objects.count(), 0)

    def test_list_is_paginated_newest_first(self):
        for i in range(3):
            PredictionLog.objects.create(
                team_a=f"p{i}, q", team_b="r, s", prob_a=0.6, favored="Team A", confidence=0.6
            )
        self.use_key()
        page = self.client.get("/api/v1/predictions", {"page_size": 2}).json()
        self.assertEqual(page["count"], 3)
        self.assertEqual([r["team_a"][0] for r in page["results"]], ["p2", "p1"])
        last = self.client.get(page["next"]).json()
        self.assertEqual([r["team_a"][0] for r in last["results"]], ["p0"])
        self.assertIsNone(last["next"])

    def test_missing_prediction_is_404(self):
        self.use_key()
        self.assertEqual(self.client.get("/api/v1/predictions/999").status_code, 404)


class DatasetTests(ApiTestCase):
    def test_list_pages_through_the_whole_dataset(self):
        body = self.client.get("/api/v1/matches").json()
        self.assertEqual(body["count"], 5000)
        self.assertEqual(len(body["results"]), 20)
        dates = [m["finished_at"] for m in body["results"]]
        self.assertEqual(dates, sorted(dates, reverse=True))
        self.assertEqual(
            len(self.client.get("/api/v1/matches", {"page_size": 9999}).json()["results"]), 100
        )
        self.assertEqual(self.client.get("/api/v1/matches", {"page": 9999}).status_code, 404)

    def test_filters(self):
        both = {"date_from": "2026-06-05", "date_to": "2026-06-05"}
        counts = {}
        for winner in ("team_a", "team_b"):
            body = self.client.get("/api/v1/matches", {**both, "winner": winner}).json()
            counts[winner] = body["count"]
            for match in body["results"]:
                self.assertEqual(match["winner"], winner)
                self.assertTrue(match["finished_at"].startswith("2026-06-05"))
        self.assertGreater(min(counts.values()), 0)
        total = self.client.get("/api/v1/matches", both).json()["count"]
        self.assertEqual(sum(counts.values()), total)

    def test_bad_filters_are_400(self):
        for bad in (
            {"winner": "me"},
            {"date_from": "yesterday"},
            {"date_from": "2026-06-06", "date_to": "2026-06-05"},
        ):
            with self.subTest(bad):
                self.assertEqual(self.client.get("/api/v1/matches", bad).status_code, 400)

    def test_detail(self):
        match = self.client.get("/api/v1/matches").json()["results"][0]
        detail = self.client.get(f"/api/v1/matches/{match['match_id']}")
        self.assertEqual(detail.json(), match)
        missing = self.client.get("/api/v1/matches/nope")
        self.assertEqual(missing.status_code, 404)
        self.assertNotIn("Cache-Control", missing)

    def test_metrics_support_conditional_requests(self):
        first = self.client.get("/api/v1/model/metrics")
        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.json()["n_total"], 5000)
        self.assertIn("max-age=3600", first["Cache-Control"])
        again = self.client.get("/api/v1/model/metrics", HTTP_IF_NONE_MATCH=first["ETag"])
        self.assertEqual(again.status_code, 304)
        self.assertEqual(again.content, b"")


class PlatformTests(ApiTestCase):
    def test_rate_limit_is_429_with_retry_after(self):
        with patch.dict(SimpleRateThrottle.THROTTLE_RATES, {"faceit": "2/min"}):
            codes = [self.client.get("/api/v1/players/x").status_code for _ in range(2)]
            limited = self.client.get("/api/v1/predict", QUERY)  # shares the allowance
        self.assertEqual(codes, [200, 200])
        self.assertEqual(limited.status_code, 429)
        self.assertIn("Retry-After", limited)
        # Endpoints that don't touch FACEIT are unaffected.
        self.assertEqual(self.client.get("/api/v1/matches").status_code, 200)

    def test_unknown_endpoint_is_json_404(self):
        response = self.client.get("/api/v1/nope")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response["Content-Type"], "application/json")

    def test_wrong_method_is_405(self):
        self.assertEqual(self.client.post("/api/v1/matches").status_code, 405)

    def test_docs_and_schema_load(self):
        self.assertContains(self.client.get("/api/v1/docs"), "swagger-ui")
        self.assertContains(self.client.get("/api/v1/schema"), "/api/v1/predictions")
