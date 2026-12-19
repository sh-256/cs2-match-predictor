"""REST endpoints. Scoring, caching and persistence live in predictor.services."""

from __future__ import annotations

from django.shortcuts import get_object_or_404
from django.utils.cache import patch_cache_control
from django.utils.decorators import method_decorator
from django.views.decorators.http import conditional_page
from drf_spectacular.utils import OpenApiParameter, extend_schema
from rest_framework import status
from rest_framework.exceptions import APIException, NotFound
from rest_framework.generics import GenericAPIView
from rest_framework.pagination import PageNumberPagination
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.response import Response
from rest_framework.reverse import reverse
from rest_framework.views import APIView

from src.faceit_api import FaceitError, PlayerNotFound

from ..models import PredictionLog
from ..services import (
    LineupError,
    cached_player_stats,
    get_metrics,
    run_prediction,
    save_prediction,
)
from .dataset import matches_by_id
from .serializers import (
    ErrorSerializer,
    LineupSerializer,
    MatchFilterSerializer,
    MatchSerializer,
    MetricsSerializer,
    PlayerSerializer,
    PredictionResultSerializer,
    SavedPredictionSerializer,
    UnknownPlayersSerializer,
)


class UpstreamError(APIException):
    """FACEIT failed. Its message is withheld: it can describe our own config."""

    status_code = status.HTTP_502_BAD_GATEWAY
    default_detail = "The FACEIT API is unavailable; try again shortly."
    default_code = "upstream_error"


class UnknownPlayers(APIException):
    """The request is well-formed but names players FACEIT has no stats for."""

    status_code = status.HTTP_422_UNPROCESSABLE_ENTITY

    def __init__(self, players: list[str]):
        # A dict detail becomes the response body as-is.
        self.detail = {"detail": "No CS2 stats found for some players.", "players": players}


def predict_or_raise(team_a: list[str], team_b: list[str]) -> dict:
    """run_prediction, with its failures translated to HTTP errors."""
    try:
        return run_prediction(team_a, team_b)
    except LineupError as exc:
        if all(isinstance(reason, PlayerNotFound) for reason in exc.failures.values()):
            raise UnknownPlayers(list(exc.failures)) from exc
        raise UpstreamError() from exc


class PageSizePagination(PageNumberPagination):
    page_size = 20
    page_size_query_param = "page_size"
    max_page_size = 100


@method_decorator(conditional_page, name="dispatch")  # ETag, and 304 when unchanged
class StaticDataView(GenericAPIView):
    """Base for data that only changes on a redeploy: public and HTTP-cacheable."""

    permission_classes = [AllowAny]

    def finalize_response(self, request, response, *args, **kwargs):
        response = super().finalize_response(request, response, *args, **kwargs)
        if response.status_code == status.HTTP_200_OK:  # never cache a 404 or 429
            patch_cache_control(response, public=True, max_age=3600)
        return response


class PlayerDetail(APIView):
    permission_classes = [AllowAny]
    throttle_scope = "faceit"

    @extend_schema(
        summary="A player's Elo and recent form",
        responses={200: PlayerSerializer, 404: ErrorSerializer, 502: ErrorSerializer},
    )
    def get(self, request, nickname: str):
        try:
            stats = cached_player_stats(nickname)
        except PlayerNotFound as exc:
            raise NotFound(f"No CS2 stats found for '{nickname}'.") from exc
        except FaceitError as exc:
            raise UpstreamError() from exc
        return Response(PlayerSerializer(stats).data)


class Predict(APIView):
    permission_classes = [AllowAny]
    throttle_scope = "faceit"

    @extend_schema(
        summary="Win probability for a matchup (nothing is saved)",
        parameters=[
            OpenApiParameter(
                side, str, required=True, description="Five comma-separated FACEIT nicknames."
            )
            for side in ("team_a", "team_b")
        ],
        responses={
            200: PredictionResultSerializer,
            422: UnknownPlayersSerializer,
            502: ErrorSerializer,
        },
    )
    def get(self, request):
        lineup = LineupSerializer(
            data={
                side: [n for n in request.query_params.get(side, "").split(",") if n.strip()]
                for side in ("team_a", "team_b")
            }
        )
        lineup.is_valid(raise_exception=True)
        return Response(PredictionResultSerializer(predict_or_raise(**lineup.validated_data)).data)


class PredictionList(GenericAPIView):
    permission_classes = [IsAuthenticated]
    queryset = PredictionLog.objects.order_by("-created_at", "-id")
    serializer_class = SavedPredictionSerializer
    pagination_class = PageSizePagination

    def get_throttles(self):
        # Only creating a prediction calls FACEIT; listing just reads the DB.
        self.throttle_scope = "faceit" if self.request.method == "POST" else None
        return super().get_throttles()

    @extend_schema(
        summary="Saved predictions, newest first",
        responses={200: SavedPredictionSerializer(many=True), 401: ErrorSerializer},
    )
    def get(self, request):
        page = self.paginate_queryset(self.get_queryset())
        return self.get_paginated_response(self.get_serializer(page, many=True).data)

    @extend_schema(
        summary="Predict a matchup and save it",
        request=LineupSerializer,
        responses={
            201: SavedPredictionSerializer,
            401: ErrorSerializer,
            422: UnknownPlayersSerializer,
            502: ErrorSerializer,
        },
    )
    def post(self, request):
        lineup = LineupSerializer(data=request.data)
        lineup.is_valid(raise_exception=True)
        teams = lineup.validated_data
        log = save_prediction(**teams, prob_a=predict_or_raise(**teams)["prob_a"])
        location = reverse("api:prediction-detail", args=[log.pk], request=request)
        return Response(
            self.get_serializer(log).data,
            status=status.HTTP_201_CREATED,
            headers={"Location": location},
        )


class PredictionDetail(APIView):
    permission_classes = [IsAuthenticated]

    @extend_schema(
        summary="One saved prediction",
        responses={200: SavedPredictionSerializer, 401: ErrorSerializer, 404: ErrorSerializer},
    )
    def get(self, request, pk: int):
        log = get_object_or_404(PredictionLog, pk=pk)
        return Response(SavedPredictionSerializer(log).data)


class MatchList(StaticDataView):
    serializer_class = MatchSerializer
    pagination_class = PageSizePagination

    @extend_schema(
        summary="Matches in the training/evaluation dataset, newest first",
        parameters=[MatchFilterSerializer],
        responses={200: MatchSerializer(many=True)},
    )
    def get(self, request):
        filters = MatchFilterSerializer(data=request.query_params)
        filters.is_valid(raise_exception=True)
        wanted = filters.validated_data
        matches = [
            m
            for m in matches_by_id().values()
            if ("date_from" not in wanted or m["finished_at"].date() >= wanted["date_from"])
            and ("date_to" not in wanted or m["finished_at"].date() <= wanted["date_to"])
            and ("winner" not in wanted or m["winner"] == wanted["winner"])
        ]
        page = self.paginate_queryset(matches)
        return self.get_paginated_response(self.get_serializer(page, many=True).data)


class MatchDetail(StaticDataView):
    serializer_class = MatchSerializer

    @extend_schema(
        summary="One match from the dataset",
        responses={200: MatchSerializer, 404: ErrorSerializer},
    )
    def get(self, request, match_id: str):
        match = matches_by_id().get(match_id)
        if match is None:
            raise NotFound("No such match in the dataset.")
        return Response(self.get_serializer(match).data)


class ModelMetrics(StaticDataView):
    serializer_class = MetricsSerializer

    @extend_schema(
        summary="Held-out and walk-forward results, model vs the Elo formula",
        responses={200: MetricsSerializer, 404: ErrorSerializer},
    )
    def get(self, request):
        metrics = get_metrics()
        if metrics is None:
            raise NotFound("Metrics have not been generated.")
        return Response(self.get_serializer(metrics).data)


@extend_schema(exclude=True)
class UnknownEndpoint(APIView):
    """JSON 404 for unmatched /api/v1/ paths, instead of the site's HTML page."""

    permission_classes = [AllowAny]

    def initial(self, request, *args, **kwargs):
        raise NotFound("No such endpoint. See /api/v1/docs for the available ones.")
