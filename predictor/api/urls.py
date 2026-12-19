from django.urls import path, re_path
from drf_spectacular.views import SpectacularAPIView, SpectacularSwaggerView

from . import views

app_name = "api"

urlpatterns = [
    path("players/<str:nickname>", views.PlayerDetail.as_view(), name="player-detail"),
    path("matches", views.MatchList.as_view(), name="match-list"),
    path("matches/<str:match_id>", views.MatchDetail.as_view(), name="match-detail"),
    path("predict", views.Predict.as_view(), name="predict"),
    path("predictions", views.PredictionList.as_view(), name="prediction-list"),
    path("predictions/<int:pk>", views.PredictionDetail.as_view(), name="prediction-detail"),
    path("model/metrics", views.ModelMetrics.as_view(), name="model-metrics"),
    path("schema", SpectacularAPIView.as_view(), name="schema"),
    path("docs", SpectacularSwaggerView.as_view(url_name="api:schema"), name="docs"),
    re_path(r"^.*$", views.UnknownEndpoint.as_view()),
]
