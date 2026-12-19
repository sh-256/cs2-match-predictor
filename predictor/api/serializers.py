"""Input validation and output shapes for the REST API."""

from __future__ import annotations

from rest_framework import serializers

from ..forms import TEAM_SIZE

SIDES = ("team_a", "team_b")


class NicknameField(serializers.CharField):
    def __init__(self, **kwargs):
        super().__init__(max_length=32, **kwargs)

    def to_internal_value(self, data):
        name = super().to_internal_value(data)
        # Line-ups are stored comma-joined, so a comma would corrupt them.
        if "," in name:
            raise serializers.ValidationError("Nicknames cannot contain commas.")
        return name


class LineupSerializer(serializers.Serializer):
    """Ten distinct FACEIT nicknames, five per team."""

    team_a = serializers.ListField(
        child=NicknameField(), min_length=TEAM_SIZE, max_length=TEAM_SIZE
    )
    team_b = serializers.ListField(
        child=NicknameField(), min_length=TEAM_SIZE, max_length=TEAM_SIZE
    )

    def validate(self, attrs):
        names = [name.lower() for name in attrs["team_a"] + attrs["team_b"]]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise serializers.ValidationError(
                f"Each player can appear only once; repeated: {', '.join(repeated)}"
            )
        return attrs


class MatchFilterSerializer(serializers.Serializer):
    date_from = serializers.DateField(required=False, help_text="Earliest UTC date, inclusive.")
    date_to = serializers.DateField(required=False, help_text="Latest UTC date, inclusive.")
    winner = serializers.ChoiceField(choices=SIDES, required=False)

    def validate(self, attrs):
        if "date_from" in attrs and "date_to" in attrs and attrs["date_from"] > attrs["date_to"]:
            raise serializers.ValidationError("date_from must not be after date_to.")
        return attrs


# --- Output -----------------------------------------------------------------


class ErrorSerializer(serializers.Serializer):
    detail = serializers.CharField()


class UnknownPlayersSerializer(ErrorSerializer):
    players = serializers.ListField(child=serializers.CharField())


class PlayerSerializer(serializers.Serializer):
    nickname = serializers.CharField(source="username")
    player_id = serializers.CharField()
    elo = serializers.SerializerMethodField()
    matches = serializers.IntegerField(help_text="Recent matches the averages cover.")
    kd = serializers.FloatField()
    adr = serializers.FloatField()
    hs_percent = serializers.FloatField()
    win_rate = serializers.FloatField()

    def get_elo(self, stats) -> int | None:
        return round(stats["elo"]) if stats.get("elo") else None


class MatchSerializer(serializers.Serializer):
    match_id = serializers.CharField()
    finished_at = serializers.DateTimeField()
    winner = serializers.ChoiceField(choices=SIDES)
    elo_a = serializers.FloatField(allow_null=True)
    elo_b = serializers.FloatField(allow_null=True)
    kd_diff = serializers.FloatField(help_text="Team A average minus team B average.")
    adr_diff = serializers.FloatField()
    hs_percent_diff = serializers.FloatField()
    win_rate_diff = serializers.FloatField()


class LineupPlayerSerializer(serializers.Serializer):
    name = serializers.CharField()
    elo = serializers.IntegerField(allow_null=True)


class AveragesSerializer(serializers.Serializer):
    kd = serializers.FloatField()
    adr = serializers.FloatField()
    hs_percent = serializers.FloatField()
    win_rate = serializers.FloatField()


class PredictionResultSerializer(serializers.Serializer):
    """The output of services.run_prediction."""

    prob_a = serializers.FloatField(help_text="Model probability that team A wins.")
    favored = serializers.SerializerMethodField()
    prob_a_elo = serializers.FloatField(
        allow_null=True, help_text="The plain Elo formula's probability, for comparison."
    )
    players_a = LineupPlayerSerializer(many=True)
    players_b = LineupPlayerSerializer(many=True)
    avg_a = AveragesSerializer()
    avg_b = AveragesSerializer()

    def get_favored(self, result) -> str:
        return "team_a" if result["prob_a"] >= 0.5 else "team_b"


class SavedPredictionSerializer(serializers.Serializer):
    """A stored PredictionLog row."""

    id = serializers.IntegerField()
    team_a = serializers.SerializerMethodField()
    team_b = serializers.SerializerMethodField()
    prob_a = serializers.FloatField()
    favored = serializers.SerializerMethodField()
    created_at = serializers.DateTimeField()

    def get_team_a(self, log) -> list[str]:
        return [name.strip() for name in log.team_a.split(",")]

    def get_team_b(self, log) -> list[str]:
        return [name.strip() for name in log.team_b.split(",")]

    def get_favored(self, log) -> str:
        return "team_a" if log.prob_a >= 0.5 else "team_b"


class ScoresSerializer(serializers.Serializer):
    accuracy_pct = serializers.FloatField()
    auc = serializers.FloatField()
    ece = serializers.FloatField(help_text="Expected Calibration Error (lower is better).")


class WalkForwardSerializer(serializers.Serializer):
    n_oos = serializers.IntegerField(help_text="Out-of-sample predictions.")
    model = ScoresSerializer()
    faceit_elo = ScoresSerializer()


class MetricsSerializer(serializers.Serializer):
    n_train = serializers.IntegerField()
    n_test = serializers.IntegerField()
    n_total = serializers.IntegerField()
    test_from = serializers.DateField()
    test_to = serializers.DateField()
    model = ScoresSerializer()
    faceit_elo = ScoresSerializer()
    walk_forward = WalkForwardSerializer(required=False)
    generated = serializers.DateField()
