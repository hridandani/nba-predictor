from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .db import connect


ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "data" / "python-ml-model.joblib"
MODEL_SUMMARY_PATH = ROOT_DIR / "data" / "python-ml-model.json"
BACKTEST_REPORT_PATH = ROOT_DIR / "data" / "backtest-report.json"

FEATURE_KEYS = [
    "offense_diff",
    "defense_diff",
    "pace_diff",
    "effective_fg_diff",
    "rebound_rate_diff",
    "turnover_rate_diff",
    "free_throw_rate_diff",
    "assist_diff",
    "rebound_diff",
    "defensive_activity_diff",
    "turnover_count_diff",
    "last_five_margin_diff",
    "last_five_wins_diff",
    "venue_diff",
    "injury_diff",
    "head_to_head_diff",
    "star_diff",
    "rest_diff",
    "back_to_back_diff",
    "three_in_four_diff",
    "games_last_seven_diff",
    "minutes_load_diff",
    "recent_points_for_diff",
    "recent_points_against_diff",
    "recent_total_diff",
    "scoring_volatility_diff",
]


class WeightedProbabilityEnsemble(BaseEstimator, ClassifierMixin):
    def __init__(self, estimators: list | None = None, weights: list[float] | None = None) -> None:
        self.estimators = estimators
        self.weights = weights

    def fit(self, x, y):
        self.classes_ = np.array([0.0, 1.0])
        self.fitted_estimators_ = [
            clone(estimator).fit(x, y)
            for estimator in self.estimators
        ]
        return self

    def predict_proba(self, x):
        weights = np.array(self.weights, dtype=float)
        weights = weights / weights.sum()
        probabilities = [
            estimator.predict_proba(x)
            for estimator in self.fitted_estimators_
        ]
        return sum(
            weight * probability
            for weight, probability in zip(weights, probabilities)
        )

    def predict(self, x):
        return (self.predict_proba(x)[:, 1] >= 0.5).astype(int)


def load_training_rows() -> list[dict]:
    with connect() as connection:
        rows = connection.execute(
            """
            select
              t.game_id,
              t.game_date,
              t.home_team_id,
              t.away_team_id,
              t.offense_diff,
              t.defense_diff,
              t.pace_diff,
              coalesce(t.effective_fg_diff, 0) as effective_fg_diff,
              coalesce(t.rebound_rate_diff, 0) as rebound_rate_diff,
              coalesce(t.turnover_rate_diff, 0) as turnover_rate_diff,
              coalesce(t.free_throw_rate_diff, 0) as free_throw_rate_diff,
              coalesce(t.assist_diff, 0) as assist_diff,
              coalesce(t.rebound_diff, 0) as rebound_diff,
              coalesce(t.defensive_activity_diff, 0) as defensive_activity_diff,
              coalesce(t.turnover_count_diff, 0) as turnover_count_diff,
              t.last_five_margin_diff,
              t.last_five_wins_diff,
              t.venue_diff,
              t.injury_diff,
              t.head_to_head_diff,
              t.star_diff,
              t.rest_diff,
              coalesce(t.back_to_back_diff, 0) as back_to_back_diff,
              coalesce(t.three_in_four_diff, 0) as three_in_four_diff,
              coalesce(t.games_last_seven_diff, 0) as games_last_seven_diff,
              coalesce(t.minutes_load_diff, 0) as minutes_load_diff,
              t.recent_points_for_diff,
              t.recent_points_against_diff,
              t.recent_total_diff,
              t.scoring_volatility_diff,
              t.home_win,
              g.home_score,
              g.away_score
            from training_examples t
            join games g on g.id = t.game_id
            where g.home_score is not null and g.away_score is not null
            order by t.game_date asc, t.game_id asc
            """
        ).fetchall()
    return [dict(row) for row in rows]


def split_rows(rows: list[dict], validation_ratio: float = 0.2) -> tuple[list[dict], list[dict]]:
    if len(rows) < 10:
        return rows, rows
    split_index = max(1, int(len(rows) * (1 - validation_ratio)))
    return rows[:split_index], rows[split_index:]


def rows_to_matrix(rows: list[dict]) -> list[list[float]]:
    return [
        [float(row[key]) for key in FEATURE_KEYS]
        for row in rows
    ]


def rows_to_targets(rows: list[dict], key: str) -> list[float]:
    return [float(row[key]) for row in rows]


def build_classifier() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=5000, C=1.0, solver="lbfgs")),
        ]
    )


def build_regularized_classifier() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=5000, C=0.03, solver="lbfgs")),
        ]
    )


def build_random_forest_classifier() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=100,
        max_depth=4,
        min_samples_leaf=20,
        random_state=7,
        n_jobs=-1,
    )


def build_probability_ensemble() -> WeightedProbabilityEnsemble:
    return WeightedProbabilityEnsemble(
        estimators=[
            build_regularized_classifier(),
            build_random_forest_classifier(),
        ],
        weights=[0.5, 0.5],
    )


def build_gradient_classifier() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_depth=3,
        max_iter=250,
        min_samples_leaf=12,
        l2_regularization=0.3,
        random_state=7,
    )


def build_regressor() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=3.0)),
        ]
    )


def build_linear_regressor() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]
    )


def build_gradient_regressor() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        learning_rate=0.05,
        max_depth=3,
        max_iter=250,
        min_samples_leaf=12,
        l2_regularization=0.3,
        random_state=7,
    )


def rows_to_score_targets(rows: list[dict]) -> tuple[list[float], list[float]]:
    totals = [float(row["home_score"]) + float(row["away_score"]) for row in rows]
    margins = [float(row["home_score"]) - float(row["away_score"]) for row in rows]
    return totals, margins


def evaluate_classifier(model, x_valid, y_valid) -> dict:
    probabilities = model.predict_proba(x_valid)
    predictions = model.predict(x_valid)
    return {
        "accuracy": float(accuracy_score(y_valid, predictions)),
        "log_loss": float(log_loss(y_valid, probabilities, labels=[0.0, 1.0])),
        "brier_score": float(brier_score_loss(y_valid, probabilities[:, 1])),
        "probabilities": probabilities,
        "predictions": predictions,
    }


def classifier_candidates() -> list[tuple[str, object]]:
    return [
        ("probability_ensemble", build_probability_ensemble()),
        ("regularized_logistic_regression", build_regularized_classifier()),
        ("logistic_regression", build_classifier()),
        ("random_forest", build_random_forest_classifier()),
        ("hist_gradient_boosting", build_gradient_classifier()),
    ]


def preferred_backtest_classifier_name() -> str | None:
    if not BACKTEST_REPORT_PATH.exists():
        return None

    try:
        report = json.loads(BACKTEST_REPORT_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    return report.get("best_model")


def choose_classifier(x_train, y_train_class, x_valid, y_valid_class):
    candidates = classifier_candidates()
    preferred_name = preferred_backtest_classifier_name()
    best_name = None
    best_model = None
    best_metrics = None
    preferred_result = None

    for name, model in candidates:
        model.fit(x_train, y_train_class)
        metrics = evaluate_classifier(model, x_valid, y_valid_class)
        if name == preferred_name:
            preferred_result = (name, model, metrics)
        if (
            best_metrics is None
            or metrics["log_loss"] < best_metrics["log_loss"] - 1e-9
            or (
                abs(metrics["log_loss"] - best_metrics["log_loss"]) <= 1e-9
                and metrics["brier_score"] < best_metrics["brier_score"]
            )
            or (
                abs(metrics["log_loss"] - best_metrics["log_loss"]) <= 1e-9
                and abs(metrics["brier_score"] - best_metrics["brier_score"]) <= 1e-9
                and metrics["accuracy"] > best_metrics["accuracy"]
            )
        ):
            best_name = name
            best_model = model
            best_metrics = metrics

    if preferred_result is not None:
        return preferred_result

    return best_name, best_model, best_metrics


def evaluate_score_models(total_model, margin_model, x_valid, y_valid_home_score, y_valid_away_score, y_valid_total_score, y_valid_margin) -> dict:
    total_predictions = total_model.predict(x_valid)
    margin_predictions = margin_model.predict(x_valid)
    home_predictions = [
        (total + margin) / 2 for total, margin in zip(total_predictions, margin_predictions)
    ]
    away_predictions = [
        (total - margin) / 2 for total, margin in zip(total_predictions, margin_predictions)
    ]
    return {
        "home_mae": float(mean_absolute_error(y_valid_home_score, home_predictions)),
        "away_mae": float(mean_absolute_error(y_valid_away_score, away_predictions)),
        "total_mae": float(mean_absolute_error(y_valid_total_score, total_predictions)),
        "margin_mae": float(mean_absolute_error(y_valid_margin, margin_predictions)),
        "total_predictions": total_predictions,
        "margin_predictions": margin_predictions,
        "home_predictions": home_predictions,
        "away_predictions": away_predictions,
    }


def choose_score_models(x_train, y_train_total_score, y_train_margin, x_valid, y_valid_home_score, y_valid_away_score, y_valid_total_score, y_valid_margin):
    candidates = [
        ("linear_regression", build_linear_regressor, build_linear_regressor),
        ("ridge", build_regressor, build_regressor),
        ("hist_gradient_boosting", build_gradient_regressor, build_gradient_regressor),
    ]
    best_name = None
    best_total_model = None
    best_margin_model = None
    best_metrics = None

    for name, total_builder, margin_builder in candidates:
        total_model = total_builder()
        total_model.fit(x_train, y_train_total_score)
        margin_model = margin_builder()
        margin_model.fit(x_train, y_train_margin)
        metrics = evaluate_score_models(
            total_model,
            margin_model,
            x_valid,
            y_valid_home_score,
            y_valid_away_score,
            y_valid_total_score,
            y_valid_margin,
        )
        if best_metrics is None or (
            metrics["home_mae"] + metrics["away_mae"]
        ) < (
            best_metrics["home_mae"] + best_metrics["away_mae"]
        ):
            best_name = name
            best_total_model = total_model
            best_margin_model = margin_model
            best_metrics = metrics

    return best_name, best_total_model, best_margin_model, best_metrics


def train_full_model() -> dict:
    rows = load_training_rows()
    train_rows, valid_rows = split_rows(rows)

    x_train = rows_to_matrix(train_rows)
    x_valid = rows_to_matrix(valid_rows)
    y_train_class = rows_to_targets(train_rows, "home_win")
    y_valid_class = rows_to_targets(valid_rows, "home_win")
    y_train_home_score = rows_to_targets(train_rows, "home_score")
    y_valid_home_score = rows_to_targets(valid_rows, "home_score")
    y_train_away_score = rows_to_targets(train_rows, "away_score")
    y_valid_away_score = rows_to_targets(valid_rows, "away_score")
    y_train_total_score, y_train_margin = rows_to_score_targets(train_rows)
    y_valid_total_score, y_valid_margin = rows_to_score_targets(valid_rows)

    classifier_name, classifier, classifier_metrics = choose_classifier(
        x_train,
        y_train_class,
        x_valid,
        y_valid_class,
    )

    score_model_name, total_score_regressor, margin_regressor, score_metrics = choose_score_models(
        x_train,
        y_train_total_score,
        y_train_margin,
        x_valid,
        y_valid_home_score,
        y_valid_away_score,
        y_valid_total_score,
        y_valid_margin,
    )

    summary = {
        "feature_keys": FEATURE_KEYS,
        "training": {
            "sample_size": len(rows),
            "train_size": len(train_rows),
            "validation_size": len(valid_rows),
            "classifier_metrics": {
                "model": classifier_name,
                "accuracy": round(classifier_metrics["accuracy"], 3),
                "log_loss": round(classifier_metrics["log_loss"], 4),
                "brier_score": round(classifier_metrics["brier_score"], 4),
            },
            "home_score_metrics": {
                "model": score_model_name,
                "mae": round(score_metrics["home_mae"], 3),
            },
            "away_score_metrics": {
                "model": score_model_name,
                "mae": round(score_metrics["away_mae"], 3),
            },
            "total_score_metrics": {
                "model": score_model_name,
                "mae": round(score_metrics["total_mae"], 3),
            },
            "margin_metrics": {
                "model": score_model_name,
                "mae": round(score_metrics["margin_mae"], 3),
            },
        },
    }

    artifact = {
        "feature_keys": FEATURE_KEYS,
        "classifier": classifier,
        "total_score_regressor": total_score_regressor,
        "margin_regressor": margin_regressor,
        "summary": summary,
    }

    joblib.dump(artifact, MODEL_PATH)
    MODEL_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_model_artifact() -> dict:
    return joblib.load(MODEL_PATH)


def load_model_summary() -> dict:
    return json.loads(MODEL_SUMMARY_PATH.read_text(encoding="utf-8"))


def predict_from_features(features: dict) -> dict:
    artifact = load_model_artifact()
    feature_vector = [[
        float(features["offenseDiff"]),
        float(features["defenseDiff"]),
        float(features["paceDiff"]),
        float(features.get("effectiveFgDiff", 0)),
        float(features.get("reboundRateDiff", 0)),
        float(features.get("turnoverRateDiff", 0)),
        float(features.get("freeThrowRateDiff", 0)),
        float(features.get("assistDiff", 0)),
        float(features.get("reboundDiff", 0)),
        float(features.get("defensiveActivityDiff", 0)),
        float(features.get("turnoverCountDiff", 0)),
        float(features["lastFiveMarginDiff"]),
        float(features["lastFiveWinsDiff"]),
        float(features["venueDiff"]),
        float(features["injuryDiff"]),
        float(features["headToHeadDiff"]),
        float(features["starDiff"]),
        float(features["restDiff"]),
        float(features.get("backToBackDiff", 0)),
        float(features.get("threeInFourDiff", 0)),
        float(features.get("gamesLastSevenDiff", 0)),
        float(features.get("minutesLoadDiff", 0)),
        float(features.get("recentPointsForDiff", 0)),
        float(features.get("recentPointsAgainstDiff", 0)),
        float(features.get("recentTotalDiff", 0)),
        float(features.get("scoringVolatilityDiff", 0)),
    ]]

    home_win_probability = float(artifact["classifier"].predict_proba(feature_vector)[0][1])
    projected_total_score = float(artifact["total_score_regressor"].predict(feature_vector)[0])
    projected_margin = float(artifact["margin_regressor"].predict(feature_vector)[0])
    probability_margin = (home_win_probability - 0.5) * 24
    blended_margin = projected_margin * 0.7 + probability_margin * 0.3
    projected_home_score = (projected_total_score + blended_margin) / 2
    projected_away_score = (projected_total_score - blended_margin) / 2

    return {
        "homeWinProbability": round(home_win_probability, 6),
        "projectedHomeScore": round(projected_home_score, 3),
        "projectedAwayScore": round(projected_away_score, 3),
        "projectedTotalScore": round(projected_total_score, 3),
        "projectedMargin": round(blended_margin, 3),
    }
