from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Callable

from sklearn.metrics import accuracy_score, brier_score_loss, log_loss

from .ml_training import (
    ROOT_DIR,
    build_classifier,
    build_gradient_classifier,
    build_probability_ensemble,
    build_random_forest_classifier,
    build_regularized_classifier,
    load_training_rows,
    rows_to_matrix,
    rows_to_targets,
)


REPORT_PATH = ROOT_DIR / "data" / "backtest-report.json"


ClassifierFactory = Callable[[], object]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run chronological backtests for the NBA winner model.")
    parser.add_argument("--min-train-games", type=int, default=350)
    parser.add_argument("--test-window-games", type=int, default=80)
    parser.add_argument("--output", default=str(REPORT_PATH))
    return parser.parse_args()


def classifier_candidates() -> list[tuple[str, ClassifierFactory]]:
    return [
        ("probability_ensemble", build_probability_ensemble),
        ("regularized_logistic_regression", build_regularized_classifier),
        ("logistic_regression", build_classifier),
        ("random_forest", build_random_forest_classifier),
        ("hist_gradient_boosting", build_gradient_classifier),
    ]


def make_windows(rows: list[dict], min_train_games: int, test_window_games: int) -> list[tuple[list[dict], list[dict]]]:
    windows = []
    start = min_train_games
    while start < len(rows):
        end = min(start + test_window_games, len(rows))
        train_rows = rows[:start]
        test_rows = rows[start:end]
        if test_rows:
            windows.append((train_rows, test_rows))
        start = end
    return windows


def probability_bin(probability: float) -> str:
    lower = int(probability * 10) * 10
    upper = lower + 10
    if upper > 100:
        lower = 90
        upper = 100
    return f"{lower}-{upper}%"


def summarize_calibration(predictions: list[dict]) -> list[dict]:
    buckets: dict[str, list[dict]] = defaultdict(list)
    for row in predictions:
        buckets[probability_bin(row["home_win_probability"])].append(row)

    summary = []
    for bucket in sorted(buckets):
        rows = buckets[bucket]
        summary.append(
            {
                "bucket": bucket,
                "count": len(rows),
                "avg_predicted_home_win_probability": round(
                    sum(row["home_win_probability"] for row in rows) / len(rows),
                    3,
                ),
                "actual_home_win_rate": round(sum(row["actual"] for row in rows) / len(rows), 3),
            }
        )
    return summary


def evaluate_predictions(predictions: list[dict]) -> dict:
    actuals = [row["actual"] for row in predictions]
    probabilities = [row["home_win_probability"] for row in predictions]
    predicted_classes = [1 if probability >= 0.5 else 0 for probability in probabilities]

    return {
        "games": len(predictions),
        "accuracy": round(float(accuracy_score(actuals, predicted_classes)), 3),
        "log_loss": round(float(log_loss(actuals, probabilities, labels=[0, 1])), 4),
        "brier_score": round(float(brier_score_loss(actuals, probabilities)), 4),
        "calibration": summarize_calibration(predictions),
    }


def backtest_candidate(name: str, factory: ClassifierFactory, windows: list[tuple[list[dict], list[dict]]]) -> dict:
    all_predictions = []
    window_summaries = []

    for index, (train_rows, test_rows) in enumerate(windows, start=1):
        model = factory()
        model.fit(rows_to_matrix(train_rows), rows_to_targets(train_rows, "home_win"))

        probabilities = model.predict_proba(rows_to_matrix(test_rows))[:, 1]
        window_predictions = []
        for row, probability in zip(test_rows, probabilities):
            prediction = {
                "game_id": row["game_id"],
                "game_date": row["game_date"],
                "home_team_id": row["home_team_id"],
                "away_team_id": row["away_team_id"],
                "home_win_probability": float(probability),
                "actual": int(row["home_win"]),
            }
            window_predictions.append(prediction)
            all_predictions.append(prediction)

        window_summaries.append(
            {
                "window": index,
                "train_games": len(train_rows),
                "test_games": len(test_rows),
                "test_start": test_rows[0]["game_date"],
                "test_end": test_rows[-1]["game_date"],
                **evaluate_predictions(window_predictions),
            }
        )

    return {
        "model": name,
        "overall": evaluate_predictions(all_predictions),
        "windows": window_summaries,
    }


def choose_best(results: list[dict]) -> dict:
    return sorted(
        results,
        key=lambda result: (
            result["overall"]["log_loss"],
            result["overall"]["brier_score"],
            -result["overall"]["accuracy"],
        ),
    )[0]


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows = load_training_rows()
    windows = make_windows(rows, args.min_train_games, args.test_window_games)
    if not windows:
        raise SystemExit("Not enough training examples to run a backtest.")

    results = [
        backtest_candidate(name, factory, windows)
        for name, factory in classifier_candidates()
    ]
    best = choose_best(results)
    report = {
        "sample_size": len(rows),
        "min_train_games": args.min_train_games,
        "test_window_games": args.test_window_games,
        "window_count": len(windows),
        "best_model": best["model"],
        "results": results,
    }

    output_path = Path(args.output)
    write_report(output_path, report)

    print("Backtest complete.")
    print(f"Samples: {report['sample_size']}")
    print(f"Windows: {report['window_count']}")
    print(f"Best model: {report['best_model']}")
    for result in results:
        overall = result["overall"]
        print(
            f"{result['model']}: accuracy={overall['accuracy']} "
            f"log_loss={overall['log_loss']} brier={overall['brier_score']} "
            f"games={overall['games']}"
        )
    print(f"Saved report to: {output_path}")


if __name__ == "__main__":
    main()
