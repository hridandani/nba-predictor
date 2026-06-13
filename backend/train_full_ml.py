from __future__ import annotations

from .ml_training import MODEL_PATH, MODEL_SUMMARY_PATH, train_full_model


def main() -> None:
    summary = train_full_model()
    metrics = summary["training"]
    print("Full scikit-learn ML model trained.")
    print(f"Samples: {metrics['sample_size']}")
    print(f"Validation accuracy: {metrics['classifier_metrics']['accuracy']}")
    print(f"Validation log loss: {metrics['classifier_metrics']['log_loss']}")
    print(f"Home score MAE: {metrics['home_score_metrics']['mae']}")
    print(f"Away score MAE: {metrics['away_score_metrics']['mae']}")
    print(f"Total score MAE: {metrics['total_score_metrics']['mae']}")
    print(f"Margin MAE: {metrics['margin_metrics']['mae']}")
    print(f"Saved to: {MODEL_PATH}")
    print(f"Summary saved to: {MODEL_SUMMARY_PATH}")


if __name__ == "__main__":
    main()
