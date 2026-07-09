import argparse

from src.pipeline.training_pipeline import TrainingPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the spam email classifier.")
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Number of cross-validation folds for model selection.",
    )
    args = parser.parse_args()

    pipeline = TrainingPipeline()
    state = pipeline.run_pipeline(cv_folds=args.cv_folds)
    print(f"Best model: {state.best_model_name}")
    print(f"Best F1-score: {state.model_metrics[state.best_model_name]['f1_score']:.4f}")


if __name__ == "__main__":
    main()
