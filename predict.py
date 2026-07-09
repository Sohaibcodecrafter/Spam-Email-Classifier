import argparse

from src.pipeline.prediction_pipeline import PredictionPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify a single email message.")
    parser.add_argument("text", nargs="*", help="Email text to classify.")
    args = parser.parse_args()

    email_text = " ".join(args.text).strip()
    if not email_text:
        email_text = input("Email text: ").strip()

    pipeline = PredictionPipeline()
    result = pipeline.predict_single_email(email_text)
    print(result["prediction"])


if __name__ == "__main__":
    main()
