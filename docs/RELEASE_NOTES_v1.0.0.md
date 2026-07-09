# Release Notes: v1.0.0

## Summary

Version 1.0.0 prepares Spam Email Detection for public open-source use. It documents the architecture, security posture, usage workflows, model pipeline, and contribution process.

## Highlights

- TF-IDF plus linear SVM spam classification.
- CLI training and prediction.
- Streamlit UI for single and batch classification.
- MBOX batch processing.
- Persisted model and vectorizer artifacts.
- Model comparison reports.

## Migration Notes

- Install dependencies from `requirements.txt`.
- Use `py train.py` for retraining.
- Use `py predict.py "<message>"` for CLI prediction.
- Use `py -m streamlit run app.py` for UI.
- Treat pickle artifacts as trusted files only.

## Known Limitations

- Confidence is unavailable for the default SVM unless probability estimation or calibration is enabled.
- Full GridSearchCV can be slow.
- MBOX processing is synchronous.
- The model is only as current as the training dataset.
