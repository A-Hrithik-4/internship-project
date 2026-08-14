"""
ml package

Feature engineering, unsupervised anomaly detection (Isolation Forest),
and soft-validation/evaluation for the Track Log Analyzer project.

This package is independent of parser/, analysis/, and visualization/ -
it only consumes the cleaned CSV produced by parser.cleaner.DataCleaner
(data/processed/track_log_cleaned.csv) and does not import from those
packages.
"""