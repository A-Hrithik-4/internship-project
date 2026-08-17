"""
reporting package

Automated PDF report generation for the Track Log Analyzer project.

This package is a REPORTING layer only - it reads already-generated
outputs from Phases 3-6 (cleaning summary, statistics CSVs, visualization
PNGs, ML results) and lays them out as a professional PDF. It does not
reparse raw logs, does not reclean data, does not recompute statistics,
and does not retrain the Isolation Forest model.
"""