MindMetrics AI — reviewed app update

Files in this bundle:
- app.py: updated Streamlit dashboard
- mindmetrics_logo.png: sidebar logo asset

Apply:
1. Stop the currently running Streamlit app with Ctrl+C in VS Code terminal.
2. Copy app.py and mindmetrics_logo.png into the root MindMetrics_AI project folder,
   beside common.py and StressLevelDataset.csv. Replace only the old app.py.
3. Leave model_comparison.py, common.py, calibration outputs and saved model artifacts
   unchanged for this UI-only update.
4. Run:
   .\.venv\Scripts\python.exe -m streamlit run app.py

Changes in this revision:
- ECE headline compares observed ECE to the simulated threshold numerically and has no misleading delta arrow.
- SHAP metadata row counts and post-hoc source flags are checked against the saved split.
- Error logging uses a bounded rotating log when possible and falls back without crashing the page.
- Cache invalidation uses file size/mtime, includes app.py/common.py, and leaves full file hashes to verification on cache misses.
- Low/Medium/High use a consistent single-hue blue scale; SHAP contribution direction uses a separate blue/orange pair.
- Sidebar items link to real in-page anchors; unsupported health/support claims were removed.
- Input defaults are explained; submitted values differing from medians are reported.
- The SHAP chart states top-10 and remaining-10 contribution sums; missing confidence intervals are labelled unavailable.
- Novelty threshold text explains that about 5% of the training leave-one-out reference distances exceed it by construction.
- Duplicate CSS declarations were consolidated.

Validation performed here:
- Python syntax compilation passed.
- Full Streamlit runtime could not be verified in this workspace because the user's local outputs/ artifacts
  are not present here. Do not rerun model_comparison.py --final for this UI update.
