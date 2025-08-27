- Add Streamlit app (app.py) for general-population CVD risk prediction.
- Load saved model (best_cvd_model.pkl) and optional optimal_threshold.pkl.
- Inputs cover 10 features incl. Diabetes_binary:
  DiffWalk, Age, HighBP, PhysHlth, HighChol, Diabetes_binary,
  Income, Smoker, Education, PhysActivity.
- Single prediction + batch CSV scoring, adjustable decision threshold,
  simple feature importance view, and CSV download.

Files:
- app.py
- best_cvd_model.pkl
- optimal_threshold.pkl (optional; used if present)
- requirements.txt

Run locally:
  pip install -r requirements.txt
  streamlit run app.py

Notes:
- Model trained on BRFSS 2015; app is for educational use and requires
  external validation/calibration before clinical use.
