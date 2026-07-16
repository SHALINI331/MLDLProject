# Smart Maize Growth Stage Prediction System — Flask Edition

A web port of the Tkinter desktop app. Same logic (Random Forest on
sensor readings + NASNet CNN on a leaf/plant image, cross-checked
against each other), served as a Flask website with an AJAX front end.

## 1. Install dependencies

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Add your model files

Place these four files inside the `models/` folder (same names as the
desktop app used):

```
models/
├── rf_model.pkl
├── scaler.pkl
├── label_encoder.pkl
└── nas_model.h5
```

The site still runs without them, but the banner will show which
files are missing and prediction will be disabled until they're added.

## 3. Run the server

```bash
python app.py
```

Then open **http://localhost:5000** in your browser.

## How it works

- Upload a maize image and fill in the six sensor fields (Days After
  Sowing, Temperature, Humidity, Soil Moisture, Rainfall, NDVI).
- `/predict` runs both models, compares their predicted growth stage,
  and returns a JSON report: match/mismatch status, agronomic
  recommendations, fertilizer guidance, and per-stage probabilities
  for both models.
- The front end renders the report, a Sensor-vs-Image probability bar
  chart (Chart.js), and appends a row to the in-page history table.
- History is kept in memory on the server for the running session
  (`Clear` button empties it). For persistence across restarts or
  multiple users, swap the in-memory list for a database.

## Notes

- Max upload size is 10 MB; accepted formats are `.jpg`, `.jpeg`, `.png`.
- For production use, run behind a WSGI server (e.g. `gunicorn app:app`)
  instead of the Flask dev server, and disable `debug=True`.
