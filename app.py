"""Flask app for the CGPA / IQ KNN classifier (knn.pkl)."""
import warnings
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request

warnings.filterwarnings("ignore", category=UserWarning)

BASE_DIR = Path(__file__).resolve().parent
model = joblib.load(BASE_DIR / "knn.pkl")
FEATURES = list(getattr(model, "feature_names_in_", ["cgpa", "iq"]))

# Edit these if your labels mean something else (0 / 1 in your dataset).
LABELS = {0: "Placement unlikely", 1: "Placement likely"}

# Training points let the page draw the chart of past students.
_X = getattr(model, "_fit_X", None)
_y = getattr(model, "_y", None)
POINTS = []
if _X is not None and _y is not None:
    POINTS = [
        [round(float(a), 2), round(float(b), 2), int(model.classes_[c])]
        for (a, b), c in zip(_X, _y)
    ]

app = Flask(__name__)


def _range(i, pad, lo_cap=None):
    vals = [p[i] for p in POINTS] or [0, 10]
    lo, hi = min(vals) - pad, max(vals) + pad
    return [max(lo, lo_cap) if lo_cap is not None else lo, hi]


@app.get("/")
def home():
    cfg = {
        "features": FEATURES,
        "points": POINTS,
        "k": int(model.n_neighbors),
        "labels": {str(k): v for k, v in LABELS.items()},
        "cgpa": [round(_range(0, 0.5, 0)[0], 1), min(round(_range(0, 0.5)[1], 1), 10)],
        "iq": [int(_range(1, 15)[0]), int(_range(1, 15)[1]) + 1],
    }
    return render_template("index.html", cfg=cfg)


@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or request.form
    try:
        values = [float(data[f]) for f in FEATURES]
        if not np.all(np.isfinite(values)):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Enter a number for both CGPA and IQ."), 400

    sample = np.asarray([values], dtype=float)
    cls = int(model.predict(sample)[0])
    confidence = float(np.max(model.predict_proba(sample)[0])) * 100
    neighbours = model.kneighbors(sample, return_distance=False)[0].tolist()
    votes = sum(1 for i in neighbours if POINTS and POINTS[i][2] == cls)
    return jsonify(
        cls=cls,
        label=LABELS.get(cls, str(cls)),
        confidence=round(confidence, 1),
        votes=votes,
        neighbours=neighbours,
    )


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(debug=True)
