"""Flask interface for the supplied CGPA/IQ KNN classifier."""

from pathlib import Path

import joblib
import numpy as np
from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "knn.pkl"

app = Flask(__name__)
app.config["SECRET_KEY"] = "change-this-before-production"

model = joblib.load(MODEL_PATH)
FEATURES = list(getattr(model, "feature_names_in_", ["cgpa", "iq"]))


@app.get("/")
def home():
    return render_template("index.html", features=FEATURES)


@app.post("/predict")
def predict():
    try:
        values = [float(request.form[name]) for name in FEATURES]
        if not np.all(np.isfinite(values)):
            raise ValueError("Enter finite numbers for both fields.")
        sample = np.asarray([values], dtype=float)
        predicted_class = model.predict(sample)[0]
        probabilities = getattr(model, "predict_proba", None)
        confidence = None
        if callable(probabilities):
            confidence = float(np.max(probabilities(sample)[0])) * 100

        # This supplied model uses labels 0 and 1. Their human meaning depends
        # on the original dataset's label mapping, which is not stored here.
        label = str(predicted_class)
        return render_template(
            "index.html",
            features=FEATURES,
            submitted=dict(zip(FEATURES, values)),
            prediction=label,
            confidence=confidence,
        )
    except (KeyError, TypeError, ValueError) as exc:
        return render_template(
            "index.html", features=FEATURES, error=str(exc) or "Please enter valid numbers."
        ), 400
    except Exception:
        app.logger.exception("Prediction failed")
        return render_template(
            "index.html", features=FEATURES,
            error="The model could not process this input. Check that the model file is valid.",
        ), 500


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(__import__("os").environ.get("PORT", 5000)), debug=False)
