import joblib
import numpy as np

model = joblib.load("model.pkl")


def predict_risk(features):
    """
    features = [Recency, Frequency, Monetary]
    """
    features = np.array(features).reshape(1, -1)
    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0][1]

    return {
        "prediction": int(prediction),
        "risk_probability": float(probability)
    }