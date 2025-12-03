"""
Diabetes Prediction Flask Application.

This application uses a machine learning model to predict
the likelihood of diabetes based on health parameters.
"""

from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load the trained model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "diabetes_model.pkl")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "model", "scaler.pkl")


def load_model():
    """Load the trained model and scaler."""
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        return model, scaler
    return None, None


@app.route("/")
def home():
    """Render the home page with the input form."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """Handle prediction requests."""
    try:
        # Get input values from the form
        pregnancies = float(request.form.get("pregnancies", 0))
        glucose = float(request.form.get("glucose", 0))
        blood_pressure = float(request.form.get("blood_pressure", 0))
        skin_thickness = float(request.form.get("skin_thickness", 0))
        insulin = float(request.form.get("insulin", 0))
        bmi = float(request.form.get("bmi", 0))
        diabetes_pedigree = float(request.form.get("diabetes_pedigree", 0))
        age = float(request.form.get("age", 0))

        # Create feature array
        features = np.array(
            [
                [
                    pregnancies,
                    glucose,
                    blood_pressure,
                    skin_thickness,
                    insulin,
                    bmi,
                    diabetes_pedigree,
                    age,
                ]
            ]
        )

        # Load model and scaler
        model, scaler = load_model()

        if model is None or scaler is None:
            return render_template(
                "index.html",
                prediction_text="Error: Model not found. Please train the model first.",
            )

        # Scale features and make prediction
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)
        probability = model.predict_proba(features_scaled)

        if prediction[0] == 1:
            result = f"Positive - High risk of diabetes (Confidence: {probability[0][1]*100:.2f}%)"
        else:
            result = f"Negative - Low risk of diabetes (Confidence: {probability[0][0]*100:.2f}%)"

        return render_template("index.html", prediction_text=result)

    except ValueError as e:
        return render_template(
            "index.html", prediction_text=f"Error: Invalid input values - {str(e)}"
        )
    except Exception as e:
        return render_template(
            "index.html", prediction_text=f"Error: An unexpected error occurred - {str(e)}"
        )


@app.route("/about")
def about():
    """Render the about page."""
    return render_template("about.html")


if __name__ == "__main__":
    # Note: Set debug=False in production environments
    # Use environment variable to control debug mode
    import os
    debug_mode = os.environ.get("FLASK_DEBUG", "False").lower() == "true"
    app.run(debug=debug_mode)
