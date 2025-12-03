"""
Diabetes Prediction Model Training Script.

This script trains a machine learning model using the Pima Indians Diabetes Dataset
and saves the trained model and scaler for use in the Flask application.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib


def load_or_create_dataset():
    """Load dataset or create sample data for demonstration."""
    # Pima Indians Diabetes Dataset features:
    # Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI,
    # DiabetesPedigreeFunction, Age, Outcome

    # Sample dataset for demonstration (based on Pima Indians Diabetes Dataset)
    np.random.seed(42)
    n_samples = 768

    # Generate realistic synthetic data
    data = {
        "Pregnancies": np.random.randint(0, 17, n_samples),
        "Glucose": np.random.normal(120, 30, n_samples).clip(0, 200),
        "BloodPressure": np.random.normal(70, 20, n_samples).clip(0, 122),
        "SkinThickness": np.random.normal(20, 15, n_samples).clip(0, 99),
        "Insulin": np.random.normal(80, 115, n_samples).clip(0, 846),
        "BMI": np.random.normal(32, 7, n_samples).clip(0, 67),
        "DiabetesPedigreeFunction": np.random.exponential(0.5, n_samples).clip(
            0.078, 2.42
        ),
        "Age": np.random.randint(21, 81, n_samples),
    }

    # Create outcome based on feature values (simplified logic)
    df = pd.DataFrame(data)

    # Create target variable based on risk factors
    risk_score = (
        (df["Glucose"] > 140).astype(int)
        + (df["BMI"] > 35).astype(int)
        + (df["Age"] > 45).astype(int)
        + (df["Pregnancies"] > 6).astype(int)
        + (df["DiabetesPedigreeFunction"] > 0.5).astype(int)
    )
    df["Outcome"] = (risk_score >= 2).astype(int)

    # Add some randomness to make it more realistic
    noise_idx = np.random.choice(
        df.index, size=int(n_samples * 0.1), replace=False
    )
    df.loc[noise_idx, "Outcome"] = 1 - df.loc[noise_idx, "Outcome"]

    return df


def train_model():
    """Train the diabetes prediction model."""
    print("Loading dataset...")
    df = load_or_create_dataset()

    print(f"Dataset shape: {df.shape}")
    print(f"Target distribution:\n{df['Outcome'].value_counts()}")

    # Prepare features and target
    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\nTraining set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train model
    print("\nTraining Logistic Regression model...")
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train_scaled, y_train)

    # Evaluate model
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Save model and scaler
    model_dir = os.path.join(os.path.dirname(__file__), "model")
    os.makedirs(model_dir, exist_ok=True)

    model_path = os.path.join(model_dir, "diabetes_model.pkl")
    scaler_path = os.path.join(model_dir, "scaler.pkl")

    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)

    print(f"\nModel saved to: {model_path}")
    print(f"Scaler saved to: {scaler_path}")

    return model, scaler


if __name__ == "__main__":
    train_model()
