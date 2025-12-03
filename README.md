# Diabetes Prediction System

A machine learning-based web application for predicting diabetes risk using Flask and Scikit-learn.

## Overview

This project implements a Diabetes Prediction System that uses a Logistic Regression model to assess the risk of diabetes based on various health parameters. The application provides a user-friendly web interface for entering health data and receiving predictions.

## Features

- **Machine Learning Model**: Trained Logistic Regression model for diabetes prediction
- **Web Interface**: Clean, responsive Flask-based web application
- **Real-time Predictions**: Get instant risk assessment with probability scores
- **Input Validation**: Form validation for all health parameters

## Health Parameters Used

The model uses the following 8 features for prediction:

1. **Pregnancies**: Number of times pregnant
2. **Glucose**: Plasma glucose concentration (2 hours after oral glucose tolerance test)
3. **Blood Pressure**: Diastolic blood pressure (mm Hg)
4. **Skin Thickness**: Triceps skin fold thickness (mm)
5. **Insulin**: 2-Hour serum insulin (μU/mL)
6. **BMI**: Body mass index (weight in kg/(height in m)²)
7. **Diabetes Pedigree Function**: Family history score
8. **Age**: Age in years

## Installation

1. Clone the repository:
```bash
git clone https://github.com/manishragella/Major-Project.git
cd Major-Project
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Train the model:
```bash
python train_model.py
```

5. Run the application:
```bash
python app.py
```

For development with debug mode enabled:
```bash
FLASK_DEBUG=true python app.py
```

6. Open your browser and navigate to `http://localhost:5000`

## Project Structure

```
Major-Project/
├── app.py                 # Flask application
├── train_model.py         # Model training script
├── requirements.txt       # Python dependencies
├── README.md             # Project documentation
├── model/                # Trained model files
│   ├── diabetes_model.pkl
│   └── scaler.pkl
├── templates/            # HTML templates
│   ├── index.html
│   └── about.html
└── static/              # Static files (CSS)
    └── style.css
```

## Technologies Used

- **Python 3.x**: Programming language
- **Flask**: Web framework
- **Scikit-learn**: Machine learning library
- **Pandas**: Data manipulation
- **NumPy**: Numerical computing
- **Joblib**: Model serialization

## Usage

1. Enter your health parameters in the form
2. Click "Predict Diabetes Risk"
3. View the prediction result with probability score

## Disclaimer

This tool is designed for educational and informational purposes only. It should not be used as a substitute for professional medical advice, diagnosis, or treatment. Always consult with a qualified healthcare provider for medical concerns.

## License

This project is open source and available for educational purposes.