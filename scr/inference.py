# src/inference.py

import joblib
import pandas as pd
import os

def load_model(model_path):
    model = joblib.load(model_path)
    print(f"Model loaded from {model_path}")
    return model

def preprocess_input(input_data):
    # input_data: dict or DataFrame with columns same as training features (X)
    # Convert to DataFrame if dict
    if isinstance(input_data, dict):
        input_df = pd.DataFrame([input_data])
    else:
        input_df = input_data

    # You may want to ensure dtypes and missing values handled
    # For simplicity, assume input_data is clean and ready
    return input_df

def predict_available_beds(model, input_df):
    predictions = model.predict(input_df)
    return predictions

if __name__ == "__main__":
    # Path to saved model
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.abspath(os.path.join(current_dir, '..', 'models', 'hospital_bed_predictor.pkl'))

    # Load model
    model = load_model(model_path)

    # Example input - **make sure keys match your model feature columns exactly**
    example_input = {
        "Total Hospital Beds": 1500,
        "Total ICU Beds": 300,
        "Potentially Available Hospital Beds*": 100,
        "Available ICU Beds": 50,
        "Potentially Available ICU Beds*": 20,
        "Adult Population": 500000,
        "Population 65+": 75000,
        "Projected Infected Individuals": 15000,
        "Projected Hospitalized Individuals": 4000,
        "Projected Individuals Needing ICU Care": 800,
        "Hospital Beds Needed, Six Months": 2000,
        "Percentage of Available Beds Needed, Six Months": 0.75,
        "Percentage of Potentially Available Beds Needed, Six Months": 0.65,
        "Percentage of Total Beds Needed, Six Months": 0.70,
        "Hospital Beds Needed, Twelve Months": 1800,
        "Percentage of Available Beds Needed, Twelve Months": 0.68,
        "Percentage of Potentially Available Beds Needed, Twelve Months": 0.60,
        "Percentage of Total Beds Needed, Twelve Months": 0.64,
        "Hospital Beds Needed, Eighteen Months": 1700,
        "Percentage of Available Beds Needed, Eighteen Months": 0.65,
        "Percentage of Potentially Available Beds Needed, Eighteen Months": 0.58,
        "Percentage of Total Beds Needed, Eighteen Months": 0.62,
        "ICU Beds Needed, Six Months": 300,
        "Percentage of Available ICU Beds Needed, Six Months": 0.6,
        "Percentage of Potentially Available ICU Beds Needed, Six Months": 0.55,
        "Percentage of Total ICU Beds Needed, Six Months": 0.58,
        "ICU Beds Needed, Twelve Months": 280,
        "Percentage of Available ICU Beds Needed, Twelve Months": 0.57,
        "Percentage of Potentially Available ICU Beds Needed, Twelve Months": 0.53,
        "Percentage of Total ICU Beds Needed, Twelve Months": 0.55,
        "ICU Beds Needed, Eighteen Months": 260,
        "Percentage of Available ICU Beds Needed, Eighteen Months": 0.54,
        "Percentage of Potentially Available ICU Beds Needed, Eighteen Months": 0.5,
        "Percentage of Total ICU Beds Needed, Eighteen Months": 0.52,
    }

    # Preprocess input
    input_df = preprocess_input(example_input)

    # Predict
    prediction = predict_available_beds(model, input_df)

    print(f"Predicted Available Hospital Beds: {prediction[0]:.2f}")
