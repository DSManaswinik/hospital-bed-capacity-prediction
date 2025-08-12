# src/main.py

import joblib
import pandas as pd
import os

if __name__ == "__main__":
    # Load saved model
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models', 'hospital_bed_predictor.pkl')
    model = joblib.load(model_path)

    # Prepare sample input (adjust features based on your dataset's columns)
    new_data = pd.DataFrame({
        "Total Hospital Beds": [1000],
        "Total ICU Beds": [150],
        "Available Hospital Beds": [800],          # Usually not included for prediction; remove if target
        "Potentially Available Hospital Beds*": [50],
        "Available ICU Beds": [100],
        "Potentially Available ICU Beds*": [20],
        "Adult Population": [500000],
        "Population 65+": [70000],
        "Projected Infected Individuals": [2000],
        "Projected Hospitalized Individuals": [500],
        "Projected Individuals Needing ICU Care": [120],
        "Hospital Beds Needed, Six Months": [600],
        "Percentage of Available Beds Needed, Six Months": [0.75],
        "Percentage of Potentially Available Beds Needed, Six Months": [0.1],
        "Percentage of Total Beds Needed, Six Months": [0.85],
        # Add all columns except target (drop 'Available Hospital Beds' if that is your target)
    })

    # Drop target column if present
    if 'Available Hospital Beds' in new_data.columns:
        new_data = new_data.drop(columns=['Available Hospital Beds'])

    prediction = model.predict(new_data)
    print(f"Predicted Available Hospital Beds: {prediction[0]:.2f}")
