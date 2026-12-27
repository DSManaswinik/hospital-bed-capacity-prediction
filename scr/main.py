"""Predict available beds for one region the model did not train on."""
import os

import joblib

from data_preprocessing import load_and_preprocess

if __name__ == "__main__":
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
    model = joblib.load(os.path.join(base, 'models', 'hospital_bed_predictor.pkl'))

    # Take a real row from the test split, so every feature the model needs is present
    _, X_test, _, y_test = load_and_preprocess(
        os.path.join(base, 'data', 'HRR Scorecard_ 20 _ 40 _ 60 - 20 Population.csv'))
    prediction = model.predict(X_test.iloc[[0]])[0]

    print(f"Predicted Available Hospital Beds: {prediction:.2f}")
    print(f"Actual Available Hospital Beds: {y_test.iloc[0]:.2f}")
