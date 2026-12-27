# src/train_model.py

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
from data_preprocessing import load_and_preprocess
import os

if __name__ == "__main__":
    # Dataset path relative to this file, so it works on any machine
    data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data',
                             'HRR Scorecard_ 20 _ 40 _ 60 - 20 Population.csv')

    # Load and preprocess data
    X_train, X_test, y_train, y_test = load_and_preprocess(data_path)

    # Initialize and train model
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    # Predict on test set
    y_pred = model.predict(X_test)

    # Evaluate model
    print(f"Mean Absolute Error: {mean_absolute_error(y_test, y_pred):.2f}")
    print(f"R^2 Score: {r2_score(y_test, y_pred):.2f}")

    # Save the trained model to ../models folder relative to this file
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.abspath(os.path.join(current_dir, '..', 'models'))
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, 'hospital_bed_predictor.pkl')

    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")
