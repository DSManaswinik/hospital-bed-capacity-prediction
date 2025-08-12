# Hospital Bed Capacity Prediction

## Project Goal
Predict the availability of hospital beds using healthcare and COVID-19 scenario data to help optimize hospital resource management.

## Dataset
- **Source:** [Hospital Bed Capacity and COVID-19 dataset](https://some-link-or-description)
- Includes hospital bed capacity across 306 U.S. hospital markets, infection projections, and population demographics.

## Project Structure
- `src/train_model.py` — Train the Random Forest regression model.
- `src/data_preprocessing.py` — Data cleaning and preprocessing utilities.
- `src/inference.py` — Load saved model and predict bed availability on new data.
- `data/` — Raw dataset CSV file.
- `models/` — Saved trained models.

## How to Run

### Training
```bash
python src/train_model.py
