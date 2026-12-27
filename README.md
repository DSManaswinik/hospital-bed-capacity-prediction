# Hospital Bed Capacity Prediction

A Random Forest model that estimates available hospital beds in US hospital referral regions, using bed capacity, population and COVID-19 demand projections.

## Results

Trained on 181 regions and tested on 46 (random 80/20 split, seed 42).

| Data file | R² | Mean absolute error |
|---|---|---|
| 20% infection scenario | 0.85 | 59 beds |

The average test region has about 450 available beds.

**Limitation:** some inputs, such as potentially available beds and the percentage of available beds needed, are closely related to the target. The score shows how well the model recovers bed availability from related capacity figures, not how well it forecasts future availability.

## Project structure

| Path | Purpose |
|---|---|
| `scr/data_preprocessing.py` | Cleans the data and creates the train/test split |
| `scr/train_model.py` | Trains, evaluates and saves the model |
| `scr/inference.py` | Predicts from a full set of example inputs |
| `scr/main.py` | Predicts one unseen region and shows the actual value |
| `data/` | 20% scenario data; the 40% and 60% files are in the root folder |

## How to run

```bash
pip install pandas scikit-learn joblib
```

Then run:

```bash
python scr/train_model.py
python scr/inference.py
python scr/main.py
```

Training saves the model to `models/hospital_bed_predictor.pkl`. Run it first, because the model file is not stored in the repository.
