import pandas as pd
from sklearn.model_selection import train_test_split


def load_and_preprocess(path):
    df = pd.read_csv(path)
    print("Columns in dataset:", df.columns.tolist())

    # Target column
    target_column = 'Available Hospital Beds'

    # Drop categorical or non-numeric columns if any
    if 'HRR' in df.columns:
        df = df.drop(['HRR'], axis=1)

    # Clean columns: remove commas and percent signs from string/object columns
    for col in df.columns:
        if df[col].dtype == object:
            # Remove commas and percent signs
            df[col] = df[col].str.replace(',', '').str.replace('%', '')

    # Convert all columns except target to numeric, coercing errors to NaN
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Print data types after conversion
    print("Data types after conversion:\n", df.dtypes)

    # Check how many NaNs in target column
    nans_target = df[target_column].isna().sum()
    print(f"Number of NaNs in target column '{target_column}': {nans_target} out of {len(df)} rows")

    # Drop rows only where target is NaN (since model needs target)
    df = df.dropna(subset=[target_column])

    print(f"Rows remaining after dropping NaNs in target: {len(df)}")

    # For features, fill remaining NaNs with column mean
    df = df.fillna(df.mean())

    # Split features and target
    X = df.drop(target_column, axis=1)
    y = df[target_column]

    return train_test_split(X, y, test_size=0.2, random_state=42)
