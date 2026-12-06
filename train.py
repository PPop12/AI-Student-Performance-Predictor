from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO

import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "dataset"
MODEL_DIR = ROOT / "model"
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

DATA_URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
CSV_PATH = DATA_DIR / "student-mat.csv"

def get_dataset():
    if not CSV_PATH.exists():
        print("Downloading the UCI Student Performance dataset...")

        with urlopen(DATA_URL, timeout=30) as response:
            archive_bytes = response.read()

        with ZipFile(BytesIO(archive_bytes)) as outer_zip:

            nested_zip_name = next(
                name for name in outer_zip.namelist()
                if name.lower().endswith("student.zip")
            )

            nested_data = outer_zip.read(nested_zip_name)

            with ZipFile(BytesIO(nested_data)) as inner_zip:

                csv_name = next(
                    name for name in inner_zip.namelist()
                    if name.lower().endswith("student-mat.csv")
                )

                CSV_PATH.write_bytes(inner_zip.read(csv_name))

    return pd.read_csv(CSV_PATH, sep=";")


def main():
    df = get_dataset()

    # We deliberately use a small, explainable set of input features.
    features = [
        "age", "sex", "studytime", "failures", "absences",
        "schoolsup", "famsup", "internet", "G1", "G2"
    ]
    target = "G3"

    X = df[features]
    y = df[target]

    categorical = ["sex", "schoolsup", "famsup", "internet"]
    numeric = [column for column in features if column not in categorical]

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("numeric", "passthrough", numeric),
        ]
    )

    model = Pipeline(steps=[
        ("preprocessing", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=250, random_state=42
        )),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    joblib.dump(model, MODEL_DIR / "student_performance_model.pkl")
    print(f"Training rows: {len(X_train)}")
    print(f"Testing rows: {len(X_test)}")
    print(f"Mean Absolute Error (MAE): {mae:.2f} grade points")
    print(f"R-squared (R²): {r2:.2f}")
    print("Saved model to model/student_performance_model.pkl")

if __name__ == "__main__":
    main()
