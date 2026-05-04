import os
import sys

import mlflow
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


def main():
    os.makedirs("mlruns", exist_ok=True)
    os.makedirs("Results", exist_ok=True)

    tracking_uri = "file://" + os.path.abspath("mlruns")
    mlflow.set_tracking_uri(tracking_uri)

    if not os.path.exists("Results/latest_model_uri.txt"):
        print("No se encontró Results/latest_model_uri.txt. Primero ejecuta make train.")
        sys.exit(1)

    with open("Results/latest_model_uri.txt", "r", encoding="utf-8") as f:
        model_uri = f.read().strip()

    print(f"Cargando modelo desde: {model_uri}")

    model = mlflow.pyfunc.load_model(model_uri)

    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"

    columns = [
        "pregnancies",
        "glucose",
        "blood_pressure",
        "skin_thickness",
        "insulin",
        "bmi",
        "diabetes_pedigree",
        "age",
        "outcome",
    ]

    df = pd.read_csv(url, names=columns)

    X = df.drop(columns=["outcome"])
    y = df["outcome"]

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    preds = model.predict(X_test)
    accuracy = accuracy_score(y_test, preds)

    print(f"Accuracy de validación: {accuracy:.4f}")

    threshold = 0.70

    if accuracy < threshold:
        print(f"Validación fallida. Accuracy menor a {threshold}")
        sys.exit(1)

    print("Validación exitosa. El modelo cumple el umbral mínimo.")


if __name__ == "__main__":
    main()