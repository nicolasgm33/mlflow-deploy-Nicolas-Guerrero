import os
import sys
import traceback

import mlflow
import mlflow.sklearn
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from mlflow.models import infer_signature


def main():
    print(f"--- Debug: Initial CWD: {os.getcwd()} ---")

    os.makedirs("mlruns", exist_ok=True)
    os.makedirs("Results", exist_ok=True)

    tracking_uri = "file://" + os.path.abspath("mlruns")
    mlflow.set_tracking_uri(tracking_uri)

    github_run_id = os.environ.get("GITHUB_RUN_ID", "local")
    experiment_name = "CI-CD-MLflow-Pipeline-" + github_run_id
    mlflow.set_experiment(experiment_name)

    print(f"--- Tracking URI: {tracking_uri} ---")
    print(f"--- Experimento MLflow: {experiment_name} ---")

    try:
        # Dataset externo: Pima Indians Diabetes
        # No se usa sklearn.datasets, cumpliendo con la rúbrica.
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

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y,
        )

        model = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=1000)),
            ]
        )

        with mlflow.start_run() as run:
            run_id = run.info.run_id

            model.fit(X_train, y_train)

            preds = model.predict(X_test)
            accuracy = accuracy_score(y_test, preds)

            mlflow.log_param("dataset", "Pima Indians Diabetes externo")
            mlflow.log_param("dataset_url", url)
            mlflow.log_param("model_type", "LogisticRegression")
            mlflow.log_param("test_size", 0.2)
            mlflow.log_metric("accuracy", accuracy)

            with open("Results/metrics.txt", "w", encoding="utf-8") as f:
                f.write(f"Accuracy: {accuracy:.4f}\n\n")
                f.write("Classification Report:\n")
                f.write(classification_report(y_test, preds))

            mlflow.log_artifact("Results/metrics.txt")

            fig, ax = plt.subplots(figsize=(6, 5))
            ConfusionMatrixDisplay.from_predictions(y_test, preds, ax=ax)
            plt.title("Confusion Matrix - Diabetes Classifier")
            plt.tight_layout()
            plt.savefig("Results/model_results.png")
            plt.close()

            mlflow.log_artifact("Results/model_results.png")

            input_example = X_test.head(5)
            signature = infer_signature(input_example, model.predict(input_example))

            mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path="model",
                signature=signature,
                input_example=input_example,
            )

            model_uri = f"runs:/{run_id}/model"

            with open("Results/latest_model_uri.txt", "w", encoding="utf-8") as f:
                f.write(model_uri)

            with open("Results/latest_run_id.txt", "w", encoding="utf-8") as f:
                f.write(run_id)

            mlflow.log_artifact("Results/latest_model_uri.txt")
            mlflow.log_artifact("Results/latest_run_id.txt")

            print("Modelo entrenado y registrado correctamente en MLflow.")
            print(f"Accuracy: {accuracy:.4f}")
            print(f"Run ID: {run_id}")
            print(f"Model URI: {model_uri}")

    except Exception:
        print("--- ERROR durante el entrenamiento ---")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()