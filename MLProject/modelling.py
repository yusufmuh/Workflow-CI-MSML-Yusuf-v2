"""
modelling.py - MLflow Project entry point dengan manual logging.

Digunakan untuk Workflow CI (Kriteria 3).
Dataset: Adult Income - memprediksi pendapatan > $50K.

Author: Muhammad Yusuf
"""

import argparse
import json
import os

import dagshub
import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--max_depth", type=int, default=25)
    return parser.parse_args()


def main():
    args = parse_args()

    dagshub.init(
        repo_owner="yusufmuh",
        repo_name="proyek-akhir-msml-adult-income",
        mlflow=True,
    )

    data_path = os.path.join(os.path.dirname(__file__), "train_pca.csv")
    data = pd.read_csv(data_path)

    X_train, X_test, y_train, y_test = train_test_split(
        data.drop("income", axis=1),
        data["income"],
        test_size=0.2,
        random_state=42,
        stratify=data["income"],
    )

    input_example = X_train.iloc[:5]

    with mlflow.start_run(run_name="CI_RandomForest_Manual"):
        mlflow.log_param("n_estimators", args.n_estimators)
        mlflow.log_param("max_depth", args.max_depth)
        mlflow.log_param("model_type", "RandomForestClassifier")
        mlflow.log_param("dataset", "Adult Income (Census)")

        model = RandomForestClassifier(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average="weighted")
        recall = recall_score(y_test, y_pred, average="weighted")
        f1 = f1_score(y_test, y_pred, average="weighted")

        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("precision_weighted", precision)
        mlflow.log_metric("recall_weighted", recall)
        mlflow.log_metric("f1_weighted", f1)

        artifact_dir = os.path.join(os.path.dirname(__file__), "artifacts")
        os.makedirs(artifact_dir, exist_ok=True)

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm, display_labels=["<=50K", ">50K"]
        )
        fig, ax = plt.subplots(figsize=(8, 6))
        disp.plot(ax=ax, cmap="Blues")
        cm_path = os.path.join(artifact_dir, "training_confusion_matrix.png")
        plt.savefig(cm_path, dpi=150, bbox_inches="tight")
        plt.close()
        mlflow.log_artifact(cm_path)

        # Estimator HTML
        report = classification_report(y_test, y_pred, output_dict=True)
        html_path = os.path.join(artifact_dir, "estimator.html")
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(
                f"<html><body>"
                f"<h2>Classification Report - Adult Income</h2>"
                f"<pre>{json.dumps(report, indent=2)}</pre>"
                f"</body></html>"
            )
        mlflow.log_artifact(html_path)

        # Metric JSON
        json_path = os.path.join(artifact_dir, "metric_info.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "accuracy": acc,
                    "precision_weighted": precision,
                    "recall_weighted": recall,
                    "f1_weighted": f1,
                },
                f,
                indent=2,
            )
        mlflow.log_artifact(json_path)

        # Model
        model_path = os.path.join(artifact_dir, "model.pkl")
        joblib.dump(model, model_path)
        mlflow.log_artifact(model_path)

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            input_example=input_example,
        )

        print(f"Training selesai. Accuracy: {acc:.4f}")


if __name__ == "__main__":
    main()
