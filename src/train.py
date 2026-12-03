
from pathlib import Path
import json
import sys
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config():
    config_path = PROJECT_ROOT / "configs" / "config.yaml"

    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)

def passes_quality_gate(roc_auc: float, threshold: float) -> bool:
    return roc_auc >= threshold

def train():
    config = load_config()

    # 1. Cargar datos
    data_path = PROJECT_ROOT / config["data"]["path"]
    df = pd.read_csv(data_path)

    target = config["data"]["target"]

    X = df.drop(columns=[target])
    y = df[target]

    # 2. Separar entrenamiento y prueba
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"],
        stratify=y,
    )

    # 3. Configurar MLflow
    mlflow_db = PROJECT_ROOT / "mlflow.db"

    mlflow.set_tracking_uri(
        f"sqlite:///{mlflow_db.as_posix()}"
    )

    mlflow.set_experiment(
        config["project"]["experiment_name"]
    )

    # 4. Configurar modelo
    model_config = config["model"]

    model = RandomForestClassifier(
        n_estimators=model_config["n_estimators"],
        max_depth=model_config["max_depth"],
        min_samples_split=model_config["min_samples_split"],
        class_weight=model_config["class_weight"],
        random_state=config["data"]["random_state"],
        n_jobs=-1,
    )

    # 5. Entrenar y evaluar
    with mlflow.start_run(run_name="random-forest-renewal"):

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_test, predictions, zero_division=0
            ),
            "roc_auc": roc_auc_score(
                y_test, probabilities
            ),
        }

        # 6. Registrar parámetros y métricas
        mlflow.log_params(model_config)
        mlflow.log_param("training_rows", len(X_train))
        mlflow.log_param("test_rows", len(X_test))
        mlflow.log_metrics(metrics)

        # 7. Quality Gate
        threshold = config["evaluation"]["minimum_roc_auc"]
        passed = passes_quality_gate(metrics["roc_auc"], threshold)
        mlflow.set_tag("quality_gate", "passed" if passed else "failed")

        # 8. Registrar el modelo solo si pasa el gate
        if passed:
            mlflow.sklearn.log_model(
                model,
                name="random-forest-renewal",
                input_example=X_train.head(3),
                registered_model_name="insurance-renewal",
                skops_trusted_types=["sklearn.tree._tree.Tree"],
            )

    (PROJECT_ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2))

    if not passed:
        print(f"Quality Gate rechazado: ROC-AUC {metrics['roc_auc']:.4f} < {threshold}")
        sys.exit(1)

    print(f"Quality Gate aprobado: ROC-AUC {metrics['roc_auc']:.4f} >= {threshold}")


if __name__ == "__main__":
    train()
