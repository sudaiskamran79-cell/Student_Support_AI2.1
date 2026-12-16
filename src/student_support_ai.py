from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PASS_MARK = 10
RANDOM_STATE = 42


def resolve_project_root() -> Path:
    cwd = Path.cwd().resolve()
    if (cwd / "data" / "raw").exists():
        return cwd
    if (cwd.parent / "data" / "raw").exists():
        return cwd.parent
    return cwd


def load_student_data(csv_path: Path, sep: str = ";") -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at '{path}'.")
    if path.stat().st_size == 0:
        raise ValueError(f"Dataset file '{path}' is empty.")
    df = pd.read_csv(path, sep=sep)
    if df.shape[1] <= 1:
        raise ValueError(f"Unexpected column count ({df.shape[1]}) in '{path}'. Check sep='{sep}'.")
    required_cols = {"G1", "G2", "G3", "absences", "failures", "studytime"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise KeyError(f"Missing required columns in '{path}': {sorted(missing_cols)}")
    return df


def create_risk_target(df: pd.DataFrame, pass_mark: int = PASS_MARK) -> pd.DataFrame:
    if not (0 <= pass_mark <= 20):
        raise ValueError(f"pass_mark must be between 0 and 20; got {pass_mark}.")
    if "G3" not in df.columns:
        raise KeyError("Column 'G3' is required to construct target variable 'at_risk'.")
    out = df.copy()
    out["at_risk"] = (out["G3"] < pass_mark).astype(int)
    return out


def audit_dataset(df: pd.DataFrame, name: str) -> dict:
    counts = df["at_risk"].value_counts().to_dict()
    props = df["at_risk"].value_counts(normalize=True).round(4).to_dict()
    return {
        "dataset": name,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "not_at_risk_0": int(counts.get(0, 0)),
        "at_risk_1": int(counts.get(1, 0)),
        "not_at_risk_pct": round(props.get(0, 0.0) * 100, 2),
        "at_risk_pct": round(props.get(1, 0.0) * 100, 2),
    }


def generate_eda_plots(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    df["at_risk"].value_counts().sort_index().plot(
        kind="bar", ax=axes[0, 0], color=["#2b6cb0", "#c53030"]
    )
    axes[0, 0].set_title("1. Target Class Distribution (Math)")
    axes[0, 0].set_xticklabels(["Not At Risk (0)", "At Risk (1)"], rotation=0)
    axes[0, 0].set_ylabel("Number of Students")

    axes[0, 1].hist(df["G3"], bins=15, color="#3182ce", edgecolor="white")
    axes[0, 1].axvline(PASS_MARK, color="#c53030", linestyle="--", label=f"Pass Mark ({PASS_MARK})")
    axes[0, 1].set_title("2. Final Grade (G3) Distribution")
    axes[0, 1].set_xlabel("Final Grade G3 (0-20)")
    axes[0, 1].set_ylabel("Number of Students")
    axes[0, 1].legend()

    df.boxplot(column="absences", by="at_risk", ax=axes[1, 0])
    axes[1, 0].set_title("3. School Absences by Risk Status")
    axes[1, 0].set_xlabel("Risk Status (0 = Not At Risk, 1 = At Risk)")
    axes[1, 0].set_ylabel("Number of Absences")

    ct = pd.crosstab(df["failures"], df["at_risk"])
    ct.plot(kind="bar", stacked=True, ax=axes[1, 1], color=["#2b6cb0", "#c53030"])
    axes[1, 1].set_title("4. Past Class Failures vs. Risk Status")
    axes[1, 1].set_xlabel("Number of Past Failures")
    axes[1, 1].set_ylabel("Number of Students")
    axes[1, 1].legend(["Not At Risk (0)", "At Risk (1)"])

    plt.suptitle("")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close(fig)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    cat_cols = X.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipeline, num_cols),
        ("cat", categorical_pipeline, cat_cols),
    ])


def run_experiment(
    df: pd.DataFrame,
    experiment_name: str,
    feature_cols: list[str],
    estimator,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> tuple[dict, np.ndarray, np.ndarray, Pipeline]:
    if df.empty:
        raise ValueError("Cannot run experiment on an empty DataFrame.")
    if "G3" in feature_cols or "at_risk" in feature_cols:
        raise ValueError("Target leakage detected: 'G3' and 'at_risk' must not be in feature_cols.")

    X = df[feature_cols]
    y = df["at_risk"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    pipeline = Pipeline([
        ("preprocessor", build_preprocessor(X_train)),
        ("classifier", estimator),
    ])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "experiment": experiment_name,
        "n_features": len(feature_cols),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 3),
        "precision_1": round(float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)), 3),
        "recall_1": round(float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)), 3),
        "f1_1": round(float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)), 3),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }
    return metrics, y_test.to_numpy(), y_pred, pipeline


def save_confusion_matrices(cm_records: list[tuple[str, np.ndarray, np.ndarray]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(cm_records), figsize=(5 * len(cm_records), 4))
    if len(cm_records) == 1:
        axes = [axes]

    for ax, (title, y_true, y_pred) in zip(axes, cm_records):
        disp = ConfusionMatrixDisplay(
            confusion_matrix(y_true, y_pred),
            display_labels=["Not At Risk (0)", "At Risk (1)"],
        )
        disp.plot(ax=ax, colorbar=False)
        ax.set_title(title)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close(fig)


def run_all_experiments(mat_df: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[str, np.ndarray, np.ndarray]]]:
    all_features = [c for c in mat_df.columns if c not in ["G3", "at_risk"]]
    early_features = [c for c in mat_df.columns if c not in ["G1", "G2", "G3", "at_risk"]]

    experiments = [
        ("Exp 1: LogReg Baseline (with G1, G2)", all_features, LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ("Exp 2: RandomForest (with G1, G2)", all_features, RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, class_weight="balanced")),
        ("Exp 3: RandomForest Early (no G1, G2)", early_features, RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, class_weight="balanced")),
    ]

    results = []
    cm_records = []
    for name, cols, clf in experiments:
        metrics, y_true, y_pred, _ = run_experiment(mat_df, name, cols, clf)
        results.append(metrics)
        cm_records.append((name, y_true, y_pred))

    return pd.DataFrame(results), cm_records


def main() -> int:
    root = resolve_project_root()
    mat_path = root / "data" / "raw" / "student-mat.csv"
    por_path = root / "data" / "raw" / "student-por.csv"
    reports_dir = root / "reports" / "figures"

    mat_df = create_risk_target(load_student_data(mat_path))
    por_df = create_risk_target(load_student_data(por_path))

    audits = [
        audit_dataset(mat_df, "student-mat.csv (Math)"),
        audit_dataset(por_df, "student-por.csv (Portuguese)"),
    ]
    print("=== DATASET AUDIT SUMMARY ===")
    print(pd.DataFrame(audits).to_string(index=False))

    generate_eda_plots(mat_df, reports_dir / "eda_four_plots.png")
    results_df, cm_records = run_all_experiments(mat_df)
    save_confusion_matrices(cm_records, reports_dir / "confusion_matrices.png")

    print("\n=== EXPERIMENT RESULTS (MATH DATASET) ===")
    print(results_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
