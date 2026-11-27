"""
Student Early-Risk Prediction Pipeline
Course: Programming for Artificial Intelligence (CUSIT)
Author: Solo Project (Coordinator Approved)
Description:
    End-to-end, reproducible ML pipeline to identify students at risk of failing
    (G3 < 10) using the UCI Student Performance dataset. Includes dataset audit,
    EDA plot generation, preprocessing without data leakage, baseline vs. improved
    model experimentation, confusion matrix export, and built-in edge-case tests.
"""

from pathlib import Path
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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

warnings.filterwarnings("ignore", category=UserWarning)

PASS_MARK = 10
RANDOM_STATE = 42


def load_student_dataset(filepath: Path, sep: str = ";") -> pd.DataFrame:
    """Load a student CSV file with input validation and clear error messages."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Ensure student-mat.csv is placed in data/raw/."
        )
    df = pd.read_csv(path, sep=sep)
    if df.empty:
        raise ValueError(f"Loaded dataset from '{path}' is empty (0 rows).")
    if "G3" not in df.columns:
        raise KeyError(
            f"Expected target grade column 'G3' not found in '{path}'. Check CSV separator '{sep}'."
        )
    return df


def create_target(df: pd.DataFrame, pass_mark: int = PASS_MARK, target_col: str = "at_risk") -> pd.DataFrame:
    """Create binary target: 1 if G3 < pass_mark (at risk), else 0 (not at risk)."""
    if not (0 <= pass_mark <= 20):
        raise ValueError(f"pass_mark must be between 0 and 20, got {pass_mark}.")
    if "G3" not in df.columns:
        raise KeyError("Column 'G3' is required to compute the binary risk target.")
    out = df.copy()
    out[target_col] = (out["G3"] < pass_mark).astype(int)
    return out


def audit_dataset(df: pd.DataFrame, target_col: str = "at_risk") -> dict:
    """Compute dataset quality and class balance statistics."""
    counts = df[target_col].value_counts().to_dict()
    props = df[target_col].value_counts(normalize=True).round(3).to_dict()
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "target_counts": counts,
        "target_proportions": props,
    }


def generate_eda_plots(df: pd.DataFrame, output_dir: Path, target_col: str = "at_risk") -> Path:
    """Generate and save 4 required EDA plots with clear titles and axis labels."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # 1. Class Balance Bar Chart
    df[target_col].value_counts().sort_index().plot(
        kind="bar", ax=axes[0, 0], color=["#1e3a5f", "#b91c1c"]
    )
    axes[0, 0].set_title("1. Target Class Balance (0 = Not At Risk, 1 = At Risk)")
    axes[0, 0].set_xlabel("Risk Class")
    axes[0, 0].set_ylabel("Number of Students")
    axes[0, 0].tick_params(axis="x", rotation=0)

    # 2. Final Grade (G3) Histogram
    axes[0, 1].hist(df["G3"], bins=15, color="#2563eb", edgecolor="white")
    axes[0, 1].axvline(PASS_MARK, color="#b91c1c", linestyle="--", label="Pass Threshold (10)")
    axes[0, 1].set_title("2. Final Grade (G3) Distribution")
    axes[0, 1].set_xlabel("Final Grade G3 (0–20 Scale)")
    axes[0, 1].set_ylabel("Number of Students")
    axes[0, 1].legend()

    # 3. Absences Boxplot by Risk Class
    df.boxplot(column="absences", by=target_col, ax=axes[1, 0])
    axes[1, 0].set_title("3. School Absences by Risk Class")
    axes[1, 0].set_xlabel("Risk Class (0 = Not At Risk, 1 = At Risk)")
    axes[1, 0].set_ylabel("Number of Absences")

    # 4. Past Failures vs. Risk Class
    ct = pd.crosstab(df["failures"], df[target_col])
    ct.plot(kind="bar", stacked=True, ax=axes[1, 1], color=["#1e3a5f", "#b91c1c"])
    axes[1, 1].set_title("4. Past Class Failures vs. Risk Class")
    axes[1, 1].set_xlabel("Number of Past Failures")
    axes[1, 1].set_ylabel("Number of Students")
    axes[1, 1].tick_params(axis="x", rotation=0)

    plt.suptitle("")
    plt.tight_layout()
    save_path = output_dir / "eda_four_plots.png"
    plt.savefig(save_path, dpi=200)
    plt.close(fig)
    return save_path


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Create leak-free preprocessing for numeric and categorical columns."""
    cat_cols = X.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", num_pipeline, num_cols),
        ("cat", cat_pipeline, cat_cols),
    ])


def evaluate_experiment(
    df: pd.DataFrame,
    exp_name: str,
    feature_cols: list[str],
    classifier,
    target_col: str = "at_risk",
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
):
    """Fit a scikit-learn pipeline on stratified train split and evaluate on unseen test split."""
    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    model_pipeline = Pipeline([
        ("preprocessor", build_preprocessor(X_train)),
        ("classifier", classifier),
    ])
    model_pipeline.fit(X_train, y_train)
    preds = model_pipeline.predict(X_test)

    cm = confusion_matrix(y_test, preds)
    tn, fp, fn, tp = cm.ravel()

    summary = {
        "experiment": exp_name,
        "n_features": len(feature_cols),
        "accuracy": round(float(accuracy_score(y_test, preds)), 3),
        "precision_1": round(float(precision_score(y_test, preds, pos_label=1, zero_division=0)), 3),
        "recall_1": round(float(recall_score(y_test, preds, pos_label=1, zero_division=0)), 3),
        "f1_1": round(float(f1_score(y_test, preds, pos_label=1, zero_division=0)), 3),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }
    return summary, y_test, preds, model_pipeline


def run_edge_case_tests(df: pd.DataFrame) -> list[str]:
    """
    Execute 4 automated edge-case and reliability checks required by Milestone 7:
    1. Missing file exception handling
    2. Invalid pass_mark threshold handling
    3. Missing values (NaN) imputation resilience
    4. Unseen categorical value resilience at prediction time
    """
    logs = []

    # Edge Case 1: Missing file raises FileNotFoundError cleanly
    try:
        load_student_dataset(Path("data/raw/non_existent_file.csv"))
        raise AssertionError("Expected FileNotFoundError was not raised.")
    except FileNotFoundError:
        logs.append("[PASS] Edge Case 1: Missing CSV path raises descriptive FileNotFoundError.")

    # Edge Case 2: Out-of-bounds pass_mark raises ValueError
    try:
        create_target(df, pass_mark=25)
        raise AssertionError("Expected ValueError for invalid pass_mark was not raised.")
    except ValueError:
        logs.append("[PASS] Edge Case 2: Invalid pass_mark (>20) raises ValueError.")

    # Edge Case 3: Pipeline handles injected NaNs in numeric and categorical columns
    features = [c for c in df.columns if c not in ["G3", "at_risk"]]
    _, _, _, fitted_pipe = evaluate_experiment(
        df, "EdgeCheck", features, LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    )
    sample_nan = df[features].iloc[:3].copy()
    sample_nan.loc[sample_nan.index[0], "absences"] = np.nan
    sample_nan.loc[sample_nan.index[1], "Mjob"] = np.nan
    preds_nan = fitted_pipe.predict(sample_nan)
    assert len(preds_nan) == 3, "Prediction failed on rows containing NaN values."
    logs.append("[PASS] Edge Case 3: Imputer cleanly handles missing numeric & categorical values.")

    # Edge Case 4: Pipeline handles unseen category labels during inference
    sample_unseen = df[features].iloc[:2].copy()
    sample_unseen.loc[sample_unseen.index[0], "Mjob"] = "unseen_occupation_xyz"
    preds_unseen = fitted_pipe.predict(sample_unseen)
    assert len(preds_unseen) == 2, "Prediction failed on unseen category label."
    logs.append("[PASS] Edge Case 4: OneHotEncoder(handle_unknown='ignore') handles unseen categories.")

    return logs


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    raw_dir = project_root / "data" / "raw"
    outputs_dir = project_root / "reports" / "figures"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    mat_df = create_target(load_student_dataset(raw_dir / "student-mat.csv"))
    por_df = create_target(load_student_dataset(raw_dir / "student-por.csv"))

    print("=== DATASET AUDIT ===")
    print("Math (student-mat.csv):", audit_dataset(mat_df))
    print("Portuguese (student-por.csv):", audit_dataset(por_df))

    eda_path = generate_eda_plots(mat_df, outputs_dir)
    print(f"\nSaved 4 EDA plots to: {eda_path}")

    all_features = [c for c in mat_df.columns if c not in ["G3", "at_risk"]]
    early_features = [c for c in mat_df.columns if c not in ["G1", "G2", "G3", "at_risk"]]

    experiments = [
        (
            "Exp 1: LogReg Baseline (with G1, G2)",
            all_features,
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        ),
        (
            "Exp 2: Random Forest (with G1, G2)",
            all_features,
            RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, class_weight="balanced"),
        ),
        (
            "Exp 3: Random Forest Early (no G1, G2)",
            early_features,
            RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, class_weight="balanced"),
        ),
    ]

    results = []
    cm_plots = []
    for name, cols, clf in experiments:
        summary, y_test, preds, _ = evaluate_experiment(mat_df, name, cols, clf)
        results.append(summary)
        cm_plots.append((name, y_test, preds))

    results_df = pd.DataFrame(results)
    print("\n=== MODEL EXPERIMENT COMPARISON (MATH TEST SET) ===")
    print(results_df.to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (title, y_t, y_p) in zip(axes, cm_plots):
        ConfusionMatrixDisplay(
            confusion_matrix(y_t, y_p), display_labels=["Not At Risk (0)", "At Risk (1)"]
        ).plot(ax=ax, colorbar=False)
        ax.set_title(title)
    plt.tight_layout()
    cm_path = outputs_dir / "confusion_matrices.png"
    plt.savefig(cm_path, dpi=200)
    plt.close(fig)
    print(f"Saved confusion matrices to: {cm_path}")

    print("\n=== EDGE-CASE & RELIABILITY TESTS ===")
    for log_line in run_edge_case_tests(mat_df):
        print(log_line)


if __name__ == "__main__":
    main()