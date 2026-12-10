"""Run the UNSW-NB15 project from the repository root (notebook optional)."""
import os

# Limit native numerical-library threads before importing NumPy/SciPy.
# Conservative settings reduce memory pressure on local Windows systems.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save figures without opening blocking plot windows.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, ConfusionMatrixDisplay)
from sklearn.model_selection import GroupShuffleSplit, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

BASE = Path(__file__).resolve().parent
RAW = BASE / "data" / "raw"
RESULTS = BASE / "results"
FIGURES = BASE / "figures"
TRAIN_FILE = "UNSW_NB15_training-set.csv"
TEST_FILE = "UNSW_NB15_testing-set.csv"
FEATURES = ["dur", "spkts", "dpkts", "sbytes", "dbytes", "rate"]
CATEGORICAL = ["proto", "service", "state"]


def save_table(name, df):
    """Save full precision; show a rounded preview in the terminal."""
    df.to_csv(RESULTS / f"{name}.csv")
    print(f"\n--- {name} ---\n{df.round(4).to_string()}", flush=True)


def save_plot(name, fig=None):
    if fig is None:
        fig = plt.gcf()
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def start_database():
    """Start the existing Compose service; Docker Desktop must already run."""
    subprocess.run(["docker", "compose", "up", "-d"], cwd=BASE, check=True)
    # Test actual host connectivity (not just container status).
    from run_etl import connect_db
    from sqlalchemy import text
    engine = connect_db()
    last_error = None
    try:
        for _ in range(30):
            try:
                with engine.connect() as conn:
                    conn.execute(text("SELECT 1"))
                return
            except Exception as exc:
                last_error = exc
                time.sleep(2)
        raise RuntimeError("PostgreSQL is not reachable. Check Docker Desktop and docker compose logs postgres.") from last_error
    finally:
        engine.dispose()


def load_data(args):
    """Use the existing ETL module and verify its SQL views against the CSVs."""
    if args.csv_only:
        # Explicit fallback: no database use, not a database integration run.
        return pd.read_csv(RAW / TRAIN_FILE), pd.read_csv(RAW / TEST_FILE)

    from run_etl import connect_db, run_etl
    if not args.no_docker_start:
        start_database()
    if not args.skip_etl:
        run_etl()

    engine = connect_db()
    try:
        with engine.connect() as conn:
            train_df = pd.read_sql_query("SELECT * FROM network_training ORDER BY id", conn)
            test_df = pd.read_sql_query("SELECT * FROM network_testing ORDER BY id", conn)
    finally:
        engine.dispose()

    # Same comparison as the backup notebook. Align order before checking.
    for filename, db_df in [(TRAIN_FILE, train_df), (TEST_FILE, test_df)]:
        csv_df = pd.read_csv(RAW / filename).sort_values("id").reset_index(drop=True)
        pd.testing.assert_frame_equal(csv_df, db_df, check_dtype=False)
    print("Database records match original datasets.", flush=True)
    return train_df, test_df


def explore_data(train_df, test_df):
    print("\n=== Data quality and exploratory analysis ===", flush=True)
    print(f"Training shape: {train_df.shape}; Testing shape: {test_df.shape}")
    train_df.info()
    save_table("training_descriptive_statistics", train_df.describe())
    save_table("training_unique_values", train_df.nunique().to_frame("Unique values"))
    quality = {}
    for name, df in [("train", train_df), ("test", test_df)]:
        missing = pd.DataFrame({"Missing": df.isna().sum(),
                                "Percentage": df.isna().mean() * 100})
        save_table(f"{name}_missing_values", missing.sort_values("Missing", ascending=False))
        dup = df.drop(columns=["id"]).duplicated()
        quality[name] = {"Records": len(df), "Columns": df.shape[1],
                         "Missing values": int(df.isna().sum().sum()),
                         "Additional duplicate records": int(dup.sum()),
                         "Duplicate percentage": dup.mean() * 100}
    save_table("data_quality", pd.DataFrame(quality).T)
    duplicate_mask = train_df.drop(columns=["id"]).duplicated()
    save_table("duplicates_by_label", train_df.loc[duplicate_mask, "label"].value_counts().to_frame("Count"))
    duplicate_summary = train_df.assign(duplicate=duplicate_mask).groupby("attack_cat").agg(
        total_records=("duplicate", "size"), duplicate_count=("duplicate", "sum"),
        duplicate_percent=("duplicate", "mean"))
    duplicate_summary["duplicate_percent"] *= 100
    save_table("duplicates_by_attack", duplicate_summary.sort_values("duplicate_count", ascending=False))
    save_table("attack_label_crosstab", pd.crosstab(train_df["attack_cat"], train_df["label"]))
    for col in CATEGORICAL:
        save_table(f"training_{col}_counts", train_df[col].value_counts().to_frame("Count"))

    class_counts = train_df["label"].value_counts().sort_index()
    save_table("training_class_counts", class_counts.to_frame("Count"))
    class_counts.plot(kind="bar")
    plt.title("Distribution of Network Traffic")
    plt.xlabel("Traffic Classification")
    plt.ylabel("Number of Records")
    plt.xticks([0, 1], ["Normal", "Malicious"], rotation=0)
    save_plot("01_class_distribution")

    attack_counts = train_df.loc[train_df["label"] == 1, "attack_cat"].value_counts()
    save_table("training_attack_counts", attack_counts.to_frame("Count"))
    attack_counts.sort_values().plot(kind="barh")
    plt.title("Distribution of Attack Categories")
    plt.xlabel("Number of Records")
    plt.ylabel("Attack Category")
    save_plot("02_attack_distribution")

    save_table("feature_summary_by_label", train_df.groupby("label")[FEATURES].agg(["mean", "median", "std"]))
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for feature, ax in zip(FEATURES, axes.flatten()):
        sns.histplot(data=train_df.assign(log_feature=np.log1p(train_df[feature])),
                     x="log_feature", hue="label", stat="density", common_norm=False, bins=50, ax=ax)
        ax.set_title(f"Distribution of {feature}")
        ax.set_xlabel(f"log(1 + {feature})")
    save_plot("03_feature_distributions", fig)

    corr = train_df[FEATURES + ["label"]].corr()
    save_table("feature_correlation", corr)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Network Traffic Feature Correlation")
    save_plot("04_correlation_heatmap", fig)

    numeric_df = train_df.select_dtypes(include=np.number).drop(columns=["id"])
    label_corr = numeric_df.corr()["label"].drop("label")
    save_table("label_correlation", label_corr.sort_values(key=abs, ascending=False).to_frame("Correlation"))
    top_features = label_corr.abs().nlargest(6).index.tolist()
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for feature, ax in zip(top_features, axes.flatten()):
        sns.histplot(data=train_df, x=feature, hue="label", stat="density",
                     common_norm=False, bins=50, ax=ax)
        ax.set_title(f"Distribution of {feature}")
    save_plot("05_top_correlated_features", fig)


def evaluate_model(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred, zero_division=0),
            "Recall": recall_score(y_true, y_pred, zero_division=0),
            "F1 Score": f1_score(y_true, y_pred, zero_division=0),
            "False Positive Rate": fp / (fp + tn) if fp + tn else np.nan}


def create_models(numerical):
    lr_preprocessor = ColumnTransformer([
        ("num", StandardScaler(), numerical),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])
    rf_preprocessor = ColumnTransformer([
        ("num", "passthrough", numerical),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])
    return {"Majority Class": DummyClassifier(strategy="most_frequent"),
            "Logistic Regression": Pipeline([
                ("preprocessor", lr_preprocessor),
                ("classifier", LogisticRegression(max_iter=1000, random_state=42))]),
            "Random Forest": Pipeline([
                ("preprocessor", rf_preprocessor),
                ("classifier", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1))])}


def tune_models(models, X_train, y_train, X_val, y_val):
    """Select configurations using validation balanced accuracy only.

    The original defaults are included in the grid. Test data is never passed
    to this function. Lower FPR breaks ties, followed by candidate order.
    """
    grids = {
        "Logistic Regression": {"classifier__C": [1.0, 0.1, 10.0]},
        "Random Forest": {
            "classifier__max_depth": [None, 15, 30],
            "classifier__min_samples_leaf": [1, 5],
        },
    }
    selected, validation_metrics, default_metrics = {}, {}, {}
    selected_rows, tuning_rows = [], []
    for name, template in models.items():
        candidates = list(ParameterGrid(grids[name])) if name in grids else [{}]
        best_key, best_model, best_row, best_pred = None, None, None, None
        rows = []
        for params in candidates:
            model = clone(template).set_params(**params)
            print(f"Validation tuning: {name}: {params}", flush=True)
            model.fit(X_train, y_train)
            pred = model.predict(X_val)
            metrics = evaluate_model(y_val, pred)
            balanced = (metrics["Recall"] + 1 - metrics["False Positive Rate"]) / 2
            is_default = all(template.get_params()[k] == v for k, v in params.items())
            row = {"Model": name, "Parameters": repr(params),
                   "Default": is_default, "Balanced Accuracy": balanced, **metrics}
            rows.append(row)
            if is_default:
                default_metrics[name] = metrics
            key = (balanced, -metrics["False Positive Rate"])
            if best_key is None or key > best_key:
                best_key, best_model, best_row, best_pred = key, clone(model), row, pred
            # Only the selected configuration and predictions are needed.
            # Release fitted candidate trees before training the next candidate.
            del model
        selected[name] = best_model
        validation_metrics[name] = {k: best_row[k] for k in evaluate_model(y_val, best_pred)}
        for row in rows:
            row["Selected"] = row is best_row
        tuning_rows.extend(rows)
        selected_rows.append(best_row.copy())
        if name != "Majority Class":
            disp = ConfusionMatrixDisplay.from_predictions(y_val, best_pred, labels=[0, 1],
                         display_labels=["Normal", "Malicious"], cmap="Blues")
            disp.ax_.set_title(f"{name} — Selected validation model")
            save_plot(f"06_{name.lower().replace(' ', '_')}_validation_confusion", disp.figure_)
    tuning = pd.DataFrame(tuning_rows)
    save_table("hyperparameter_tuning", tuning)
    save_table("selected_hyperparameters", pd.DataFrame(selected_rows).set_index("Model"))
    save_table("default_validation_results", pd.DataFrame(default_metrics).T)
    return selected, pd.DataFrame(validation_metrics).T


def compare_validation_test(validation_results, test_results, y_test):
    """Quantify generalization gaps and separate prevalence from error-rate changes."""
    gap = (test_results - validation_results) * 100
    save_table("validation_to_test_change_pp", gap)
    # Counterfactual accuracy using validation conditional error rates, but
    # the official test class proportions. This is descriptive, not a new model.
    attack_fraction = (y_test == 1).mean()
    expected = (validation_results["Recall"] * attack_fraction
                + (1 - validation_results["False Positive Rate"]) * (1 - attack_fraction))
    summary = pd.DataFrame({
        "Validation accuracy": validation_results["Accuracy"],
        "Expected accuracy at test class mix": expected,
        "Observed test accuracy": test_results["Accuracy"],
        "Class mix contribution (pp)": (expected - validation_results["Accuracy"]) * 100,
        "Conditional performance contribution (pp)": (test_results["Accuracy"] - expected) * 100,
    })
    save_table("accuracy_shift_decomposition", summary)
    compare = pd.DataFrame({"Validation FPR": validation_results["False Positive Rate"],
                            "Testing FPR": test_results["False Positive Rate"]})
    ax = (compare.drop(index="Majority Class") * 100).plot(kind="bar", rot=0, figsize=(8, 5))
    ax.set_ylabel("False positive rate (%)")
    ax.set_title("Validation vs. official testing false alarms")
    ax.set_ylim(0, 100)
    save_plot("12_validation_test_fpr", ax.figure)


def compare_feature_rankings(train_df, feature_importance):
    """Compare signed Pearson correlations to final RF impurity importances.

    Pearson rank is among numerical predictors; RF rank is among all
    transformed predictors (including separate one-hot encoded categories).
    """
    numerical = train_df.select_dtypes(include=np.number).drop(columns=["id", "label"])
    corr = numerical.corrwith(train_df["label"]).rename("Pearson correlation")
    comparison = corr.to_frame()
    comparison["Absolute correlation"] = corr.abs()
    comparison["Correlation rank (numerical)"] = corr.abs().rank(ascending=False, method="min")
    rf = feature_importance.copy()
    rf["RF rank (all transformed)"] = rf["Importance"].rank(ascending=False, method="min")
    rf = rf[rf["Feature"].str.startswith("num__")].copy()
    rf["Feature"] = rf["Feature"].str.slice(5)
    comparison = comparison.join(rf.set_index("Feature")[["Importance", "RF rank (all transformed)"]])
    comparison = comparison.rename(columns={"Importance": "RF importance"}).sort_values("Correlation rank (numerical)")
    comparison.index.name = "Feature"
    save_table("correlation_vs_rf_importance", comparison)
    top = comparison.head(10).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
    top["Absolute correlation"].plot.barh(ax=axes[0])
    top["RF importance"].plot.barh(ax=axes[1])
    axes[0].set_title("Absolute Pearson correlation")
    axes[1].set_title("Random Forest impurity importance")
    axes[0].set_xlabel("Absolute correlation (0–1)")
    axes[1].set_xlabel("Importance (fraction of total)")
    fig.suptitle("Top numerical predictors by correlation")
    save_plot("13_correlation_vs_importance", fig)


def plot_metrics(results, title, filename):
    ax = results.plot(kind="bar", figsize=(12, 6), rot=0)
    ax.set_title(title)
    ax.set_ylabel("Metric Value")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=5)
    save_plot(filename, ax.figure)


def run_models(train_df, test_df):
    print("\n=== Machine learning ===", flush=True)
    X = train_df.drop(columns=["id", "attack_cat", "label"])
    y = train_df["label"]
    X_test = test_df.drop(columns=["id", "attack_cat", "label"])
    y_test = test_df["label"]
    numerical = [col for col in X.columns if col not in CATEGORICAL]
    save_table("interim_baseline", pd.DataFrame({"Majority Class": evaluate_model(y, np.full(len(y), y.mode()[0]))}).T)

    # Keep identical predictor records together in validation splits.
    groups = pd.util.hash_pandas_object(X, index=False)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, val_idx = next(splitter.split(X, y, groups=groups))
    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
    overlap = set(groups.iloc[train_idx]).intersection(groups.iloc[val_idx])
    assert not overlap, "Identical predictive feature groups span training and validation."
    if y_train.nunique() != 2 or y_val.nunique() != 2:
        raise ValueError("Training and validation must both contain normal and malicious records.")
    print(f"Unique groups: {groups.nunique()}; Train: {len(X_train)}; Validation: {len(X_val)}; Overlap: {len(overlap)}")
    split_summary = pd.DataFrame({"Original": y.value_counts(normalize=True),
                                  "Training": y_train.value_counts(normalize=True),
                                  "Validation": y_val.value_counts(normalize=True)}) * 100
    save_table("validation_split_distribution", split_summary)
    save_table("split_sizes", pd.DataFrame({"Records": [len(X), len(X_train), len(X_val), len(X_test)],
                }, index=["Original training", "Model training", "Validation", "Official testing"]))
    models = create_models(numerical)
    models, validation_results = tune_models(models, X_train, y_train, X_val, y_val)
    save_table("validation_results", validation_results)
    plot_metrics(validation_results, "Selected Model Validation Performance", "07_validation_comparison")

    # Refit validation-selected configurations on the full original training split.
    # The official test set was already examined in the original notebook;
    # it is not used in this parameter search.
    final_models, final_predictions, final_metrics = {}, {}, {}
    for name, model in models.items():
        print(f"Refitting {name} on all original training records...", flush=True)
        final_model = clone(model)
        final_model.fit(X, y)
        predictions = final_model.predict(X_test)
        final_models[name] = final_model
        final_predictions[name] = predictions
        final_metrics[name] = evaluate_model(y_test, predictions)
    test_results = pd.DataFrame(final_metrics).T
    save_table("test_results", test_results)
    plot_metrics(test_results, "Final Test Performance Comparison", "08_test_comparison")
    compare_validation_test(validation_results, test_results, y_test)

    class_comparison = pd.DataFrame({"Training": y.value_counts(normalize=True),
        "Validation": y_val.value_counts(normalize=True), "Testing": y_test.value_counts(normalize=True)}) * 100
    save_table("class_comparison", class_comparison)
    attack_distribution = pd.DataFrame({"Training": train_df["attack_cat"].value_counts(normalize=True),
        "Testing": test_df["attack_cat"].value_counts(normalize=True)}) * 100
    save_table("attack_distribution_comparison", attack_distribution)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, ax in zip(["Logistic Regression", "Random Forest"], axes):
        ConfusionMatrixDisplay.from_predictions(y_test, final_predictions[name], labels=[0, 1],
            display_labels=["Normal", "Malicious"], cmap="Blues", ax=ax)
        ax.set_title(name)
    save_plot("09_final_confusion_matrices", fig)
    confusion_results = {}
    for name, predictions in final_predictions.items():
        tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
        confusion_results[name] = {"True Negatives": tn, "False Positives": fp,
                                    "False Negatives": fn, "True Positives": tp}
    save_table("test_confusion_counts", pd.DataFrame(confusion_results).T)

    # Additional evaluation: exclude exact predictor matches across official partitions.
    test_groups = pd.util.hash_pandas_object(X_test, index=False)
    overlapping_test = test_groups.isin(groups)
    non_overlap_mask = ~overlapping_test
    save_table("test_overlap_summary", pd.DataFrame({"Records": [int(overlapping_test.sum()), int(non_overlap_mask.sum())],
        "Percentage": [overlapping_test.mean() * 100, non_overlap_mask.mean() * 100]}, index=["Overlap", "Non-overlap"]))
    overlap_by_label = pd.crosstab(y_test, overlapping_test).reindex(index=[0, 1], columns=[False, True], fill_value=0)
    overlap_by_label.columns = ["Non-overlapping", "Overlapping"]
    overlap_by_label["Overlap rate"] = overlap_by_label["Overlapping"] / overlap_by_label.sum(axis=1)
    save_table("test_overlap_by_label", overlap_by_label)
    if y_test[non_overlap_mask].nunique() == 2:
        non_overlap_results = {name: evaluate_model(y_test[non_overlap_mask], predictions[non_overlap_mask.to_numpy()])
                               for name, predictions in final_predictions.items()}
        save_table("non_overlap_results", pd.DataFrame(non_overlap_results).T)
    else:
        print("Non-overlap evaluation skipped: subset does not contain both classes.")
        save_table("non_overlap_results", pd.DataFrame(columns=test_results.columns))

    final_rf = final_models["Random Forest"]
    feature_importance = pd.DataFrame({
        "Feature": final_rf.named_steps["preprocessor"].get_feature_names_out(),
        "Importance": final_rf.named_steps["classifier"].feature_importances_}).sort_values("Importance", ascending=False)
    save_table("random_forest_feature_importance", feature_importance)
    ax = feature_importance.head(15).sort_values("Importance").plot(x="Feature", y="Importance", kind="barh", figsize=(10, 7), legend=False)
    ax.set_title("Top 15 Random Forest Feature Importances")
    ax.set_xlabel("Feature Importance")
    save_plot("10_feature_importance", ax.figure)
    compare_feature_rankings(train_df, feature_importance)

    attack_evaluation = test_df[["attack_cat", "label"]].copy()
    attack_evaluation["LR_Prediction"] = final_predictions["Logistic Regression"]
    attack_evaluation["RF_Prediction"] = final_predictions["Random Forest"]
    attack_evaluation = attack_evaluation[attack_evaluation["label"] == 1]
    attack_recall = attack_evaluation.groupby("attack_cat").agg(
        Total_Records=("label", "size"), LR_Detected=("LR_Prediction", "sum"),
        RF_Detected=("RF_Prediction", "sum"), LR_Recall=("LR_Prediction", "mean"), RF_Recall=("RF_Prediction", "mean"))
    attack_recall[["LR_Recall", "RF_Recall"]] *= 100
    for abbreviation, model_name in [("LR", "Logistic Regression"), ("RF", "Random Forest")]:
        attack_recall[f"{abbreviation}_Missed"] = attack_recall["Total_Records"] - attack_recall[f"{abbreviation}_Detected"]
        assert attack_recall[f"{abbreviation}_Missed"].sum() == confusion_results[model_name]["False Negatives"]
    save_table("attack_category_recall", attack_recall)
    ax = attack_recall[["LR_Recall", "RF_Recall"]].plot(kind="barh", figsize=(10, 6))
    ax.set_title("Recall by Attack Category")
    ax.set_xlabel("Recall (%)")
    ax.set_ylabel("Attack Category")
    ax.set_xlim(0, 105)
    ax.legend(["Logistic Regression", "Random Forest"])
    save_plot("11_attack_category_recall", ax.figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-etl", action="store_true", help="Reuse previously loaded PostgreSQL data; still verify against CSVs.")
    parser.add_argument("--no-docker-start", action="store_true", help="Use an already running database without calling Docker.")
    parser.add_argument("--csv-only", action="store_true", help="Explicit fallback: skip Docker and PostgreSQL and read original CSVs.")
    args = parser.parse_args()
    if args.csv_only and (args.skip_etl or args.no_docker_start):
        parser.error("--csv-only cannot be combined with database options")
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    print("=== Network Traffic Anomaly Detection ===", flush=True)
    print("Source: CSV only (database bypassed)" if args.csv_only else "Source: PostgreSQL", flush=True)
    train_df, test_df = load_data(args)
    explore_data(train_df, test_df)
    run_models(train_df, test_df)
    print(f"\n=== Project completed ===\nFigures: {FIGURES}\nResults: {RESULTS}", flush=True)


if __name__ == "__main__":
    main()
