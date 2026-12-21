"""Predictive modelling.

Question: can the physiological features of one exam tell us whether the
student did well on that exam?

Target: 1 = grade above the median grade ("high"), 0 = grade below ("low").
Models (Lecture 8): Logistic Regression (with StandardScaler in a Pipeline)
and a small Decision Tree. As a baseline we always predict the most common
class.

Evaluation (Lecture 9): every student has 3 exams, so the 3 rows of one
student must stay together. We use leave-one-student-out: each of the 10
students is the test set once and the other 9 students are the training set.
The median that defines "high" and the scaling are computed from the training
students only. Metrics: confusion matrix, accuracy, sensitivity, specificity
and ROC-AUC.

Comparison with the paper: Kasap & Kurt (2025) report R^2 = 0.78 for a
regression tree that was scored on the same data it was trained on. We fit
the same kind of tree and score it both on its training data and on
held-out students, next to a baseline that guesses the average grade of the
other students.

Run from the repository root:
    python src/model.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             r2_score, roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree

import features as ft

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"

# "paper": the three averages the paper uses. "extended": plus our extra features (RQ 3).
FEATURE_SETS = {
    "paper": ft.PAPER_FEATURES,
    "extended": ft.PAPER_FEATURES + ft.EXTENDED_FEATURES,
}


def load_feature_table():
    """Read results/features.csv, or build it with features.py if it is missing."""
    path = RESULTS_DIR / "features.csv"
    if path.exists():
        return pd.read_csv(path)
    return ft.build_feature_table(verbose=False)


def make_models():
    return {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000)),
        ]),
        "decision_tree": DecisionTreeClassifier(max_depth=3, random_state=42),
    }


def leave_one_student_out(df, features):
    """Return one row per test exam and model, with the true label and the predicted probability."""
    rows = []
    for student in df["Student_ID"].unique():
        train = df[df["Student_ID"] != student]
        test = df[df["Student_ID"] == student]

        # "high" grade = at or above the median of the TRAINING students only
        threshold = train["Grade_pct"].median()
        y_train = (train["Grade_pct"] >= threshold).astype(int)
        y_test = (test["Grade_pct"] >= threshold).astype(int)

        for name, model in make_models().items():
            model.fit(train[features], y_train)
            probability = model.predict_proba(test[features])[:, 1]
            for session, true, prob in zip(test["Exam_Session"], y_test, probability):
                rows.append({"student": student, "session": session, "model": name,
                             "true_label": true, "probability": prob,
                             "predicted_label": int(prob >= 0.5)})
    return pd.DataFrame(rows)


def evaluate(predictions):
    """Confusion matrix counts and metrics for each model, over all 30 test exams."""
    rows = []
    for name, p in predictions.groupby("model", sort=False):
        tn, fp, fn, tp = confusion_matrix(p["true_label"], p["predicted_label"], labels=[0, 1]).ravel()
        rows.append({
            "model": name,
            "accuracy": accuracy_score(p["true_label"], p["predicted_label"]),
            "sensitivity": tp / (tp + fn),
            "specificity": tn / (tn + fp),
            "roc_auc": roc_auc_score(p["true_label"], p["probability"]),
            "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        })
    return pd.DataFrame(rows)


def paper_tree_r2(df, features):
    """R^2 of a paper-style regression tree on its training data vs. on held-out students."""
    def make_tree():
        # Grown deep (only 2 rows per leaf required), like a tree fitted to match the paper's R^2.
        return DecisionTreeRegressor(min_samples_leaf=2, random_state=42)

    y = df["Grade_pct"]
    tree = make_tree().fit(df[features], y)
    r2_training = r2_score(y, tree.predict(df[features]))

    predicted = pd.Series(index=df.index, dtype=float)
    for student in df["Student_ID"].unique():
        train = df[df["Student_ID"] != student]
        test = df[df["Student_ID"] == student]
        predicted[test.index] = make_tree().fit(train[features], train["Grade_pct"]).predict(test[features])
    r2_held_out = r2_score(y, predicted)

    # Baseline: predict each held-out student's grade as the average of the other 9 students.
    # On training data this would be R^2 = 0 by definition; on held-out students it is
    # slightly below 0, so a useful model has to beat this number, not 0.
    mean_prediction = pd.Series(index=df.index, dtype=float)
    for student in df["Student_ID"].unique():
        test = df["Student_ID"] == student
        mean_prediction[test] = df.loc[~test, "Grade_pct"].mean()
    r2_baseline = r2_score(y, mean_prediction)

    return pd.DataFrame({
        "evaluated_on": ["training data (as in the paper)", "held-out students",
                         "held-out students, baseline (mean grade of the other 9 students)"],
        "r2": [r2_training, r2_held_out, r2_baseline],
    })


def save_figures(df, predictions, features, name):
    """Confusion matrices, ROC curves, and a decision tree fitted on all data (for reading only)."""
    models = list(predictions["model"].unique())

    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 4))
    for ax, model in zip(axes, models):
        p = predictions[predictions["model"] == model]
        ConfusionMatrixDisplay.from_predictions(p["true_label"], p["predicted_label"],
                                                display_labels=["low", "high"], ax=ax, colorbar=False)
        ax.set_title(model)
    fig.suptitle(f"Leave-one-student-out confusion matrices ({name} features)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"model_confusion_matrix_{name}.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    for model in models:
        p = predictions[predictions["model"] == model]
        fpr, tpr, _ = roc_curve(p["true_label"], p["probability"])
        ax.plot(fpr, tpr, label=f"{model} (AUC = {roc_auc_score(p['true_label'], p['probability']):.2f})")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title(f"ROC curve, leave-one-student-out ({name} features)")
    ax.legend(fontsize=8)
    fig.savefig(FIGURES_DIR / f"model_roc_{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    y_all = (df["Grade_pct"] >= df["Grade_pct"].median()).astype(int)
    tree = DecisionTreeClassifier(max_depth=3, random_state=42).fit(df[features], y_all)
    fig, ax = plt.subplots(figsize=(12, 6))
    plot_tree(tree, feature_names=features, class_names=["low", "high"], filled=True, ax=ax)
    ax.set_title(f"Decision tree fitted on all 30 exams, for reading only ({name} features)")
    fig.savefig(FIGURES_DIR / f"model_tree_{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_all(df):
    """Run the whole modelling step for both feature sets and save results and figures."""
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)
    out = {}
    for name, features in FEATURE_SETS.items():
        predictions = leave_one_student_out(df, features)
        metrics = evaluate(predictions)
        r2 = paper_tree_r2(df, features)

        predictions.to_csv(RESULTS_DIR / f"model_predictions_{name}.csv", index=False)
        metrics.to_csv(RESULTS_DIR / f"model_metrics_{name}.csv", index=False)
        r2.to_csv(RESULTS_DIR / f"model_paper_tree_r2_{name}.csv", index=False)
        save_figures(df, predictions, features, name)
        out[name] = {"predictions": predictions, "metrics": metrics, "paper_tree_r2": r2}
    return out


if __name__ == "__main__":
    data = load_feature_table()
    results = run_all(data)
    for name, r in results.items():
        print(f"\n=== {name} features ===")
        print(r["metrics"].round(2).to_string(index=False))
        print(r["paper_tree_r2"].round(2).to_string(index=False))
