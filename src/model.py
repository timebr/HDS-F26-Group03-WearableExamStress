"""Predictive modelling and evaluation (Person D).

Investigates whether the physiological features built by Person C
(`src/features.py`) can predict a student's exam performance, using the same
30 student-exam feature table (10 students x 3 exams).

Two tasks, both evaluated with Leave-One-Student-Out (LOSO) cross-validation
so a model is never evaluated on a student it was partly trained on:

* Classification: is the student's performance on this exam "high" or "low"
  relative to the training students (median split on `Grade_pct`, i.e. the
  grade as a percentage of the maximum, computed from the training fold only)?
  Because that threshold is recomputed in every fold, it is not one universal
  cutoff -- the numeric value shifts slightly from fold to fold (77.0-78.5 in
  this dataset), and "high"/"low" are defined relative to each fold's own
  training data, not to a single fixed grade line. See _classification_target.
  The reference paper (Kasap & Kurt, 2025) does not use a classification
  target at all -- it only reports a regression tree on the continuous grade
  -- so this binary target is our own extension, not a reproduction.
* Regression: predict the continuous `Grade_pct`, as in the paper's
  regression tree (reported R^2 = 0.78, RMSE = 10.27, evaluated on the
  training data itself, not held out). We evaluate with LOSO instead, which
  is a harder, more honest test and not directly comparable to that number.

All models are deliberately simple (logistic/linear regression, decision
trees, and dummy / session-mean baselines) given only 27-30 observations from
10 students. The regression tree mirrors the paper's model: it is fit once
in-sample (as the paper reports it) and once under LOSO, so the gap between
the two numbers is shown directly instead of only argued (see
paper_tree_insample_vs_loso). All preprocessing that depends on the data -- missing-value
imputation, feature scaling, and the classification threshold -- is fit on
the training fold only, inside the LOSO loop, so no information from a held-
out student leaks into its own prediction.

Two feature sets (from `src/features.py`) are evaluated separately:
  "paper"    PAPER_FEATURES (eda_mean, hr_mean, temp_mean) -- what the paper
             itself uses, so this is the closest we get to its setup.
  "extended" PAPER_FEATURES + EXTENDED_FEATURES (RQ 3) -- richer features,
             more prone to overfitting with only 27 training rows, treated as
             exploratory.
HRV_FEATURES are left out of both: they are missing for 12 of the 30 exams
(see features.py), and dropping those exams would make an already tiny
dataset smaller still.

Run from the repository root to write results/ and figures/ outputs:
    python src/model.py
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.exceptions import ConvergenceWarning, UndefinedMetricWarning
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree

import features as ft

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"

GROUP_COL = "Student_ID"
SESSION_COL = "Exam_Session"
GRADE_COL = "Grade_pct"  # grade as % of the maximum, comparable across Midterm/Final

# Feature sets, built from the groups Person C already defined in features.py
# so the list of columns is never duplicated here.
FEATURE_SETS = {
    "paper": list(ft.PAPER_FEATURES),
    "extended": list(ft.PAPER_FEATURES) + list(ft.EXTENDED_FEATURES),
}

RANDOM_STATE = 42
CLASSIFICATION_QUANTILE = 0.5  # median split on the training fold's Grade_pct


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_feature_table(path=None, rebuild=False):
    """Load Person C's feature table, building it if results/features.csv is missing.

    results/features.csv is not tracked by git, so it can silently fall behind
    src/features.py. A warning is raised when the cached file is older than
    features.py; pass rebuild=True to always rebuild it from the raw data.

    Validates that the loaded table has every column this module currently needs
    (the extended feature set plus the grade column). A cached results/features.csv
    left over from an older version of src/features.py could otherwise be missing a
    column and fail with a confusing KeyError deep inside _prepare_features -- or,
    worse, silently run if the stale and current columns happen to overlap.
    """
    path = Path(path) if path else RESULTS_DIR / "features.csv"
    features_src = Path(ft.__file__).resolve()
    if path.exists() and not rebuild:
        if path.stat().st_mtime < features_src.stat().st_mtime:
            warnings.warn(
                f"{path} is older than {features_src.name}; it may be stale. Rerun "
                "`python src/features.py` (or call load_feature_table(rebuild=True)) "
                "to regenerate it.",
                stacklevel=2,
            )
        df = pd.read_csv(path)
    else:
        df = ft.build_feature_table(verbose=False)

    required = set(FEATURE_SETS["extended"]) | {GRADE_COL}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(
            f"{path} is missing required feature column(s): {missing}. "
            "The cached feature table is likely outdated relative to the current "
            "src/features.py. Regenerate it by running `python src/features.py` "
            "from the repository root, then rerun this script."
        )

    df[GROUP_COL] = df[GROUP_COL].astype(str)
    df[SESSION_COL] = df[SESSION_COL].astype(str)
    return df


def loso_folds(df, group_col=GROUP_COL):
    """Yield (held_out_student, train_df, test_df) for every student in df.

    Every row of the held-out student goes to the test fold; every row of
    every other student goes to the training fold. Sorted by student number
    only so output is stable across runs, not for any statistical reason.
    """
    students = sorted(df[group_col].unique(), key=lambda s: int(str(s).lstrip("S")))
    for student in students:
        test_mask = df[group_col] == student
        yield student, df.loc[~test_mask].copy(), df.loc[test_mask].copy()


def assert_no_loso_leakage(df, group_col=GROUP_COL, feature_cols=None):
    """Sanity checks on the LOSO design.

    1. Fold split: no student is on both sides of a fold, and every row is
       tested exactly once across the folds.
    2. Train-only fitting: changing the held-out student's grades and features
       must not change the classification threshold or the fitted scaling of
       the training data. This catches a future edit that fits preprocessing
       on train + test by mistake, which check 1 alone cannot see.
    """
    tested = []
    for student, train_df, test_df in loso_folds(df, group_col):
        assert student not in set(train_df[group_col]), (
            f"LOSO leakage: {student} present in its own training fold"
        )
        assert set(test_df[group_col]) == {student}, (
            f"LOSO leakage: test fold for {student} contains other students"
        )
        tested.extend(test_df.index)
    assert sorted(tested) == sorted(df.index), "LOSO folds do not test every row exactly once"

    feature_cols = feature_cols or FEATURE_SETS["paper"]
    _, train_df, test_df = next(loso_folds(df, group_col))
    perturbed = test_df.copy()
    perturbed[GRADE_COL] = perturbed[GRADE_COL] + 1000.0
    perturbed[feature_cols] = perturbed[feature_cols] * 50.0 + 1000.0
    _, _, thr_a = _classification_target(train_df, test_df)
    _, _, thr_b = _classification_target(train_df, perturbed)
    assert thr_a == thr_b, "LOSO leakage: classification threshold depends on the test student"
    Xa, _ = _prepare_features(train_df, test_df, feature_cols)
    Xb, _ = _prepare_features(train_df, perturbed, feature_cols)
    assert np.allclose(Xa, Xb), "LOSO leakage: feature scaling depends on the test student"
    return True


def _prepare_features(train_df, test_df, feature_cols):
    """Impute (train median) and scale (train mean/std) features. Train-only fit."""
    X_train = train_df[feature_cols].astype(float)
    X_test = test_df[feature_cols].astype(float)
    medians = X_train.median()  # no-op for paper/extended sets today (no missing values),
    X_train = X_train.fillna(medians)  # but required so a future feature with gaps is still
    X_test = X_test.fillna(medians)  # imputed from training data only, not from the test student.
    scaler = StandardScaler().fit(X_train)
    return scaler.transform(X_train), scaler.transform(X_test)


def _classification_target(train_df, test_df, grade_col=GRADE_COL, quantile=CLASSIFICATION_QUANTILE):
    """Binary target: Grade_pct >= median of the TRAINING fold's Grade_pct.

    The threshold is recomputed in every fold from the 27 training rows only,
    so the held-out student's own grades never influence where the cut falls
    (this is what "determined exclusively from training data" means here).

    Because it is recomputed per fold, the numeric cutoff itself varies
    slightly across folds (77.0-78.5 across the 10 students in this dataset)
    -- there is no single universal threshold. "High" and "low" performance
    are defined relative to each fold's own training data, not to one fixed
    grade line applied to the whole dataset.
    """
    threshold = float(train_df[grade_col].quantile(quantile))
    y_train = (train_df[grade_col] >= threshold).astype(int).to_numpy()
    y_test = (test_df[grade_col] >= threshold).astype(int).to_numpy()
    return y_train, y_test, threshold


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def classification_metrics(y_true, y_pred, y_prob=None):
    """Accuracy, balanced accuracy, precision/recall/F1, confusion counts, ROC-AUC.

    ROC-AUC is set to NaN (not silently 0 or 1) whenever it is undefined: no
    probability scores, or the labels contain only one class. That is common
    in a single LOSO fold (3 test rows from one student can easily be all
    "high" or all "low"); see the pooled AUC below for the valid alternative.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    # zero_division=0 already gives the right numeric answer for a fold with only one
    # class; the UserWarning/UndefinedMetricWarning sklearn still raises on top of that
    # (plus "single label" warnings from confusion_matrix) are expected here -- 3-row
    # folds routinely lack one class -- and would otherwise flood the output.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UndefinedMetricWarning)
        warnings.simplefilter("ignore", UserWarning)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        out = {
            "accuracy": accuracy_score(y_true, y_pred),
            "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
            "roc_auc": np.nan,
        }
    if y_prob is not None:
        y_prob = np.asarray(y_prob, dtype=float)
        if len(np.unique(y_true)) == 2 and not np.any(np.isnan(y_prob)):
            out["roc_auc"] = roc_auc_score(y_true, y_prob)
    return out


def regression_metrics(y_true, y_pred):
    """MAE, RMSE and R^2. R^2 is NaN when y_true has no variance (undefined, not 0)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = r2_score(y_true, y_pred) if np.var(y_true) > 0 else np.nan
    return {"mae": mae, "rmse": rmse, "r2": r2}


# ---------------------------------------------------------------------------
# Classification: LOSO evaluation
# ---------------------------------------------------------------------------

def _classification_models():
    return {
        "dummy": DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE),
        "logreg": LogisticRegression(max_iter=300, random_state=RANDOM_STATE),
        "tree": DecisionTreeClassifier(max_depth=3, min_samples_leaf=3, random_state=RANDOM_STATE),
    }


def run_classification_loso(df, feature_cols, grade_col=GRADE_COL, quantile=CLASSIFICATION_QUANTILE):
    """LOSO-evaluate the classification models. Returns fold-level and pooled results.

    "Pooled" metrics are computed from the 30 out-of-fold predictions gathered
    across all 10 folds, not averaged fold metrics. This is the metric to
    trust for ROC-AUC in particular, since a single fold (one student, 3
    exams) often does not contain both classes and so has an undefined
    fold-level AUC.

    Note that the classification threshold (see _classification_target) is
    recomputed per fold, so these pooled metrics combine predictions judged
    against slightly different per-fold cutoffs, not one single global
    cutoff. That is the correct way to avoid leakage, but it means "high
    performer" is relative to each held-out student's own training fold, not
    an absolute grade line applied uniformly across all 30 rows.
    """
    fold_rows = []
    pooled_preds = {name: {"y_true": [], "y_pred": [], "y_prob": [], "student": []}
                     for name in _classification_models()}
    thresholds = {}

    for student, train_df, test_df in loso_folds(df):
        X_train, X_test = _prepare_features(train_df, test_df, feature_cols)
        y_train, y_test, threshold = _classification_target(train_df, test_df, grade_col, quantile)
        thresholds[student] = threshold

        for name, model in _classification_models().items():
            if len(np.unique(y_train)) < 2:
                # Would happen only with a pathological training split; record and
                # move on rather than silently dropping the fold or fabricating a fit.
                fold_rows.append({"student": student, "model": name, "n_test": len(y_test),
                                   "status": "skipped: single-class training fold",
                                   "threshold": threshold})
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

            pooled_preds[name]["y_true"].extend(y_test.tolist())
            pooled_preds[name]["y_pred"].extend(y_pred.tolist())
            pooled_preds[name]["y_prob"].extend(y_prob.tolist() if y_prob is not None else [np.nan] * len(y_test))
            pooled_preds[name]["student"].extend([student] * len(y_test))

            m = classification_metrics(y_test, y_pred, y_prob)
            fold_rows.append({"student": student, "model": name, "n_test": len(y_test),
                               "status": "ok", "threshold": threshold, **m})

    fold_table = pd.DataFrame(fold_rows)
    pooled_rows = {}
    for name, p in pooled_preds.items():
        if not p["y_true"]:
            continue
        pooled_rows[name] = classification_metrics(p["y_true"], p["y_pred"], p["y_prob"])
        pooled_rows[name]["n_predictions"] = len(p["y_true"])
    pooled_table = pd.DataFrame(pooled_rows).T
    return {"fold": fold_table, "pooled": pooled_table, "thresholds": thresholds,
            "predictions": pooled_preds}


# ---------------------------------------------------------------------------
# Regression: LOSO evaluation
# ---------------------------------------------------------------------------

# Regression tree analogous to the paper's rpart tree. Grown with only a minimum
# leaf size (no depth limit), because that is the setting that reproduces the
# paper's in-sample R^2 of about 0.78 on our paper feature set; see
# paper_tree_insample_vs_loso.
PAPER_TREE_PARAMS = {"min_samples_leaf": 2, "random_state": RANDOM_STATE}


def _regression_models():
    return {
        "dummy": DummyRegressor(strategy="mean"),
        "linreg": LinearRegression(),
        "tree": DecisionTreeRegressor(**PAPER_TREE_PARAMS),
    }


# Baseline that ignores physiology entirely and predicts the training students'
# mean grade for the same exam session. Any physiological model has to beat it
# to show signal beyond "which exam was it".
SESSION_BASELINE = "session_mean"


def run_regression_loso(df, feature_cols, grade_col=GRADE_COL):
    """LOSO-evaluate the regression models. Returns fold-level and pooled results.

    Fold-level R^2 is reported for completeness but is noisy with only 3
    points per fold; the pooled R^2 (over all 30 out-of-fold predictions) is
    the more trustworthy summary and is what should be compared, loosely and
    not as a reproduction, to the paper's in-sample R^2 = 0.78.

    Note that even the mean-only dummy gets a negative pooled R^2 under LOSO:
    leaving out a high-scoring student lowers the training mean (and vice
    versa), so its predictions always lean away from the held-out student.
    That is expected, and why the baselines are the benchmark, not R^2 = 0.
    """
    fold_rows = []
    pooled_preds = {name: {"y_true": [], "y_pred": [], "student": []}
                     for name in [*_regression_models(), SESSION_BASELINE]}

    for student, train_df, test_df in loso_folds(df):
        X_train, X_test = _prepare_features(train_df, test_df, feature_cols)
        y_train = train_df[grade_col].to_numpy(dtype=float)
        y_test = test_df[grade_col].to_numpy(dtype=float)

        for name, model in _regression_models().items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            pooled_preds[name]["y_true"].extend(y_test.tolist())
            pooled_preds[name]["y_pred"].extend(y_pred.tolist())
            pooled_preds[name]["student"].extend([student] * len(y_test))
            m = regression_metrics(y_test, y_pred)
            fold_rows.append({"student": student, "model": name, "n_test": len(y_test), **m})

        session_means = train_df.groupby(SESSION_COL)[grade_col].mean()
        y_pred = test_df[SESSION_COL].map(session_means).fillna(train_df[grade_col].mean()).to_numpy(dtype=float)
        pooled_preds[SESSION_BASELINE]["y_true"].extend(y_test.tolist())
        pooled_preds[SESSION_BASELINE]["y_pred"].extend(y_pred.tolist())
        pooled_preds[SESSION_BASELINE]["student"].extend([student] * len(y_test))
        m = regression_metrics(y_test, y_pred)
        fold_rows.append({"student": student, "model": SESSION_BASELINE, "n_test": len(y_test), **m})

    fold_table = pd.DataFrame(fold_rows)
    pooled_rows = {name: {**regression_metrics(p["y_true"], p["y_pred"]), "n_predictions": len(p["y_true"])}
                   for name, p in pooled_preds.items()}
    pooled_table = pd.DataFrame(pooled_rows).T
    return {"fold": fold_table, "pooled": pooled_table, "predictions": pooled_preds}


def paper_tree_insample_vs_loso(df, feature_cols, grade_col=GRADE_COL, loso_result=None):
    """Fit the paper-style regression tree in-sample (as the paper reports it)
    and compare with its LOSO performance on the same data.

    The in-sample row is what Kasap & Kurt (2025) report (R^2 = 0.78, RMSE =
    10.27): the tree is scored on the same 30 rows it was fit on. The LOSO row
    scores the same kind of tree only on students it never saw. The gap between
    the two is the overfitting that an in-sample evaluation hides.
    """
    X = df[feature_cols].astype(float)
    X = X.fillna(X.median())
    y = df[grade_col].to_numpy(dtype=float)
    tree = DecisionTreeRegressor(**PAPER_TREE_PARAMS).fit(X, y)
    insample = regression_metrics(y, tree.predict(X))
    if loso_result is None:
        loso_result = run_regression_loso(df, feature_cols, grade_col)
    loso = loso_result["pooled"].loc["tree", ["mae", "rmse", "r2"]].to_dict()
    return pd.DataFrame([
        {"evaluation": "in-sample (as in the paper)", **insample, "n_leaves": tree.get_n_leaves()},
        {"evaluation": "LOSO (held-out students)", **loso, "n_leaves": np.nan},
    ])


# ---------------------------------------------------------------------------
# Permutation test (student-block permutation, respects LOSO grouping)
# ---------------------------------------------------------------------------

def _permute_target_by_student(df, grade_col, mapping, group_col=GROUP_COL, session_col=SESSION_COL):
    """Reassign grade_col values between students, matched by Exam_Session.

    Row (student, session) gets the grade_col value that `mapping[student]`
    got in that same session. Features (and hence the LOSO grouping) are
    untouched -- only the student <-> grade pairing is shuffled, and a
    student's own three exams keep moving together as a block. This is what
    makes the permutation respect the repeated-measures design: observations
    from the same student are never split apart, and session-level effects
    (e.g. the final being generally different from the midterms) are kept
    intact because grades are only swapped within the same session.
    """
    lookup = df[[group_col, session_col, grade_col]].rename(columns={group_col: "_source"})
    out = df.drop(columns=[grade_col]).copy()
    out["_source"] = out[group_col].map(mapping)
    out = out.merge(lookup, on=["_source", session_col], how="left").drop(columns="_source")
    return out


def permutation_test(df, feature_cols, task, model_name, statistic, grade_col=GRADE_COL,
                      n_permutations=300, seed=42):
    """Student-block permutation test for the full LOSO pipeline.

    Null hypothesis: there is no association between a student's
    physiological feature profile and that particular student's exam
    performance -- i.e. the pairing between a student's features and their
    grades is exchangeable with any other student's. Under the null, the
    LOSO performance statistic obtained with the real pairing should look
    like one obtained with a random pairing.

    What is permuted: the mapping from student identity to that student's
    three grades (see _permute_target_by_student), not individual rows. This
    keeps each student's three exams together, which a row-level shuffle of
    all 30 observations would not -- a row-level shuffle would implicitly
    treat the 30 rows as 30 independent observations, which they are not
    (3 come from each of only 10 students). The full LOSO pipeline (including
    threshold determination and scaling) is re-run from scratch on every
    permuted dataset, so the permutation null is held to the same no-leakage
    standard as the real result.

    task: "classification" or "regression". statistic: a key into the
    "pooled" results table for that task's model_name, e.g. "balanced_accuracy"
    or "r2" (both are "higher is better", so the p-value below is one-sided).

    Returns observed statistic, the null distribution (list), and a one-sided
    p-value = (1 + #{null >= observed}) / (n_permutations + 1), the standard
    permutation-test correction that avoids a p-value of exactly 0.

    Limitation: with only 10 students there are 10! ~ 3.6 million possible
    label permutations, of which only n_permutations are sampled, and the
    smallest possible p-value is 1/(n_permutations + 1). With this much
    sampling variability from so few students, the test has limited power
    and should be read as indicative, not as a precise p-value.
    """
    rng = np.random.default_rng(seed)
    students = sorted(df[GROUP_COL].unique(), key=lambda s: int(str(s).lstrip("S")))
    n = len(students)
    runner = run_classification_loso if task == "classification" else run_regression_loso

    def _stat(data):
        result = runner(data, feature_cols, grade_col) if task == "regression" \
            else runner(data, feature_cols, grade_col, CLASSIFICATION_QUANTILE)
        pooled = result["pooled"]
        if model_name not in pooled.index:
            return np.nan
        return float(pooled.loc[model_name, statistic])

    observed = _stat(df)

    # Draws are uniform over all 10! orderings, identity included: that is what
    # makes (1 + #{null >= observed}) / (n + 1) a valid p-value.
    null_stats = []
    for _ in range(n_permutations):
        perm = rng.permutation(n)
        mapping = {students[i]: students[perm[i]] for i in range(n)}
        permuted_df = _permute_target_by_student(df, grade_col, mapping)
        null_stats.append(_stat(permuted_df))

    null_stats = np.array(null_stats, dtype=float)
    valid = null_stats[~np.isnan(null_stats)]
    p_value = (1 + np.sum(valid >= observed)) / (len(valid) + 1) if len(valid) else np.nan
    return {"observed": observed, "null": null_stats.tolist(), "p_value": p_value,
            "n_permutations": n_permutations, "n_valid_permutations": int(len(valid)),
            "task": task, "model": model_name, "statistic": statistic}


# ---------------------------------------------------------------------------
# Interpretation (fit once on all 30 rows; descriptive only, not evaluation)
# ---------------------------------------------------------------------------

def fit_interpretation_models(df, feature_cols, grade_col=GRADE_COL, quantile=CLASSIFICATION_QUANTILE):
    """Fit logistic regression, a shallow tree and linear regression on ALL 30 rows.

    These fits are for interpretation only (coefficients, tree structure,
    feature importances) -- they are not held-out, were never evaluated by
    LOSO, and must not be read as evidence of predictive accuracy (see
    run_classification_loso / run_regression_loso for that). Coefficients and
    importances describe association in this particular sample, not causal
    effects.
    """
    X = df[feature_cols].astype(float)
    medians = X.median()
    X = X.fillna(medians)
    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)

    threshold = float(df[grade_col].quantile(quantile))
    y_cls = (df[grade_col] >= threshold).astype(int)
    y_reg = df[grade_col].astype(float)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        logreg = LogisticRegression(max_iter=300, random_state=RANDOM_STATE).fit(X_scaled, y_cls)
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=3, random_state=RANDOM_STATE).fit(X_scaled, y_cls)
    linreg = LinearRegression().fit(X_scaled, y_reg)

    coef_table = pd.DataFrame({
        "feature": feature_cols,
        "logreg_coef_standardized": logreg.coef_[0],
        "linreg_coef_standardized": linreg.coef_,
        "tree_importance": tree.feature_importances_,
    })
    return {"logreg": logreg, "tree": tree, "linreg": linreg, "scaler": scaler,
            "threshold": threshold, "coef_table": coef_table, "feature_cols": feature_cols}


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _save_tree_plot(tree, feature_cols, out_path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(11, 6))
        plot_tree(tree, feature_names=feature_cols, class_names=["low", "high"],
                  filled=True, rounded=True, fontsize=8, ax=ax)
        ax.set_title("Decision tree (fit on all 30 rows, for interpretation only)")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return True
    except Exception as e:
        print(f"Could not save tree plot ({e})")
        return False


def _save_roc_plot(predictions, out_path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import RocCurveDisplay

        fig, ax = plt.subplots(figsize=(5.5, 5))
        any_curve = False
        for name, p in predictions.items():
            y_true = np.asarray(p["y_true"])
            y_prob = np.asarray(p["y_prob"], dtype=float)
            if len(np.unique(y_true)) == 2 and not np.any(np.isnan(y_prob)):
                RocCurveDisplay.from_predictions(y_true, y_prob, name=name, ax=ax)
                any_curve = True
        if not any_curve:
            plt.close(fig)
            return False
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="chance")
        ax.set_title("Pooled out-of-fold ROC curve (LOSO)")
        ax.legend(fontsize=8)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return True
    except Exception as e:
        print(f"Could not save ROC plot ({e})")
        return False


def _save_confusion_matrix_plot(predictions, out_path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay

        names = list(predictions.keys())
        fig, axes = plt.subplots(1, len(names), figsize=(4 * len(names), 4))
        axes = np.atleast_1d(axes)
        for ax, name in zip(axes, names):
            p = predictions[name]
            cm = confusion_matrix(p["y_true"], p["y_pred"], labels=[0, 1])
            ConfusionMatrixDisplay(cm, display_labels=["low", "high"]).plot(ax=ax, colorbar=False)
            ax.set_title(name)
        fig.suptitle("Pooled out-of-fold confusion matrix (LOSO)")
        fig.tight_layout()
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return True
    except Exception as e:
        print(f"Could not save confusion matrix plot ({e})")
        return False


def _save_permutation_plot(perm_result, out_path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(perm_result["null"], bins=30, color="#9aa0a6", edgecolor="white")
        ax.axvline(perm_result["observed"], color="#eb6834", lw=2,
                    label=f"observed = {perm_result['observed']:.3f}")
        ax.set_xlabel(f"{perm_result['statistic']} ({perm_result['model']}, {perm_result['task']})")
        ax.set_ylabel("Permutations")
        ax.set_title(f"Permutation null distribution (p = {perm_result['p_value']:.3f})")
        ax.legend()
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return True
    except Exception as e:
        print(f"Could not save permutation plot ({e})")
        return False


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_full_analysis(df, feature_set_name, n_permutations=300, seed=42,
                       results_dir=RESULTS_DIR, figures_dir=FIGURES_DIR, verbose=True):
    """Run classification + regression LOSO evaluation, interpretation, and the
    permutation test for one feature set, and save all artifacts.
    """
    def log(msg):
        if verbose:
            print(msg)

    feature_cols = FEATURE_SETS[feature_set_name]
    results_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)
    suffix = feature_set_name

    assert_no_loso_leakage(df, feature_cols=feature_cols)

    log(f"[{suffix}] classification LOSO ({len(feature_cols)} features: {feature_cols})")
    cls = run_classification_loso(df, feature_cols)
    cls["fold"].to_csv(results_dir / f"model_classification_fold_{suffix}.csv", index=False)
    cls["pooled"].to_csv(results_dir / f"model_classification_pooled_{suffix}.csv")

    log(f"[{suffix}] regression LOSO")
    reg = run_regression_loso(df, feature_cols)
    reg["fold"].to_csv(results_dir / f"model_regression_fold_{suffix}.csv", index=False)
    reg["pooled"].to_csv(results_dir / f"model_regression_pooled_{suffix}.csv")
    tree_cmp = paper_tree_insample_vs_loso(df, feature_cols, loso_result=reg)
    tree_cmp.to_csv(results_dir / f"model_paper_tree_insample_vs_loso_{suffix}.csv", index=False)

    log(f"[{suffix}] interpretation (full-data fit)")
    interp = fit_interpretation_models(df, feature_cols)
    interp["coef_table"].to_csv(results_dir / f"model_coefficients_{suffix}.csv", index=False)
    _save_tree_plot(interp["tree"], feature_cols, figures_dir / f"model_tree_{suffix}.png")
    _save_roc_plot(cls["predictions"], figures_dir / f"model_roc_{suffix}.png")
    _save_confusion_matrix_plot(cls["predictions"], figures_dir / f"model_confusion_matrix_{suffix}.png")

    log(f"[{suffix}] permutation test ({n_permutations} permutations, classification/logreg/balanced_accuracy)")
    perm_cls = permutation_test(df, feature_cols, "classification", "logreg", "balanced_accuracy",
                                 n_permutations=n_permutations, seed=seed)
    _save_permutation_plot(perm_cls, figures_dir / f"model_permutation_classification_{suffix}.png")

    log(f"[{suffix}] permutation test ({n_permutations} permutations, regression/linreg/r2)")
    perm_reg = permutation_test(df, feature_cols, "regression", "linreg", "r2",
                                 n_permutations=n_permutations, seed=seed)
    _save_permutation_plot(perm_reg, figures_dir / f"model_permutation_regression_{suffix}.png")

    perm_summary = pd.DataFrame([
        {"task": "classification", "model": "logreg", "statistic": "balanced_accuracy",
         "observed": perm_cls["observed"], "p_value": perm_cls["p_value"],
         "n_permutations": perm_cls["n_permutations"]},
        {"task": "regression", "model": "linreg", "statistic": "r2",
         "observed": perm_reg["observed"], "p_value": perm_reg["p_value"],
         "n_permutations": perm_reg["n_permutations"]},
    ])
    perm_summary.to_csv(results_dir / f"model_permutation_summary_{suffix}.csv", index=False)
    with open(results_dir / f"model_permutation_null_{suffix}.json", "w") as f:
        json.dump({"classification": perm_cls, "regression": perm_reg}, f, indent=2)

    log(f"[{suffix}] pooled classification metrics:\n{cls['pooled'].round(3)}")
    log(f"[{suffix}] pooled regression metrics:\n{reg['pooled'].round(3)}")
    log(f"[{suffix}] paper-style tree, in-sample vs LOSO:\n{tree_cmp.round(3)}")
    log(f"[{suffix}] permutation p-values:\n{perm_summary.round(3)}")

    return {"classification": cls, "regression": reg, "interpretation": interp, "paper_tree": tree_cmp,
             "permutation": {"classification": perm_cls, "regression": perm_reg}}


if __name__ == "__main__":
    data = load_feature_table()
    print(f"Loaded feature table: {len(data)} rows, {data[GROUP_COL].nunique()} students")
    for name in FEATURE_SETS:
        print(f"\n=== Feature set: {name} ===")
        run_full_analysis(data, name)
