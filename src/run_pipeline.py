"""Runs the whole project from the command line, without notebooks.

  1. Data: find the dataset in data/ or download it.
  2. Loading: HR, EDA, ACC and grades.
  3. Preprocessing: cleaning, 1-minute bins, motion removal, exam cropping,
     per-student z-scoring (as in notebook 03). Saves a summary table and a figure.
  4. Statistical tests (src/association.py): midterms vs final (Wilcoxon, notebook 02)
     and stress vs grade (Spearman and repeated-measures correlation, notebook 03).
     Saves results/midterm_vs_final.csv and results/association_*.csv.
  5. Features (src/features.py): one row per student and exam. Saves results/features.csv.
  6. Modelling (src/model.py): leave-one-student-out evaluation of Logistic
     Regression and a Decision Tree. Saves results/model_*.csv and figures/model_*.png.

Usage (from the repository root):
    python src/run_pipeline.py
    python src/run_pipeline.py --skip-download   # fail instead of downloading the data
    python src/run_pipeline.py --skip-features   # stop after step 4
    python src/run_pipeline.py --skip-model      # stop after step 5
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

import data_loader as dl  # noqa: E402
import download_data as dd  # noqa: E402
import preprocessing as pp  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"


def ensure_data(skip_download):
    """Return the folder with S1 ... S10, downloading the dataset if needed."""
    try:
        root = dl.find_data_root()
        print(f"[1/6] Data already present at: {root}")
        return root
    except FileNotFoundError:
        if skip_download:
            raise
        print("[1/6] Data not found locally. Downloading from PhysioNet...")
        dd.download_and_extract()
        return dl.find_data_root()


def load_and_preprocess(root):
    """Load HR, EDA and ACC, clean them, and build a per-student/exam summary.

    Returns (summary, minutes): one row per student and exam, and the cleaned
    minute-level table (with exam_minute, HR_z and EDA_z) that the tests need.

    Mirrors the preprocessing used in notebooks/03_stress_vs_performance.ipynb.
    """
    print("[2/6] Loading raw HR, EDA, ACC signals and grades...")
    raw_hr = dl.load_all("HR", root)
    raw_eda = dl.load_all("EDA", root)
    raw_acc = dl.load_all("ACC", root)
    grades = dl.load_grades(root)

    print("[3/6] Preprocessing: cleaning, 1-min binning, motion removal, exam cropping...")
    hr = pp.clean_hr(raw_hr)
    eda = pp.clean_eda(raw_eda)
    minutes = pp.to_minutes(hr, name="HR").merge(
        pp.to_minutes(eda, name="EDA"), on=pp.KEYS + ["minute"], how="outer"
    )
    minutes = pp.crop_to_exam(minutes, pp.exam_starts(raw_hr))
    minutes = pp.flag_motion(minutes, pp.motion_per_minute(raw_acc))
    minutes = minutes[minutes["high_motion"] != True]  # noqa: E712

    for sig in ["HR", "EDA"]:
        g = minutes.groupby("Student_ID", observed=True)[sig]
        minutes[f"{sig}_z"] = (minutes[sig] - g.transform("mean")) / g.transform("std")

    max_points = {"Midterm 1": 100, "Midterm 2": 100, "Final": 200}
    grades["Percent"] = 100 * grades["Grade"] / grades["Exam_Session"].astype(str).map(max_points)
    g = grades.groupby("Exam_Session", observed=True)["Percent"]
    grades["Grade_rel"] = (grades["Percent"] - g.transform("mean")) / g.transform("std")

    stress = (
        minutes.groupby(pp.KEYS, observed=True)[["HR", "EDA", "HR_z", "EDA_z"]]
        .mean()
        .reset_index()
    )
    summary = stress.merge(grades, on=pp.KEYS, how="left")
    print(f"{len(summary)} student-exam rows, {summary['Student_ID'].nunique()} students")
    return summary, minutes


def save_outputs(summary):
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)

    out_csv = RESULTS_DIR / "preprocessed_summary.csv"
    summary.to_csv(out_csv, index=False)
    print(f"Saved per-student/per-exam summary to {out_csv}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pct = summary.pivot(index="Student_ID", columns="Exam_Session", values="Percent")
    fig, ax = plt.subplots(figsize=(9, 4))
    pct.plot(kind="bar", ax=ax)
    ax.set_ylabel("Grade (%)")
    ax.set_title("Grades per student and exam (descriptive sanity check)")
    out_fig = FIGURES_DIR / "grades_sanity_check.png"
    fig.savefig(out_fig, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved sanity-check figure to {out_fig}")


def run_association(minutes, summary):
    """Step 4: midterms vs final, and stress vs grade (no prediction)."""
    import association as asc  # noqa: E402

    print("[4/6] Statistical tests: midterms vs final, stress vs grade...")
    results = asc.run_all(minutes, summary)
    print("\nMidterms vs final, Wilcoxon signed-rank test (notebook 02):")
    print(results["midterm_vs_final"].round(3).to_string(index=False))
    print("\nStress vs grade between students, Spearman per exam (notebook 03):")
    print(results["association_spearman"].round(3).to_string(index=False))
    print("\nStress vs grade within students, repeated-measures correlation (notebook 03):")
    print(results["association_rm_corr"].round(3).to_string(index=False))
    print(f"Saved midterm_vs_final.csv and association_*.csv to {RESULTS_DIR}\n")


def run_feature_extraction():
    """Step 5: build the feature table and save results/features.csv."""
    import features as ft  # noqa: E402  (imported lazily: needs neurokit2)

    print("[5/6] Extracting features (EDA decomposition, heart rate, temperature trend, motion)...")
    table = ft.build_feature_table(verbose=False)
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / "features.csv"
    table.to_csv(path, index=False, float_format="%.4f")
    print(f"Saved feature table to {path} ({len(table)} rows, {table.shape[1]} columns)")
    return table


def run_modelling(feature_table):
    """Step 6: leave-one-student-out evaluation of the models."""
    import model as md  # noqa: E402

    print("[6/6] Modelling and evaluation (leave-one-student-out)...")
    results = md.run_all(feature_table)
    for name, r in results.items():
        print(f"\n{name} features:")
        print(r["metrics"].round(2).to_string(index=False))
        print(r["paper_tree_r2"].round(2).to_string(index=False))
    print(f"Saved model_*.csv to {RESULTS_DIR} and model_*.png to {FIGURES_DIR}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--skip-download", action="store_true",
        help="Fail instead of downloading the dataset if it is not found locally",
    )
    parser.add_argument(
        "--skip-features", action="store_true",
        help="Stop after preprocessing and the statistical tests; skip feature extraction and modelling",
    )
    parser.add_argument(
        "--skip-model", action="store_true",
        help="Run feature extraction but skip predictive modelling",
    )
    args = parser.parse_args()

    root = ensure_data(args.skip_download)
    summary, minutes = load_and_preprocess(root)
    save_outputs(summary)
    run_association(minutes, summary)

    if args.skip_features:
        print("\n--skip-features set: stopping after preprocessing and the statistical tests.")
        return
    feature_table = run_feature_extraction()
    if args.skip_model:
        print("\n--skip-model set: skipping predictive modelling.")
        return
    run_modelling(feature_table)


if __name__ == "__main__":
    main()
