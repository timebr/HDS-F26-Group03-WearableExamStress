"""Runs the whole project from the command line, without notebooks.

  1. Data: find the dataset in data/ or download it.
  2. Loading: HR, EDA, ACC and grades.
  3. Preprocessing: cleaning, 1-minute bins, motion removal, exam cropping,
     per-student z-scoring (as in notebook 03). Saves a summary table and a figure.
  4. Features (src/features.py): one row per student and exam. Saves results/features.csv.
  5. Modelling (src/model.py): leave-one-student-out evaluation of Logistic
     Regression and a Decision Tree. Saves results/model_*.csv and figures/model_*.png.

Usage (from the repository root):
    python src/run_pipeline.py
    python src/run_pipeline.py --skip-download   # fail instead of downloading the data
    python src/run_pipeline.py --skip-features   # stop after step 3
    python src/run_pipeline.py --skip-model      # stop after step 4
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
        print(f"[1/5] Data already present at: {root}")
        return root
    except FileNotFoundError:
        if skip_download:
            raise
        print("[1/5] Data not found locally. Downloading from PhysioNet...")
        dd.download_and_extract()
        return dl.find_data_root()


def load_and_preprocess(root, students, sessions):
    """Load HR, EDA and ACC, clean them, and build a per-student/exam summary.

    Mirrors the preprocessing used in notebooks/03_stress_vs_performance.ipynb.
    """
    print("[2/5] Loading raw HR, EDA, ACC signals and grades...")
    raw_hr = dl.load_all("HR", root, students=students, sessions=sessions)
    raw_eda = dl.load_all("EDA", root, students=students, sessions=sessions)
    raw_acc = dl.load_all("ACC", root, students=students, sessions=sessions)
    grades = dl.load_grades(root)

    print("[3/5] Preprocessing: cleaning, 1-min binning, motion removal, exam cropping...")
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
    return summary


def save_outputs(summary):
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)

    out_csv = RESULTS_DIR / "preprocessed_summary.csv"
    summary.to_csv(out_csv, index=False)
    print(f"Saved per-student/per-exam summary to {out_csv}")

    try:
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
    except Exception as e:
        print(f"Could not save figure ({e})")


def run_feature_extraction():
    """Step 4 (Person C): build the feature table and save results/features.csv."""
    import features as ft  # noqa: E402  (imported lazily: needs neurokit2)

    print("[4/5] Extracting features (EDA decomposition, HRV, temperature trend, motion)...")
    table = ft.build_feature_table(verbose=False)
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / "features.csv"
    table.to_csv(path, index=False, float_format="%.4f")
    print(f"Saved feature table to {path} ({len(table)} rows, {table.shape[1]} columns)")
    return table


def run_modelling(feature_table):
    """Step 5 (Person D): leave-one-student-out evaluation of the models."""
    import model as md  # noqa: E402

    print("[5/5] Modelling and evaluation (leave-one-student-out)...")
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
        "--students", nargs="*", default=None,
        help="Subset of student IDs, e.g. S1 S2 (default: all 10 students)",
    )
    parser.add_argument(
        "--sessions", nargs="*", default=None,
        help='Subset of exam sessions, e.g. "Midterm 1" Final (default: all 3 sessions)',
    )
    parser.add_argument(
        "--skip-download", action="store_true",
        help="Fail instead of downloading the dataset if it is not found locally",
    )
    parser.add_argument(
        "--skip-features", action="store_true",
        help="Stop after the preprocessing summary; skip feature extraction and modelling",
    )
    parser.add_argument(
        "--skip-model", action="store_true",
        help="Run feature extraction but skip predictive modelling",
    )
    args = parser.parse_args()

    students = args.students or dl.STUDENT_IDS
    sessions = args.sessions or dl.EXAM_SESSIONS

    root = ensure_data(args.skip_download)
    summary = load_and_preprocess(root, students, sessions)
    save_outputs(summary)

    if args.skip_features:
        print("\n--skip-features set: stopping after the preprocessing summary.")
        return
    if students != dl.STUDENT_IDS or sessions != dl.EXAM_SESSIONS:
        print("\nFeature extraction and modelling always use the full dataset "
              "(10 students x 3 exams), regardless of --students/--sessions.")
    feature_table = run_feature_extraction()
    if args.skip_model:
        print("\n--skip-model set: skipping predictive modelling.")
        return
    run_modelling(feature_table)


if __name__ == "__main__":
    main()
