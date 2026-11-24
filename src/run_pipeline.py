"""Pipeline orchestration for the Wearable Exam Stress project.

Runs the stages that are implemented today: making sure the dataset is on
disk, loading the raw signals and grades, and preprocessing them the same
way notebooks/03_stress_vs_performance.ipynb does (cleaning, 1-minute
binning, motion removal, cropping to the exam window, per-student z-scoring).
The result is a per-student/per-exam summary table, saved to results/, plus
a descriptive sanity-check figure saved to figures/.

This script does NOT extract physiological features beyond simple per-exam
averages, and does NOT fit any predictive model or report any statistical
result — see report_future_stages() below and the README for why, and see
notebooks/03_stress_vs_performance.ipynb and docs/reference_paper_review.md
for the project's actual statistical analysis.

Usage (from the repository root):
    python src/run_pipeline.py
    python src/run_pipeline.py --signal EDA
    python src/run_pipeline.py --students S1 S2 --sessions "Midterm 1" Final
    python src/run_pipeline.py --skip-download   # fail instead of fetching the dataset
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
        print(f"[1/3] Data already present at: {root}")
        return root
    except FileNotFoundError:
        if skip_download:
            raise
        print("[1/3] Data not found locally. Downloading from PhysioNet...")
        dd.download_and_extract()
        return dl.find_data_root()


def load_and_preprocess(root, students, sessions):
    """Load HR, EDA and ACC, clean them, and build a per-student/exam summary.

    Mirrors the preprocessing used in notebooks/03_stress_vs_performance.ipynb.
    """
    print("[2/3] Loading raw HR, EDA, ACC signals and grades...")
    raw_hr = dl.load_all("HR", root, students=students, sessions=sessions)
    raw_eda = dl.load_all("EDA", root, students=students, sessions=sessions)
    raw_acc = dl.load_all("ACC", root, students=students, sessions=sessions)
    grades = dl.load_grades(root)

    print("[3/3] Preprocessing: cleaning, 1-min binning, motion removal, exam cropping...")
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


def report_future_stages():
    print()
    print("Stages NOT yet available in this pipeline:")
    print("  - Feature extraction (Person C): EDA tonic/phasic decomposition, HRV from IBI, etc.")
    print("    Planned integration point: src/feature_extraction.py -> extract_features(raw_signals)")
    print("  - Predictive modelling (Person D): fitting/evaluating a model on extracted features.")
    print("    Planned integration point: src/model.py -> train_and_evaluate(features, grades)")
    print("  This script does not invent features, predictions, or statistical results for")
    print("  these stages. See notebooks/03_stress_vs_performance.ipynb and")
    print("  docs/reference_paper_review.md for the analysis completed so far.")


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
    args = parser.parse_args()

    students = args.students or dl.STUDENT_IDS
    sessions = args.sessions or dl.EXAM_SESSIONS

    root = ensure_data(args.skip_download)
    summary = load_and_preprocess(root, students, sessions)
    save_outputs(summary)
    report_future_stages()


if __name__ == "__main__":
    main()
