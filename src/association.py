"""Statistical tests on the preprocessed HR and EDA (no prediction).

Two questions, with the same methods as the notebooks:

* Midterms vs final (notebooks/02_midterm_vs_final.ipynb, sections 4b-4c):
  one mean z-score per student for "Midterm" (average of both midterms) and
  "Final", compared with a paired Wilcoxon signed-rank test, over the whole
  exam and over the first 90 minutes only.
* Stress vs grade (notebooks/03_stress_vs_performance.ipynb, sections 4-5):
  between students, a Spearman correlation per exam of HR and EDA (z-scored
  and raw) with the grade in percent; within students, a repeated-measures
  correlation of HR_z and EDA_z with the relative grade (Grade_rel).

Input: the minute-level table and the per-student/exam summary built by
run_pipeline.load_and_preprocess().
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from scipy.stats import t as t_dist

import data_loader as dl

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"


# ---------------------------------------------------------------------------
# Midterms vs final (notebook 02)
# ---------------------------------------------------------------------------

def per_student(df, max_minute=None):
    """Mean z-score per student for 'Midterm' (average of both) and 'Final'."""
    if max_minute is not None:
        df = df[df.exam_minute < max_minute]
    m = df.groupby(["Student_ID", "Exam_Session"], observed=True)[["HR_z", "EDA_z"]].mean().reset_index()
    m["Exam"] = np.where(m.Exam_Session == "Final", "Final", "Midterm")
    return m.groupby(["Student_ID", "Exam"], observed=True)[["HR_z", "EDA_z"]].mean().unstack("Exam")


def midterm_vs_final(minutes):
    """Wilcoxon signed-rank test, Final vs Midterm, for HR_z and EDA_z (whole exam and first 90 min)."""
    whole = per_student(minutes)
    first90 = per_student(minutes, max_minute=90)

    results = []
    for label, table in [("whole exam", whole), ("first 90 min", first90)]:
        for sig in ["HR_z", "EDA_z"]:
            t = table[sig].dropna()
            stat, p = wilcoxon(t["Final"], t["Midterm"])
            results.append({"Signal": sig.replace("_z", ""), "Window": label, "n": len(t),
                            # students higher / lower in the final, as in the paired plot in notebook 02
                            "n_final_higher": int((t["Final"] > t["Midterm"]).sum()),
                            "n_final_lower": int((t["Final"] < t["Midterm"]).sum()),
                            "Median difference (Final - Midterm)": (t["Final"] - t["Midterm"]).median(),
                            "p-value": p})
    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# Stress vs grade (notebook 03)
# ---------------------------------------------------------------------------

def spearman_table(df, signals):
    """Between students: Spearman correlation of each signal with the grade (%), one exam at a time."""
    rows = []
    for session in dl.EXAM_SESSIONS:
        d = df[df.Exam_Session == session]
        for sig in signals:
            rho, p = spearmanr(d[sig], d["Percent"])
            rows.append({"Exam": session, "Signal": sig, "n": len(d), "Spearman rho": rho, "p-value": p})
    return pd.DataFrame(rows)


def rm_corr(df, x, y, subject="Student_ID"):
    # Repeated-measures correlation: correlate the deviations from each subject's own mean
    dx = df[x] - df.groupby(subject, observed=True)[x].transform("mean")
    dy = df[y] - df.groupby(subject, observed=True)[y].transform("mean")
    r = np.corrcoef(dx, dy)[0, 1]
    dof = len(df) - df[subject].nunique() - 1
    t = r * np.sqrt(dof / (1 - r ** 2))
    p = 2 * t_dist.sf(abs(t), dof)
    return r, p, dof, dx, dy


def within_students(data):
    """Within students: repeated-measures correlation of HR_z and EDA_z with Grade_rel."""
    within = []
    for sig in ["HR_z", "EDA_z"]:
        r, p, dof, _, _ = rm_corr(data, sig, "Grade_rel")
        within.append({"Signal": sig, "n pairs": len(data), "df": dof, "r_rm": r, "p-value": p})
    return pd.DataFrame(within)


# ---------------------------------------------------------------------------
# Everything together
# ---------------------------------------------------------------------------

def run_all(minutes, summary):
    """Run all tests, save them to results/ and return the tables.

    `minutes`: one row per student, exam and exam minute (with exam_minute, HR_z, EDA_z).
    `summary`: one row per student and exam (HR, EDA, HR_z, EDA_z, Percent, Grade_rel).
    """
    RESULTS_DIR.mkdir(exist_ok=True)
    spearman = pd.concat([spearman_table(summary, ["HR_z", "EDA_z"]),   # main analysis
                          spearman_table(summary, ["HR", "EDA"])],      # sensitivity check, raw levels
                         ignore_index=True)
    out = {
        "midterm_vs_final": midterm_vs_final(minutes),
        "association_spearman": spearman,
        "association_rm_corr": within_students(summary),
    }
    for name, table in out.items():
        table.to_csv(RESULTS_DIR / f"{name}.csv", index=False)
    return out
