"""Helpers for loading the PhysioNet Wearable Exam Stress dataset.

Empatica E4 CSV files have a small header instead of column names:
  row 1: start time of the recording (Unix timestamp, UTC)
  row 2: sampling rate in Hz
  row 3+: the measured values
ACC has three columns (x, y, z). IBI is different: row 1 is the start time,
then each row is "seconds since start, inter-beat interval in seconds".
tags.csv has one Unix timestamp per row (button presses on the wristband).
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

STUDENT_IDS = [f"S{i}" for i in range(1, 11)]
EXAM_SESSIONS = ["Midterm 1", "Midterm 2", "Final"]
SIGNALS = ["ACC", "BVP", "EDA", "HR", "IBI", "TEMP"]

# Paths tried when no path is given: <repo>/data (found from this file's location),
# then data/ and ../data relative to the current folder
_REPO_DATA = Path(__file__).resolve().parent.parent / "data"
_CANDIDATE_ROOTS = [_REPO_DATA, Path("data"), Path("../data")]


def find_data_root(base=None):
    """Return the folder that contains S1 ... S10.

    The PhysioNet zip nests the student folders a few levels deep, so we search
    for a folder named S1 below `base` (or below data/ or ../data/).
    """
    bases = [Path(base)] if base is not None else _CANDIDATE_ROOTS
    for b in bases:
        if not b.exists():
            continue
        if (b / "S1").is_dir():
            return b
        for s1 in sorted(b.rglob("S1")):
            if s1.is_dir():
                return s1.parent
    raise FileNotFoundError(
        "Could not find the S1 ... S10 folders. Run download_data.py first "
        "or pass the folder that contains them."
    )


def _session_dir(root, student, session):
    """Find the session folder, ignoring upper/lower case and spaces."""
    want = session.lower().replace(" ", "").replace("_", "")
    student_dir = Path(root) / student
    for d in student_dir.iterdir():
        if d.is_dir() and d.name.lower().replace(" ", "").replace("_", "") == want:
            return d
    raise FileNotFoundError(f"No folder for {session} in {student_dir}")


def load_signal(root, student, session, signal):
    """Load one signal for one student and exam.

    Returns a DataFrame with:
      time_s     seconds since the recording started
      timestamp  absolute time (UTC)
      value      the measurement (ACC gives x, y, z and magnitude instead)
    Sampling rate and start time are kept in df.attrs["fs"] and df.attrs["start"].
    """
    path = _session_dir(root, student, session) / f"{signal}.csv"

    if signal == "IBI":
        start = float(pd.read_csv(path, header=None, nrows=1).iloc[0, 0])
        df = pd.read_csv(path, header=None, skiprows=1, names=["time_s", "ibi_s"])
        fs = np.nan  # IBI is event based, not sampled at a fixed rate
    else:
        header = pd.read_csv(path, header=None, nrows=2)
        start = float(header.iloc[0, 0])
        fs = float(header.iloc[1, 0])
        df = pd.read_csv(path, header=None, skiprows=2)
        if signal == "ACC":
            df.columns = ["x", "y", "z"]
            # E4 accelerometer unit is 1/64 g
            df["magnitude"] = np.sqrt(df.x ** 2 + df.y ** 2 + df.z ** 2) / 64
        else:
            df.columns = ["value"]
        df["time_s"] = np.arange(len(df)) / fs

    df["timestamp"] = pd.to_datetime(start + df["time_s"], unit="s", utc=True)
    df.insert(0, "Student_ID", student)
    df.insert(1, "Exam_Session", session)
    df.attrs["fs"] = fs
    df.attrs["start"] = start
    return df


def load_all(signal, root=None, students=STUDENT_IDS, sessions=EXAM_SESSIONS):
    """Load one signal for every student and exam into one long DataFrame.

    Missing recordings are skipped with a printed note.
    """
    root = find_data_root(root)
    frames = []
    for student in students:
        for session in sessions:
            try:
                frames.append(load_signal(root, student, session, signal))
            except FileNotFoundError as e:
                print(f"skipped: {e}")
    df = pd.concat(frames, ignore_index=True)
    # Keep S1, S2, ..., S10 and Midterm 1, Midterm 2, Final in natural order
    df["Student_ID"] = pd.Categorical(df["Student_ID"], STUDENT_IDS, ordered=True)
    df["Exam_Session"] = pd.Categorical(df["Exam_Session"], EXAM_SESSIONS, ordered=True)
    return df


def window_features(df, window_s=60, value_col="value"):
    """Mean, std, min and max of a signal in windows of `window_s` seconds.

    One row per student, exam and window. `minute` is the window start in
    minutes, handy for plotting over the course of the exam.
    """
    df = df.copy()
    df["window"] = (df["time_s"] // window_s).astype(int)
    feats = (
        df.groupby(["Student_ID", "Exam_Session", "window"], observed=True)[value_col]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    feats["minute"] = feats["window"] * window_s / 60
    return feats


def session_summary(df, value_col="value"):
    """One row per student and exam: mean, std, median and duration."""
    out = (
        df.groupby(["Student_ID", "Exam_Session"], observed=True)
        .agg(
            mean=(value_col, "mean"),
            std=(value_col, "std"),
            median=(value_col, "median"),
            duration_min=("time_s", lambda t: t.max() / 60),
        )
        .reset_index()
    )
    return out


def load_grades(root=None):
    """Read StudentGrades.txt into a table: Student_ID, Exam_Session, Grade.

    The file lists one block per exam ("Midterm 1", "Midterm 2", "Final")
    followed by lines like "S01 - 78". The parser looks for those patterns;
    print the raw file once to check the result matches.
    """
    root = find_data_root(root)
    candidates = list(root.rglob("StudentGrades.txt")) + list(
        root.parent.rglob("StudentGrades.txt")
    )
    if not candidates:
        raise FileNotFoundError("StudentGrades.txt not found next to the data")
    text = candidates[0].read_text(encoding="utf-8", errors="replace")

    rows, session = [], None
    for line in text.splitlines():
        low = line.lower()
        if "midterm 1" in low or "midterm1" in low:
            session = "Midterm 1"
        elif "midterm 2" in low or "midterm2" in low:
            session = "Midterm 2"
        elif "final" in low:
            session = "Final"
        m = re.search(r"\bS\s*0*(\d{1,2})\b\D+?(\d+(?:\.\d+)?)", line)
        if m and session:
            rows.append(
                {"Student_ID": f"S{int(m.group(1))}", "Exam_Session": session,
                 "Grade": float(m.group(2))}
            )
    grades = pd.DataFrame(rows)
    grades["Student_ID"] = pd.Categorical(grades["Student_ID"], STUDENT_IDS, ordered=True)
    grades["Exam_Session"] = pd.Categorical(grades["Exam_Session"], EXAM_SESSIONS, ordered=True)
    return grades
