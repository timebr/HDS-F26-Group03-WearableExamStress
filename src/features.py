"""Feature extraction: one row per student and exam (30 rows).

Two groups of features:

* Paper features (Kasap & Kurt, 2025): the plain averages of EDA, HR and skin
  temperature over the exam. These are what the paper's tests and regression
  tree use, so the reproduction (RQ 1 and 2) uses only these.
* Extended features (RQ 3): EDA split into a slow tonic level and fast phasic
  responses (skin conductance responses, SCRs) with NeuroKit2, the spread of
  the heart rate, the trend in skin temperature, how much the student moved,
  and the change from the start to the end of the exam.

All features are computed on the exam itself (cropped with
preprocessing.exam_starts and EXAM_LENGTH_MIN), not on the hours before and
after it when the wristband was already or still on.

Run from the repository root to write results/features.csv:
    python src/features.py
"""

import warnings
from pathlib import Path

import neurokit2 as nk
import numpy as np
import pandas as pd
from scipy.signal import medfilt

import data_loader as dl
import preprocessing as pp

KEYS = pp.KEYS
REPO_ROOT = Path(__file__).resolve().parent.parent

# Feature sets for the models
PAPER_FEATURES = ["eda_mean", "hr_mean", "temp_mean"]
# Extra features for RQ 3, available for all 30 exams. eda_tonic_mean is left
# out because it is almost identical to eda_mean (the phasic part averages to
# about zero).
EXTENDED_FEATURES = [
    "scr_per_min", "scr_amp_mean",
    "hr_std",
    "temp_slope_per_h",
    "motion_mean",
    "eda_tonic_change", "hr_change",
]
# Minutes at the start and end of the exam compared for the "change" features
EDGE_MIN = 15
# SCRs smaller than this (µS) are treated as noise. 0.01 µS is the lowest
# value used in the literature; the E4 is noisy enough that 0.05 µS works better.
SCR_MIN_AMPLITUDE = 0.05
# The E4's EDA has short (< 2 s) drops when the electrodes lose contact for a
# moment. A real SCR rises over 1-3 s, so a running median over 9 samples
# (2.25 s at 4 Hz) removes the drops but keeps the responses. Without it the
# peak finder counted many of the drops as SCRs (e.g. S8 Midterm 1: 3.5 SCRs
# per minute instead of 1.6).
EDA_MEDIAN_SAMPLES = 9


# ---------------------------------------------------------------------------
# Cropping
# ---------------------------------------------------------------------------

def add_exam_minute(df, starts):
    """Add `exam_minute` (minutes since the exam started) and keep only the exam.

    `df` is a long sample-level table from data_loader.load_all (or the output
    of a cleaning step); `starts` comes from preprocessing.exam_starts.
    """
    m = df.merge(starts, on=KEYS)
    m["exam_minute"] = m["time_s"] / 60 - m["exam_start_min"]
    length = m["Exam_Session"].astype(str).map(pp.EXAM_LENGTH_MIN)
    keep = (m["exam_minute"] >= 0) & (m["exam_minute"] < length)
    return m[keep].drop(columns="exam_start_min").reset_index(drop=True)


def per_exam(df, func):
    """Apply func(group, session) to each student and exam; one row per exam."""
    rows = []
    for (student, session), g in df.groupby(KEYS, observed=True):
        rows.append({"Student_ID": student, "Exam_Session": session, **func(g, str(session))})
    return pd.DataFrame(rows)


def _edge_change(group, col, session):
    """Mean over the last EDGE_MIN minutes minus mean over the first EDGE_MIN."""
    length = pp.EXAM_LENGTH_MIN[session]
    first = group.loc[group["exam_minute"] < EDGE_MIN, col].mean()
    last = group.loc[group["exam_minute"] >= length - EDGE_MIN, col].mean()
    return last - first


# ---------------------------------------------------------------------------
# EDA
# ---------------------------------------------------------------------------

def eda_decompose(eda_clean):
    """Split EDA into tonic and phasic parts and find SCR peaks with NeuroKit2.

    Works on the whole recording (not only the exam) so the filters have
    enough signal on both sides of the exam and no edge effects inside it.
    Input is the output of preprocessing.clean_eda (already low-pass filtered,
    lost-contact samples set to NaN). Adds the columns eda_tonic, eda_phasic,
    scr_peak (1 at each SCR onset-to-peak maximum) and scr_amplitude.
    """
    parts = []
    for (student, session), g in eda_clean.groupby(KEYS, observed=True):
        g = g.sort_values("time_s").copy()
        fs = g.attrs.get("fs") or 1 / g["time_s"].diff().median()
        fs = int(round(fs))  # 4 Hz for the E4
        signal = g["value"].interpolate(limit_direction="both").to_numpy()
        signal = medfilt(signal, EDA_MEDIAN_SAMPLES)

        # Tonic/phasic split: the tonic level is the slow drift (< 0.05 Hz),
        # the phasic part is what is left, i.e. the fast responses.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # NeuroKit warns about the low 4 Hz rate
            phasic = nk.eda_phasic(signal, sampling_rate=fs, method="highpass")
            _, info = nk.eda_peaks(
                phasic["EDA_Phasic"].to_numpy(), sampling_rate=fs,
                method="neurokit", amplitude_min=0.1,
            )

        peaks = np.asarray(info["SCR_Peaks"], dtype=int)
        amps = np.asarray(info["SCR_Amplitude"], dtype=float)
        ok = np.isfinite(amps) & (amps >= SCR_MIN_AMPLITUDE)
        # Peaks found in gaps we interpolated over are not real
        ok &= g["value"].notna().to_numpy()[peaks]
        peaks, amps = peaks[ok], amps[ok]

        missing = g["value"].isna().to_numpy()
        g["eda_tonic"] = np.where(missing, np.nan, phasic["EDA_Tonic"].to_numpy())
        g["eda_phasic"] = np.where(missing, np.nan, phasic["EDA_Phasic"].to_numpy())
        g["scr_peak"] = 0
        g["scr_amplitude"] = np.nan
        g.iloc[peaks, g.columns.get_loc("scr_peak")] = 1
        g.iloc[peaks, g.columns.get_loc("scr_amplitude")] = amps
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def eda_features(eda_exam):
    """EDA features per exam from the cropped, decomposed EDA table."""
    def _one(g, session):
        length = pp.EXAM_LENGTH_MIN[session]
        return {
            "eda_mean": g["value"].mean(),               # paper feature
            "eda_tonic_mean": g["eda_tonic"].mean(),
            "scr_per_min": g["scr_peak"].sum() / length,
            # 0 when there was no SCR at all (S10 Midterm 2), so models get no gap
            "scr_amp_mean": g["scr_amplitude"].mean() if g["scr_peak"].any() else 0.0,
            "eda_tonic_change": _edge_change(g, "eda_tonic", session),
            "eda_missing_frac": g["value"].isna().mean(),
        }
    return per_exam(eda_exam, _one)


# ---------------------------------------------------------------------------
# Heart rate
# ---------------------------------------------------------------------------

def hr_features(hr_exam):
    """Mean and std of the E4's heart rate (1 Hz) over the exam, plus its change."""
    def _one(g, session):
        return {
            "hr_mean": g["value"].mean(),                # paper feature
            "hr_std": g["value"].std(),
            "hr_change": _edge_change(g, "value", session),
        }
    return per_exam(hr_exam, _one)


# ---------------------------------------------------------------------------
# Temperature and movement
# ---------------------------------------------------------------------------

def temp_features(temp_exam):
    """Mean skin temperature and its linear trend (°C per hour) over the exam."""
    def _one(g, session):
        g = g.dropna(subset=["value"])
        slope = np.polyfit(g["exam_minute"] / 60, g["value"], 1)[0] if len(g) > 2 else np.nan
        return {"temp_mean": g["value"].mean(),  # paper feature
                "temp_slope_per_h": slope}
    return per_exam(temp_exam, _one)


def motion_features(acc_raw, starts):
    """How much the student moved: mean of the per-minute std of acceleration (g).

    Also gives the share of exam minutes flagged as high motion by
    preprocessing.flag_motion, as a data-quality check.
    """
    motion = pp.motion_per_minute(acc_raw)
    motion = pp.crop_to_exam(motion, starts)
    flagged = pp.flag_motion(motion[KEYS + ["minute"]], motion[KEYS + ["minute", "motion"]])
    out = flagged.groupby(KEYS, observed=True).agg(
        motion_mean=("motion", "mean"),
        high_motion_frac=("high_motion", "mean"),
    )
    return out.reset_index()


# ---------------------------------------------------------------------------
# Everything together
# ---------------------------------------------------------------------------

def build_feature_table(root=None, verbose=True):
    """Load all signals, crop them to the exam and return the feature table.

    One row per student and exam with the grade (raw and in percent; the Final
    is out of 200, the midterms out of 100), the paper features and the
    extended features.
    """
    def log(msg):
        if verbose:
            print(msg)

    root = dl.find_data_root(root)
    log("loading HR")
    hr = pp.clean_hr(dl.load_all("HR", root))
    starts = pp.exam_starts(hr)

    log("loading and decomposing EDA (NeuroKit2)")
    eda = eda_decompose(pp.clean_eda(dl.load_all("EDA", root)))
    log("loading TEMP and ACC")
    temp = dl.load_all("TEMP", root)
    acc = dl.load_all("ACC", root)

    tables = [
        eda_features(add_exam_minute(eda, starts)),
        hr_features(add_exam_minute(hr, starts)),
        temp_features(add_exam_minute(temp, starts)),
        motion_features(acc, starts),
    ]
    feats = dl.load_grades(root)
    feats["Grade_pct"] = np.where(feats["Exam_Session"] == "Final",
                                  feats["Grade"] / 2, feats["Grade"])
    for t in tables:
        feats = feats.merge(t, on=KEYS, how="left")
    for col, order in [("Student_ID", dl.STUDENT_IDS), ("Exam_Session", dl.EXAM_SESSIONS)]:
        feats[col] = pd.Categorical(feats[col].astype(str), order, ordered=True)
    return feats.sort_values(KEYS).reset_index(drop=True)


if __name__ == "__main__":
    out_dir = REPO_ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    table = build_feature_table()
    path = out_dir / "features.csv"
    table.to_csv(path, index=False, float_format="%.4f")
    print(f"wrote {path} ({len(table)} rows, {table.shape[1]} columns)")
