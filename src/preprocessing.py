"""Preprocessing steps for the E4 signals, used by the analysis notebooks in notebooks/.

Every function takes the long DataFrame from data_loader.load_all() (one row per
sample) and returns a cleaned copy. The idea is the same for all signals:
  1. remove values that are physically impossible (sensor errors)
  2. smooth out fast noise
  3. average into 1-minute bins so all signals share the same time axis
  4. drop minutes where the student moved a lot (motion artifacts)
  5. keep only the minutes of the actual exam
"""

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

KEYS = ["Student_ID", "Exam_Session"]

# --- Thresholds (chosen from the literature / sensor specs, easy to tweak) ---
HR_MIN, HR_MAX = 40, 200     # bpm; outside this range the value is not plausible
EDA_MIN = 0.01               # µS; lower values mean the sensor lost skin contact
EDA_CUTOFF_HZ = 1.0          # EDA changes slowly; faster changes are noise

# --- When was the exam? ---
# The dataset readme says every exam starts at 9:00 (US Central time); midterms
# last 90 min, the final 180 min. The wristbands were put on well before and
# taken off after the exam, so the recordings are 3 to 7 hours long.
EXAM_LENGTH_MIN = {"Midterm 1": 90, "Midterm 2": 90, "Final": 180}
TIMEZONE = "America/Chicago"
# The final recordings start at 10:28, after 9:00, so the readme rule cannot be
# right for the final. In the midterms the students took the wristband off about
# 10 min after the exam ended. In the final they took it off at minute ~209 of
# the recording (median of all 10 students), so the exam ran from about minute
# 20 to 200. We use that estimate.
FINAL_START_MIN = 20


def clean_hr(df):
    """Set implausible heart-rate values to NaN (missing)."""
    df = df.copy()
    bad = (df["value"] < HR_MIN) | (df["value"] > HR_MAX)
    df.loc[bad, "value"] = np.nan
    return df


def clean_eda(df, cutoff_hz=EDA_CUTOFF_HZ):
    """Remove lost-contact values, then low-pass filter each recording.

    A low-pass filter keeps slow changes (the stress response builds over
    seconds) and removes fast jitter. filtfilt runs the filter forwards and
    backwards so the signal is not shifted in time.
    """
    df = df.copy()
    df.loc[df["value"] < EDA_MIN, "value"] = np.nan

    def _filter(group):
        fs = 1 / group["time_s"].diff().median()       # sampling rate (4 Hz for EDA)
        b, a = butter(N=4, Wn=cutoff_hz, fs=fs, btype="low")
        values = group["value"].interpolate(limit_direction="both")  # filter needs no gaps
        filtered = filtfilt(b, a, values.to_numpy()) if values.notna().all() else values
        # put the gaps back so we don't pretend we measured something there
        return pd.Series(np.where(group["value"].isna(), np.nan, filtered), index=group.index)

    # Loop instead of groupby().apply(): with a single recording, apply returns
    # a wide table instead of one long column and the assignment fails.
    parts = [_filter(g) for _, g in df.groupby(KEYS, observed=True)]
    df["value"] = pd.concat(parts)
    return df


def to_minutes(df, value_col="value", name=None):
    """Average a signal into 1-minute bins: one row per student, exam and minute."""
    out = df.assign(minute=(df["time_s"] // 60).astype(int))
    out = out.groupby(KEYS + ["minute"], observed=True)[value_col].mean().reset_index()
    return out.rename(columns={value_col: name or value_col})


def motion_per_minute(df_acc):
    """How much the student moved in each minute (std of the acceleration magnitude, in g)."""
    acc = df_acc.assign(minute=(df_acc["time_s"] // 60).astype(int))
    motion = acc.groupby(KEYS + ["minute"], observed=True)["magnitude"].std()
    return motion.rename("motion").reset_index()


def flag_motion(minutes, motion, quantile=0.95):
    """Mark the top 5% most active minutes (per student) as motion artifacts.

    Writing an exam is mostly sitting still, so very active minutes are more
    likely walking or adjusting the wristband than stress.
    """
    # Only the minutes in `minutes` count, so after cropping it is the top 5% of exam minutes
    m = minutes.merge(motion, on=KEYS + ["minute"], how="left")
    limit = m.groupby("Student_ID", observed=True)["motion"].transform(lambda x: x.quantile(quantile))
    m["high_motion"] = m["motion"] > limit
    return m


def exam_starts(df_raw):
    """Minute in each recording where the exam starts: one row per student and exam."""
    first = df_raw.groupby(KEYS, observed=True)["timestamp"].min().reset_index()
    local = first["timestamp"].dt.tz_convert(TIMEZONE)
    nine = local.dt.normalize() + pd.Timedelta(hours=9)
    first["exam_start_min"] = ((nine - local).dt.total_seconds() / 60).round()
    first.loc[first["Exam_Session"] == "Final", "exam_start_min"] = FINAL_START_MIN
    return first[KEYS + ["exam_start_min"]]


def crop_to_exam(minutes, starts):
    """Keep only the exam minutes and add `exam_minute` (0 = start of the exam)."""
    m = minutes.merge(starts, on=KEYS)
    m["exam_minute"] = m["minute"] - m["exam_start_min"]
    length = m["Exam_Session"].astype(str).map(EXAM_LENGTH_MIN)
    keep = (m["exam_minute"] >= 0) & (m["exam_minute"] < length)
    return m[keep].drop(columns="exam_start_min").copy()
