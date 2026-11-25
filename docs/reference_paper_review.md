# Reference Paper Review

**Author of this document (Person A responsibility):** selection and comparison of the reference study used to
benchmark this project's analysis, per `project_plan.md`.

## 1. Selected paper

Kasap, A. K., & Kurt, B. (2025). Exploring the Correlation of Physiological Stress Signals with Student Exam
Performance: A Preliminary Study. *Applied Psychophysiology and Biofeedback, 50*, 149–164.
DOI: [10.1007/s10484-025-09685-2](https://doi.org/10.1007/s10484-025-09685-2)

## 2. Why this paper was selected

This project analyses the *Wearable Exam Stress* dataset (Amin et al., 2022), collected from 10 students wearing an
Empatica E4 wristband during three real exam sessions (Midterm 1, Midterm 2, Final). Kasap & Kurt (2025) is, as far
as we found, the most directly comparable published analysis of this exact dataset: same 10 students, same three
exam sessions, same raw signals, and a research question very close to ours — whether physiological stress signals
measured during an exam relate to the student's exam performance. Because it works from the same raw data, it is a
natural benchmark for our own preprocessing and analysis choices, rather than a study whose population or
instrumentation we would need to translate before comparing.

## 3. Research question and data

The paper asks whether physiological stress signals recorded during an exam correlate with, and can help predict,
student exam performance. It uses the same PhysioNet *Wearable Exam Stress* dataset we use: **10 students**, **3
exam sessions** per student (Midterm 1, Midterm 2, Final), i.e. **30 student-exam observations** in total, with
continuous EDA, HR, TEMP, ACC, BVP and IBI recordings plus the students' grades.

## 4. Methods used in the paper

- **Per student/exam summary values:** physiological signals (EDA, HR, TEMP) are aggregated into one value per
  student per exam, similar in spirit to our own per-student/per-exam averaging step.
- **Hypothesis tests across sessions:** the paper compares physiological signals between the three exam sessions,
  including a **Welch ANOVA** for HR.
- **Bootstrap resampling:** **10,000 resamples** are used for more robust pairwise comparisons between exam sessions,
  as a complement/check on the parametric tests.
- **Temporal analysis:** the evolution of physiological signals over the course of an exam is examined, not just the
  overall average.
- **Correlation analysis:** correlations between physiological signals and exam grades are computed.
- **Regression tree:** a regression tree built with R's `rpart` package is used to predict exam grades from the
  physiological features.

## 5. Main reported findings

- The regression tree achieves **R² = 0.78** and **RMSE = 10.27** when predicting exam grades from the
  physiological features.
- **TEMP and EDA** are the variables selected by the tree's splits; HR does not appear as a splitting variable in
  the final tree.
- The paper reports correlation results between the physiological signals and grades (used as supporting evidence
  alongside the regression tree); see the original paper for the exact per-signal correlation coefficients, as we
  do not reproduce them verbatim here to avoid misquoting values we have not independently re-derived from the
  paper's own statistical output.

## 6. Reporting nuance

The paper contains a statistical nuance that should not be simplified away: the **abstract and discussion text**
state that there are **no significant differences** in physiological measures between exam sessions. However, the
**results section** reports a **Welch ANOVA for HR with p = 0.04** (i.e., significant at the conventional 0.05
threshold) when comparing sessions, while the **bootstrap-based pairwise comparisons for HR** across sessions are
**not significant**. In other words, the parametric omnibus test (Welch ANOVA) and the bootstrap pairwise
comparisons do not fully agree with each other, and the paper's own summary language (no significant differences)
leans on the bootstrap/pairwise result rather than the Welch ANOVA p-value. We flag this explicitly because it means
"no significant differences between sessions," as stated in the abstract, is not uniformly supported by every test
reported in the results, and should not be cited as a single unambiguous finding.

## 7. Comparison with our current notebooks

Our [`notebooks/03_stress_vs_performance.ipynb`](../notebooks/03_stress_vs_performance.ipynb) analyses the same
dataset with a different (and currently simpler) pipeline; predictive modelling is implemented separately in
[`notebooks/05_modelling.ipynb`](../notebooks/05_modelling.ipynb) / [`src/model.py`](../src/model.py) (Person D),
summarized in the last row below and compared in detail in Section 9.

| Aspect | Kasap & Kurt (2025) | `03_stress_vs_performance.ipynb` (current) |
|---|---|---|
| Physiological variables | EDA, HR, TEMP | EDA, HR (no TEMP) — TEMP is used separately by the modelling pipeline (Person D) |
| Per-exam summary | One value per student/exam | One value per student/exam (HR, EDA, plus per-student z-scores `HR_z`, `EDA_z`) |
| Grade handling | Grades used as prediction target | Grades converted to percentage (final out of 200) and to a per-exam z-score ("relative grade") |
| Session comparison | Welch ANOVA + bootstrap (10,000 resamples) pairwise comparisons | Not performed (that comparison is instead the focus of [`02_midterm_vs_final.ipynb`](../notebooks/02_midterm_vs_final.ipynb), which uses a Wilcoxon signed-rank test, not ANOVA/bootstrap) |
| Temporal analysis | Yes, signal evolution within an exam | Not performed |
| Association with grades | Correlation analysis + regression tree | Spearman correlation (between students, one exam at a time) and repeated-measures correlation (within students, across exams) |
| Predictive model | Regression tree (`rpart`), R² = 0.78, RMSE = 10.27, evaluated in-sample | Implemented separately with Leave-One-Student-Out evaluation — see Section 9 |

**Our current results** (from `03_stress_vs_performance.ipynb`, verified directly in the notebook):

- 30 student-exam observations from 10 students, as in the reference paper.
- **Between-student** Spearman correlations (one exam at a time, n = 10 per exam) between z-scored HR/EDA and grade
  (%): all six p-values are **≥ 0.328** (Midterm 1: HR ρ = −0.309, p = 0.385; EDA ρ = 0.345, p = 0.328 — Midterm 2:
  HR ρ = 0.293, p = 0.412; EDA ρ = −0.073, p = 0.841 — Final: HR ρ = 0.176, p = 0.627; EDA ρ = 0.030, p = 0.934).
  None reaches the conventional 0.05 threshold.
- **Within-student** repeated-measures correlations (across the three exams, n = 30 pairs, df = 19): HR_z
  r_rm = 0.200, p = 0.385; EDA_z r_rm = 0.204, p = 0.376. Neither is statistically significant.

## 8. What is and is not reproduced yet

**Reproduced / aligned so far:**
- Same dataset, same 10 students, same three exam sessions, same 30 student-exam structure.
- Same core signals of interest (HR and EDA); same general idea of summarizing signals per student/exam before
  relating them to grades.
- Conceptually similar goal: relating physiological stress to exam performance.
- **TEMP is now used** by the modelling pipeline (Person D, `src/features.py`/`src/model.py`), though not by the
  correlation notebook (`03_stress_vs_performance.ipynb`), which still only uses HR and EDA.
- **A predictive model is now implemented** (Person D): classification and regression models on EDA/HR/TEMP
  features (plus an extended RQ-3 feature set), with Leave-One-Student-Out evaluation. See Section 9 for how this
  compares to the paper's regression tree — it is an extension with a different evaluation protocol, not a
  reproduction of the paper's R²/RMSE.

**Not reproduced yet:**
- **TEMP is still not used in the correlation notebook** (`03_stress_vs_performance.ipynb`); only the modelling
  pipeline uses it.
- **No bootstrap resampling** and **no Welch ANOVA** (or equivalent) across sessions in the correlation notebook —
  that comparison lives in a separate notebook (`02_midterm_vs_final.ipynb`) and uses a different test (Wilcoxon).
- **No temporal (within-exam) analysis** of how signals evolve; we only use whole-exam averages (and, for the
  extended feature set, start-vs-end changes — still not a full time course).
- **Preprocessing differs:** our pipeline includes its own plausibility filtering, a Butterworth low-pass filter for
  EDA, 1-minute aggregation, exam-window cropping, and motion-based minute removal using the accelerometer. The
  paper's exact preprocessing steps are its own and are not guaranteed to match ours, so the per-student/per-exam
  summary values are not expected to be numerically identical even where the same raw signals are used.
- **The paper's exact regression tree (`rpart`, in-sample) is not reproduced.** We fit comparable but not
  identical models (logistic/linear regression, a shallow `sklearn` decision tree, dummy baselines) and
  deliberately evaluate them differently (Leave-One-Student-Out instead of in-sample) — see Section 9.

Given all of the above, our current correlation results should be read as an **independent, preliminary check**
using the same raw dataset — not as a reproduction of, or a direct comparison against, the paper's regression-tree
performance (R² = 0.78, RMSE = 10.27). The two analyses currently answer related but not identical questions with
different methods.

## 9. Predictive modelling comparison (Person D)

This section compares the paper's regression tree against the predictive modelling implemented in
[`src/model.py`](../src/model.py) / [`notebooks/05_modelling.ipynb`](../notebooks/05_modelling.ipynb), built on
Person C's feature table ([`src/features.py`](../src/features.py)).

**What we reproduce in spirit, not exactly:**
- The same input signals (EDA, HR, TEMP averages — our `paper` feature set) and the same general goal (predict
  exam grade from physiological features).
- A tree-based model (a shallow `sklearn.tree.DecisionTreeClassifier`, not R's `rpart`, and a classifier rather
  than a regression tree), alongside logistic/linear regression and dummy baselines the paper does not report.

**What differs, deliberately:**
- **Target type.** The paper predicts the continuous grade only. We predict both the continuous `Grade_pct`
  (regression, closer to the paper) and a binary high/low split (classification, our own extension — see below).
- **Evaluation protocol — the main difference.** The paper's R² = 0.78 / RMSE = 10.27 are computed **in-sample**
  (the tree is evaluated on the same 30 observations it was fit on). We evaluate with **Leave-One-Student-Out
  (LOSO)** cross-validation: every prediction is made for a student the model never trained on. We consider this
  a fairer test of whether physiological features generalize to a new student, as already flagged as a gap in
  Section 8 above, but it is why our numbers are **not comparable** to the paper's: an in-sample R² and an
  out-of-sample (LOSO) R² answer different questions and will typically favor the in-sample one even when the
  underlying signal is identical.
- **Classification target definition.** The paper has no classification target to compare against. Ours
  (`Grade_pct >= median of the training fold's Grade_pct`) is our own design choice, documented in `src/model.py`,
  not derived from the paper.
- **Feature set.** We additionally evaluate an `extended` feature set (RQ 3: SCR rate/amplitude, HRV-adjacent
  motion and temperature-trend features) that the paper does not use.
- **Significance testing of model performance.** The paper does not report a permutation test of its regression
  tree's predictive performance (its Welch ANOVA / bootstrap, Section 4-6 above, test *between-session signal
  differences*, not predictive accuracy). We implement a student-block permutation test of the LOSO statistics
  specifically (see `src/model.py`'s docstring for the full method); this has no counterpart to compare against in
  the paper.

**Result:** pooled LOSO R² is **below the dummy (mean-only) baseline** for linear regression on both feature sets,
and pooled classification balanced accuracy is close to chance; the permutation test does not reject the null in
any of the four classification/regression × feature-set combinations tested (all p ≥ 0.46). This points the
opposite way from the paper's reported R² = 0.78, which is consistent with — not contradicted by — the different
evaluation protocol: a model with no real generalizable signal can still fit an in-sample R² of 0.78 if it is
flexible enough relative to only 30 training points, which is a known risk with regression trees on datasets this
small. We cannot determine from our results alone whether the paper's tree would also lose most of its apparent
predictive power under LOSO, since the paper does not report that evaluation and we have not had access to the
paper's own code or fitted tree to test it ourselves.

## 10. Limitations to discuss

- **Small sample size:** 10 students and 30 student-exam observations in both the paper and our project severely
  limit statistical power; weak-to-moderate associations are unlikely to reach significance in either analysis.
  For the LOSO modelling in Section 9, this also means only 27 training rows per fold (fewer still for the
  `extended` feature set relative to its 10 features), and a permutation test resolution floor of about
  1/(300+1) ≈ 0.0033 since only 300 of 10! ≈ 3.6 million possible student-label permutations are sampled.
- **Observational data:** neither study manipulates stress experimentally; physiological signals reflect many
  factors besides exam-related stress (caffeine, sleep, posture, ambient temperature, baseline fitness), which
  cannot be fully disentangled from either dataset.
- **Preprocessing differences:** differences in filtering, artifact/motion removal, aggregation window, and
  normalization between the paper's pipeline and ours mean that even the same raw signals can produce different
  summary values, which limits how directly the two sets of numeric results can be compared.
- **TEMP is still not used in the correlation notebook** (only in the modelling pipeline, Section 9), so any
  comparison of that notebook's correlations against the paper's TEMP-based findings remains incomplete there.
- **Reporting nuance in the reference paper itself** (Section 6 above): the paper's own abstract/discussion
  conclusion of "no significant session differences" is not fully consistent with its reported Welch ANOVA p-value
  for HR, which should be kept in mind when citing the paper's conclusions.

## 11. References

> Amin, M. R., Wickramasuriya, D., & Faghih, R. T. (2022). A Wearable Exam Stress Dataset for Predicting Cognitive Performance in Real-World Settings (version 1.0.0). PhysioNet. https://doi.org/10.13026/kvkb-aj90

> Amin, M. R., Wickramasuriya, D., & Faghih, R. T. (2022). A Wearable Exam Stress Dataset for Predicting Cognitive Performance in Real-World Settings. In *2022 IEEE Healthcare Innovations and Point of Care Technologies (HI-POCT)*. https://doi.org/10.1109/HI-POCT54491.2022.9744065

> Kasap, A. K., & Kurt, B. (2025). Exploring the Correlation of Physiological Stress Signals with Student Exam Performance: A Preliminary Study. *Applied Psychophysiology and Biofeedback, 50*, 149–164. https://doi.org/10.1007/s10484-025-09685-2

> Bakdash, J. Z., & Marusich, L. R. (2017). Repeated Measures Correlation. *Frontiers in Psychology, 8*, 456. (Method used for the within-student repeated-measures correlation in `03_stress_vs_performance.ipynb`.)
