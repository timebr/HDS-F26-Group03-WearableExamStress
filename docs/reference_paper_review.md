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
dataset with a different (and currently simpler) pipeline:

| Aspect | Kasap & Kurt (2025) | `03_stress_vs_performance.ipynb` (current) |
|---|---|---|
| Physiological variables | EDA, HR, TEMP | EDA, HR (no TEMP) |
| Per-exam summary | One value per student/exam | One value per student/exam (HR, EDA, plus per-student z-scores `HR_z`, `EDA_z`) |
| Grade handling | Grades used as prediction target | Grades converted to percentage (final out of 200) and to a per-exam z-score ("relative grade") |
| Session comparison | Welch ANOVA + bootstrap (10,000 resamples) pairwise comparisons | Not performed (that comparison is instead the focus of [`02_midterm_vs_final.ipynb`](../notebooks/02_midterm_vs_final.ipynb), which uses a Wilcoxon signed-rank test, not ANOVA/bootstrap) |
| Temporal analysis | Yes, signal evolution within an exam | Not performed |
| Association with grades | Correlation analysis + regression tree | Spearman correlation (between students, one exam at a time) and repeated-measures correlation (within students, across exams) |
| Predictive model | Regression tree (`rpart`), R² = 0.78, RMSE = 10.27 | No predictive model implemented |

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

**Not reproduced yet:**
- **TEMP is not used.** The paper's regression tree splits on TEMP and EDA specifically; without TEMP, we cannot
  reproduce that model's structure.
- **No regression tree (or any predictive model).** We currently only test for correlation/association; we do not
  fit a model analogous to the paper's `rpart` tree, so we have no R²/RMSE of our own to compare against the
  paper's 0.78/10.27.
- **No bootstrap resampling** and **no Welch ANOVA** (or equivalent) across sessions in this notebook — that
  comparison lives in a separate notebook (`02_midterm_vs_final.ipynb`) and uses a different test (Wilcoxon).
- **No temporal (within-exam) analysis** of how signals evolve; we only use whole-exam averages.
- **Preprocessing differs:** our pipeline includes its own plausibility filtering, a Butterworth low-pass filter for
  EDA, 1-minute aggregation, exam-window cropping, and motion-based minute removal using the accelerometer. The
  paper's exact preprocessing steps are its own and are not guaranteed to match ours, so the per-student/per-exam
  summary values are not expected to be numerically identical even where the same raw signals are used.
- **No leave-one-student-out validation.** The reference paper does not describe a leave-one-student-out (or
  comparable subject-level held-out) validation of its regression tree. This is relevant because our group has
  discussed using leave-one-student-out validation for any predictive model we build; the paper gives us no
  directly comparable benchmark for that specific validation scheme, so if/when we implement it, it will be an
  extension beyond what is reported here, not a reproduction of a paper result.

Given all of the above, our current correlation results should be read as an **independent, preliminary check**
using the same raw dataset — not as a reproduction of, or a direct comparison against, the paper's regression-tree
performance (R² = 0.78, RMSE = 10.27). The two analyses currently answer related but not identical questions with
different methods.

## 9. Limitations to discuss

- **Small sample size:** 10 students and 30 student-exam observations in both the paper and our project severely
  limit statistical power; weak-to-moderate associations are unlikely to reach significance in either analysis.
- **Observational data:** neither study manipulates stress experimentally; physiological signals reflect many
  factors besides exam-related stress (caffeine, sleep, posture, ambient temperature, baseline fitness), which
  cannot be fully disentangled from either dataset.
- **Preprocessing differences:** differences in filtering, artifact/motion removal, aggregation window, and
  normalization between the paper's pipeline and ours mean that even the same raw signals can produce different
  summary values, which limits how directly the two sets of numeric results can be compared.
- **No TEMP yet in our pipeline**, so any future comparison of a regression tree built on our data against the
  paper's tree is incomplete until TEMP is incorporated.
- **Reporting nuance in the reference paper itself** (Section 6 above): the paper's own abstract/discussion
  conclusion of "no significant session differences" is not fully consistent with its reported Welch ANOVA p-value
  for HR, which should be kept in mind when citing the paper's conclusions.
- **No leave-one-student-out benchmark available** from the reference paper for our planned validation approach, as
  noted in Section 8.

## 10. References

> Amin, M. R., Wickramasuriya, D., & Faghih, R. T. (2022). A Wearable Exam Stress Dataset for Predicting Cognitive Performance in Real-World Settings (version 1.0.0). PhysioNet. https://doi.org/10.13026/kvkb-aj90

> Amin, M. R., Wickramasuriya, D., & Faghih, R. T. (2022). A Wearable Exam Stress Dataset for Predicting Cognitive Performance in Real-World Settings. In *2022 IEEE Healthcare Innovations and Point of Care Technologies (HI-POCT)*. https://doi.org/10.1109/HI-POCT54491.2022.9744065

> Kasap, A. K., & Kurt, B. (2025). Exploring the Correlation of Physiological Stress Signals with Student Exam Performance: A Preliminary Study. *Applied Psychophysiology and Biofeedback, 50*, 149–164. https://doi.org/10.1007/s10484-025-09685-2

> Bakdash, J. Z., & Marusich, L. R. (2017). Repeated Measures Correlation. *Frontiers in Psychology, 8*, 456. (Method used for the within-student repeated-measures correlation in `03_stress_vs_performance.ipynb`.)
