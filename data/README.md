# Wearable Exam Stress

## Health Data Science — Fall 2026

### Group members

- Tim Eberle
- Luca Medina Stancioli
- Zhen Ming Terence Tng

## Project description

This project will investigate whether physiological data collected from wearable devices can provide information about
stress and academic performance during university exams. The dataset contains measurements from students wearing an
Empatica E4 wristband during real exams, including heart rate, electrodermal activity (EDA), skin temperature, and
movement. These measurements will be analysed to identify patterns of physiological stress and explore whether they are
related to students' exam results.

## Paper we reproduce

**Main paper:** Kasap, A. K., & Kurt, B. (2025). Exploring the Correlation of Physiological Stress Signals with Student
Exam Performance: A Preliminary Study. *Applied Psychophysiology and Biofeedback*, 50, 149–164.
https://doi.org/10.1007/s10484-025-09685-2 (open access, CC BY 4.0)

They use this exact dataset, average EDA, HR and skin temperature per student and exam, compare the three exams
(Kruskal–Wallis / ANOVA), correlate the signals with each other and with the grade, and fit a regression tree that
predicts the grade (reported R² = 0.78, evaluated on the same data it was trained on).
## Main research question

**Is there an association between physiological stress measured by wearable sensors during an exam and students' exam
performance?**

We look at this question from two complementary angles, both explored in [`notebooks/03_stress_vs_performance.ipynb`](notebooks/03_stress_vs_performance.ipynb):

- **Between students** (one exam at a time): do the students who were more stressed during a given exam get higher or
  lower grades than their classmates in that same exam?
- **Within students** (across the three exams): does a student perform differently in the exams where their own
  stress is above their own personal average, compared to their other exams?

As a secondary analysis, we also compare stress levels between the shorter midterms (1.5 h) and the longer final exam
(3 h) — see [`notebooks/02_midterm_vs_final.ipynb`](notebooks/02_midterm_vs_final.ipynb):

Does a student's average physiological stress level (measured via Heart Rate and Electrodermal Activity) differ significantly between a short exam (Midterm, 1.5 hrs) and a long exam (Final Exam, 3 hrs)?

**Dataset paper (cite as well):** Amin, M. R., Wickramasuriya, D. S., & Faghih, R. T. (2022). A Wearable Exam Stress
Dataset for Predicting Grades using Physiological Signals. *2022 IEEE Healthcare Innovations and Point of Care
Technologies (HI-POCT)*. https://ieeexplore.ieee.org/abstract/document/9744065

## Research questions

1. **Reproduction:** Do average EDA, HR and skin temperature differ between Midterm 1, Midterm 2 and the Final, and
   how are they related to each other and to the grade? (Compare with Kasap & Kurt's tests and correlations.)
2. **Reproduction with honest evaluation:** Can a decision tree on per-exam EDA, HR and temperature predict a student's
   grade? We refit models in the same spirit as the paper's tree (plus logistic/linear regression and dummy
   baselines), then evaluate them with leave-one-student-out cross-validation to see how much predictive power
   holds on unseen students, instead of the paper's in-sample R² = 0.78. See
   [`notebooks/05_modelling.ipynb`](notebooks/05_modelling.ipynb) and
   ["Predictive modelling results (Person D)"](#predictive-modelling-results-person-d) below.
3. **Extension:** Do richer physiological features (EDA peaks and tonic level, heart rate variability from IBI,
   change from the start to the end of the exam) give better predictions than the plain averages? Extracted in
   [`src/features.py`](src/features.py) / [`notebooks/04_features.ipynb`](notebooks/04_features.ipynb) and
   compared against the plain averages in the modelling results below.

Earlier exploratory questions (midterm presentation, notebooks 02 and 03): is the long final more stressful than the
short midterms, and is stress associated with exam performance?

## Reference study and reproduction target

Beyond the original dataset paper above, we selected a second, more recent study as a **reference/reproduction target**
for our own analysis:

> Kasap, A. K., & Kurt, B. (2025). Exploring the Correlation of Physiological Stress Signals with Student Exam
> Performance: A Preliminary Study. *Applied Psychophysiology and Biofeedback, 50*, 149–164.
> DOI: [10.1007/s10484-025-09685-2](https://doi.org/10.1007/s10484-025-09685-2)

**Why this paper fits our project:** it analyses the exact same *Wearable Exam Stress* dataset (Amin et al., 2022),
with the same 10 students and the same three exam sessions (Midterm 1, Midterm 2, Final), and asks essentially the
same question we do — whether physiological stress signals relate to exam performance. This makes it a natural
benchmark for our own methodology and results, rather than a study we have to adapt from a different population or
dataset.

**Signals analysed in the paper:** electrodermal activity (EDA), heart rate (HR), and skin temperature (TEMP).

**Methods used in the paper:**
- One stress value per student and exam, built from signal averages (mirroring our own per-student/per-exam
  aggregation step).
- Hypothesis tests (e.g., Welch ANOVA) comparing physiological signals across the three exam sessions.
- Bootstrap resampling (10,000 resamples) to obtain more robust pairwise comparisons between sessions.
- A temporal analysis of how signals evolve over the course of an exam.
- Correlation analysis between physiological signals and exam grades.
- A regression tree (`rpart`, in R) to predict exam grades from the physiological features.

**Published results:** the regression tree achieves **R² = 0.78** and **RMSE = 10.27** on grade prediction, with
**TEMP and EDA** selected as the tree's splitting variables (HR does not appear in the final tree).

**Relationship to our work:** our current [`notebooks/03_stress_vs_performance.ipynb`](notebooks/03_stress_vs_performance.ipynb)
is an **initial, related analysis** — it uses the same dataset and some of the same ideas (per-student/per-exam
aggregation, correlation with grades) — but it does **not yet reproduce** the Kasap & Kurt (2025) regression-tree
model or its reported R²/RMSE. See
["Preliminary results and comparison with the reference study"](#preliminary-results-and-comparison-with-the-reference-study)
below, and [`docs/reference_paper_review.md`](docs/reference_paper_review.md) for a detailed, section-by-section
comparison.

## Dataset

- **Title:** A Wearable Exam Stress Dataset for Predicting Cognitive Performance in Real-World Settings
- **URL:** [https://physionet.org/content/wearable-exam-stress/1.0.0/](https://physionet.org/content/wearable-exam-stress/1.0.0/)
- **Database Slug:** `wearable-exam-stress`
- **Version:** 1.0.0
- **Access Type:** Open Access
- **Signals/Modalities:** EDA, HR, TEMP, ACC, BVP, IBI
- **Participants/Records:** N = 10 students across 3 exam sessions (Midterm 1, Midterm 2, Final).

## Project status

Work in progress.

## Repository structure

```
data/            dataset goes here (not in git); data/README.md explains how to get it
notebooks/       analysis notebooks (02, 03 = midterm presentation analyses; 04 = feature
                 extraction, Person C; 05 = predictive modelling, Person D)
notebooks/archive/  early exploration, kept for reference
presentations/   slide decks exported from the notebooks
src/             reusable code: download_data.py, data_loader.py, preprocessing.py,
                 features.py, model.py, run_pipeline.py
docs/            detailed write-ups (e.g. reference_paper_review.md)
results/         tables generated by src/run_pipeline.py (not in git)
figures/         figures generated by src/run_pipeline.py (not in git)
requirements.txt Python packages needed
Dockerfile       container image that runs the pipeline
```

## Suitability & Limitations
- **Suitability:** This dataset provides continuous, multimodal physiological recordings collected via wrist-worn sensors during real-world college exams. Because it connects real-world stress dynamics directly to quantitative academic performance metrics (exam grades), it offers a rich foundation for analyzing physiological stress responses outside controlled laboratory settings.
- **Limitations:** The dataset contains data from only 10 participants, limiting statistical power and generalizability. Additionally, as real-world wearable data, the signals contain motion artifacts that require pre-processing and signal filtering.

## Cohort & Annotation Preparation (Data Structure)
Before extracting features, we have defined our data hierarchy as follows:
- **Participant Identifiers:** Folders named `S1` through `S10`.
- **Record Identifiers:** Subfolders `Midterm 1`, `Midterm 2`, and `Final`.
- **Signals/Channels Used:** Continuous physiological signals from the CSV files, primarily `EDA.csv` (Electrodermal Activity) and `HR.csv` (Heart Rate).
- **Annotation/Target Source:** The target variables (grades) are sourced from `StudentGrades.txt`.

## Getting Started (How to load the data)
**Important:** Do NOT commit the raw `.csv` or `.zip` files to this repository. The uncompressed dataset is over 80 MB. 

### Run locally

1. Clone this repository and open a terminal in the project root.
2. Create/activate a Python 3.11+ environment and install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Download the dataset (fetches and extracts it into a local `data/` directory, which is ignored by Git):
   ```bash
   python src/download_data.py
   ```
4. Explore the data and the analysis in the Jupyter notebooks, for example:
   - [`notebooks/02_midterm_vs_final.ipynb`](notebooks/02_midterm_vs_final.ipynb) — compares stress between the
     shorter midterms and the longer final exam.
   - [`notebooks/03_stress_vs_performance.ipynb`](notebooks/03_stress_vs_performance.ipynb) — the main correlation
     analysis for the research question above (between- and within-student associations between stress and grades).
   - [`notebooks/04_features.ipynb`](notebooks/04_features.ipynb) — builds the physiological feature table
     (Person C; needs `neurokit2`, takes about 20 seconds).
   - [`notebooks/05_modelling.ipynb`](notebooks/05_modelling.ipynb) — predictive modelling and evaluation on that
     feature table (Person D; LOSO cross-validation, see
     ["Predictive modelling results (Person D)"](#predictive-modelling-results-person-d) below). Takes 1-2 minutes,
     almost all of it the permutation test.
5. Alternatively, run the whole pipeline (download if needed, load, preprocess, extract features, fit and
   evaluate models) non-interactively:
   ```bash
   python src/run_pipeline.py
   ```
   See ["Pipeline stages"](#pipeline-stages) below for what each stage writes and how to skip the slower ones
   (`--skip-features`, `--skip-model`, `--permutations N`).

### Run with Docker

The dataset is never baked into the image; mount a local folder instead (the container will download the data
into it on first run if empty).

```bash
docker build -t wearable-exam-stress .
docker run --rm \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/results:/app/results" \
  -v "$(pwd)/figures:/app/figures" \
  wearable-exam-stress
```

On Windows PowerShell, replace `$(pwd)` with `${PWD}`. Pass extra arguments to `run_pipeline.py` (e.g.
`--skip-download`) after the image name.

## Pipeline stages

`src/run_pipeline.py` orchestrates every stage of the project end to end, without needing any notebook to be run
by hand:

1. **Data availability** — finds the local dataset or downloads it via `src/download_data.py`.
2. **Loading** — reads raw HR, EDA, ACC and grades via `src/data_loader.py`.
3. **Preprocessing** — cleans HR/EDA, bins into 1-minute windows, removes high-motion minutes, crops to the exam
   window, and z-scores per student, via `src/preprocessing.py` (the same steps as
   [`notebooks/03_stress_vs_performance.ipynb`](notebooks/03_stress_vs_performance.ipynb)). Saves
   `results/preprocessed_summary.csv` and `figures/grades_sanity_check.png`.
4. **Feature extraction (Person C)** — EDA tonic/phasic decomposition and skin-conductance responses, heart-rate
   variability from IBI, temperature trend, motion, via `src/features.py` (also documented in
   [`notebooks/04_features.ipynb`](notebooks/04_features.ipynb)). Saves `results/features.csv` (30 rows, one per
   student and exam).
5. **Predictive modelling and evaluation (Person D)** — classification (logistic regression / decision tree /
   dummy) and regression (linear / dummy) on the extracted features, evaluated with Leave-One-Student-Out
   cross-validation, plus a permutation test, via `src/model.py` (also documented in
   [`notebooks/05_modelling.ipynb`](notebooks/05_modelling.ipynb)). Saves `results/model_*.csv` and
   `figures/model_*.png`. See ["Predictive modelling results (Person D)"](#predictive-modelling-results-person-d)
   below for a summary and `src/model.py`'s module docstring for the full methodology (target definition, LOSO
   design, metrics, permutation test).

Stages 4-5 need `neurokit2` and `scikit-learn` (already in `requirements.txt`) and take 1-2 minutes, almost all of
it the permutation test; skip them with `--skip-features` (stop after stage 3) or `--skip-model` (run feature
extraction, skip modelling), or reduce the permutation count with `--permutations N` (default 300). Stages 4-5
always use the full 10-student, 3-exam dataset regardless of `--students`/`--sessions`, since LOSO and the
permutation test need every student.

The project's correlation-based statistical analysis (Spearman and repeated-measures correlations) lives in
[`notebooks/03_stress_vs_performance.ipynb`](notebooks/03_stress_vs_performance.ipynb) and is summarized below and in
[`docs/reference_paper_review.md`](docs/reference_paper_review.md); `run_pipeline.py` does not reproduce or alter
those results.

## Preliminary results and comparison with the reference study

This section summarizes what we have actually found so far in
[`notebooks/03_stress_vs_performance.ipynb`](notebooks/03_stress_vs_performance.ipynb), and how it compares to the
Kasap & Kurt (2025) reference study described above. A more detailed write-up is in
[`docs/reference_paper_review.md`](docs/reference_paper_review.md).

**Data used.** After preprocessing, the notebook builds **30 student-exam observations** (10 students × 3 exam
sessions: Midterm 1, Midterm 2, Final), each with one averaged HR and EDA value per student per exam.

**Between-student correlations** (Spearman ρ, one exam at a time, n = 10 per exam): none of the six correlations
between stress (HR or EDA, z-scored per student) and grade reaches statistical significance; all six p-values are
**≥ 0.328** (ranging up to 0.934), and the sign of the association is inconsistent across exams.

**Within-student correlation** (repeated-measures correlation across the three exams, n = 30 pairs, df = 19):
- HR (z-scored): r_rm = **0.200**, p = **0.385**
- EDA (z-scored): r_rm = **0.204**, p = **0.376**

**Current conclusion:** with this preprocessing and these methods, we find **no statistically significant
association** between physiological stress (HR or EDA) and exam performance, either between students or within
students. This does not rule out a real but small/moderate effect — with only 10 students, the tests have limited
power to detect anything below a fairly strong correlation.

**Comparison with Kasap & Kurt (2025):**

| Aspect | Kasap & Kurt (2025) | This project (current state) |
|---|---|---|
| Dataset | Same *Wearable Exam Stress* dataset (Amin et al., 2022), 10 students, 3 exams | Same dataset, same 10 students, same 3 exams |
| Physiological variables | EDA, HR, and TEMP | This notebook (correlations): EDA and HR only. The modelling pipeline (Person D, below) also uses TEMP, plus EDA/HR/TEMP-derived extras |
| Grade handling | Grades used as-is for prediction target | Grades converted to percentage (final is out of 200) and to a per-exam z-score ("relative grade") here; the modelling pipeline uses the percentage directly (regression) or a training-fold median split of it (classification) |
| Association analysis | Hypothesis tests (e.g., Welch ANOVA) across sessions, bootstrap (10,000 resamples) for pairwise comparisons, temporal analysis, correlation with grades | Spearman correlation (between students) and repeated-measures correlation (within students); no bootstrap or temporal analysis |
| Predictive model | Regression tree (`rpart`), **R² = 0.78, RMSE = 10.27**, evaluated in-sample, splits on TEMP and EDA | Implemented separately (Person D, below) with Leave-One-Student-Out evaluation instead of in-sample |
| Current conclusion | Physiological signals show predictive value for grades via the regression tree, despite reporting no significant *between-session* differences in the discussion | No significant correlation found between stress and performance with the current methods |

**This is not yet a direct reproduction.** The table above shows that our current notebook and the reference paper
differ in the variables used here (no TEMP in this notebook), in the statistical methods (no bootstrap, no temporal
analysis), and in preprocessing choices (our own filtering, motion removal, and per-student z-scoring, which are not
identical to the paper's pipeline). We have **not** reproduced the published regression-tree model's exact R²/RMSE
under its own in-sample evaluation, and our correlation-based results should not be read as confirming or
contradicting those specific published numbers — they come from different methods applied to the same raw data. See
[`docs/reference_paper_review.md`](docs/reference_paper_review.md) for the full discussion of what is and is not
reproduced yet, and the next section for the predictive-modelling comparison specifically.

## Predictive modelling results (Person D)

[`src/model.py`](src/model.py) (documented end to end in its module docstring; presented in
[`notebooks/05_modelling.ipynb`](notebooks/05_modelling.ipynb)) fits classification (dummy / logistic regression /
decision tree) and regression (dummy / linear regression) models on Person C's feature table
([`src/features.py`](src/features.py)), evaluated with **Leave-One-Student-Out (LOSO)** cross-validation: every
model is tested only on a student it never trained on. Two feature sets are compared: `paper` (`eda_mean`,
`hr_mean`, `temp_mean`, matching Kasap & Kurt) and `extended` (adds EDA/HR/TEMP/motion features from RQ 3).

**Classification target** (our own extension — the paper has no classification target): `Grade_pct >= median of
the training fold's Grade_pct`, with the threshold recomputed from the 27 training rows in every LOSO fold so it
cannot leak from the held-out student. Because it is recomputed per fold, the numeric cutoff is **not one
universal threshold** — it varies slightly from fold to fold (77.0–78.5 across the 10 students in this dataset).
"High" and "low" performance are therefore defined relative to each fold's own training data, not to a single
fixed grade line applied across all 30 rows; see `_classification_target` in `src/model.py` for the exact logic.
**Regression target:** `Grade_pct` directly.

**Results (pooled over all 30 out-of-fold LOSO predictions):**

| Feature set | Classification (balanced accuracy / ROC-AUC) | Regression (R²) vs. dummy baseline |
|---|---|---|
| `paper` (3 features) | logreg 0.496, tree 0.562, dummy 0.500 / AUC 0.607 (logreg) | linreg **−0.339** vs. dummy −0.146 |
| `extended` (10 features) | logreg 0.527, tree 0.402, dummy 0.500 / AUC 0.616 (logreg) | linreg **−1.429** vs. dummy −0.146 |

A **student-block permutation test** (300 permutations, seed 42; permutes which student's grades go with which
student's features, keeping each student's three exams together — see `src/model.py` for the full rationale)
found none of the four results (2 feature sets × classification/regression) significant: p = 0.641 and 0.492 for
classification (balanced accuracy, logistic regression), p = 0.462 and 0.761 for regression (R², linear
regression).

**Conclusion:** no classifier beats chance and no regressor beats the dummy mean-only baseline once evaluated on
held-out students, for either feature set. This is **consistent with** the correlation-based finding above (no
significant association between stress and performance) and **not comparable to** the paper's in-sample R² = 0.78,
since that number was never evaluated on held-out students. See
[`notebooks/05_modelling.ipynb`](notebooks/05_modelling.ipynb) for the full results (fold-level tables, ROC/confusion
plots, decision tree, coefficients, permutation null distributions) and its final section for a complete discussion
of the limitations (sample size, the `extended` set's higher overfitting risk, the permutation test's resolution
floor of about 1/301, and why the classification target is our own choice rather than the paper's).

## References & Citation

**Dataset:**
> Amin, M. R., Wickramasuriya, D., & Faghih, R. T. (2022). A Wearable Exam Stress Dataset for Predicting Cognitive Performance in Real-World Settings (version 1.0.0). PhysioNet. [https://doi.org/10.13026/kvkb-aj90](https://doi.org/10.13026/kvkb-aj90)

**Original dataset study:**
> Amin, M. R., Wickramasuriya, D., & Faghih, R. T. (2022). A Wearable Exam Stress Dataset for Predicting Cognitive Performance in Real-World Settings. In *2022 IEEE Healthcare Innovations and Point of Care Technologies (HI-POCT)*. [https://doi.org/10.1109/HI-POCT54491.2022.9744065](https://doi.org/10.1109/HI-POCT54491.2022.9744065)

**Reference study selected for comparison:**
> Kasap, A. K., & Kurt, B. (2025). Exploring the Correlation of Physiological Stress Signals with Student Exam Performance: A Preliminary Study. *Applied Psychophysiology and Biofeedback, 50*, 149–164. [https://doi.org/10.1007/s10484-025-09685-2](https://doi.org/10.1007/s10484-025-09685-2)
