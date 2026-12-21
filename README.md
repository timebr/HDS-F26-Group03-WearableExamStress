# Wearable Exam Stress

Health Data Science, Fall 2026 · Group 3

**Group members:** Tim Eberle, Luca Medina Stancioli, Zhen Ming Terence Tng

Can physiological stress measured by a wristband during a real exam tell us anything about how well a student does
on that exam? We reproduce the analysis of Kasap & Kurt (2025) on the PhysioNet *Wearable Exam Stress* dataset and
re-evaluate their predictive model on students it has never seen.

## Paper and dataset

**Paper we reproduce:** Kasap, A. K., & Kurt, B. (2025). Exploring the Correlation of Physiological Stress Signals
with Student Exam Performance: A Preliminary Study. *Applied Psychophysiology and Biofeedback, 50*, 149–164.
[doi:10.1007/s10484-025-09685-2](https://doi.org/10.1007/s10484-025-09685-2) (open access, CC BY 4.0).
They average EDA, heart rate (HR) and skin temperature (TEMP) per student and exam, compare the three exams, correlate
the signals with the grade, and fit a regression tree that predicts the grade with **R² = 0.78, RMSE = 10.27**,
evaluated on the same data it was trained on.

**Why this paper:** as far as we found, it is the most directly comparable published analysis of this exact dataset:
the same 10 students, the same three exams, the same raw signals, and almost the same research question. Because it
starts from the same raw data, it is a natural benchmark for our own preprocessing and analysis choices.

**Dataset:** [A Wearable Exam Stress Dataset for Predicting Cognitive Performance in Real-World
Settings](https://physionet.org/content/wearable-exam-stress/1.0.0/), PhysioNet, version 1.0.0, open access.
Empatica E4 recordings (EDA, HR, TEMP, ACC, BVP, IBI) from 10 students during two midterms (1.5 h) and a final
(3 h), plus their grades. The raw data are not in this repository; see [`data/README.md`](data/README.md) for access,
licence and folder layout.

## Research questions

1. **Association:** Is physiological stress (HR, EDA) during an exam associated with the grade, between students
   (one exam at a time) and within students (across their three exams)?
2. **Prediction, evaluated honestly:** Can a model on per-exam EDA, HR and TEMP predict a student's grade? We refit
   a tree like the paper's, then evaluate it with leave-one-student-out cross-validation against simple baselines.
3. **Extension:** Do richer features (SCR peaks, tonic EDA, heart rate spread and change, temperature trend, motion) predict better
   than plain averages?

Secondary analysis: is the long final more stressful than the short midterms?

## Methods

| Step | What we do | Code |
|---|---|---|
| Loading | All E4 signals and grades; grades converted to % of the maximum (the final is out of 200) | `src/data_loader.py` |
| Preprocessing | Plausibility checks, EDA low-pass filter, 1-minute bins, removal of high-motion minutes, cropping to the exam window, per-student z-scoring | `src/preprocessing.py` (z-scoring: `src/run_pipeline.py`, notebooks 02/03) |
| Features | One row per student and exam: EDA mean, tonic level and SCR peaks (NeuroKit2), HR mean/std/change, TEMP mean and slope, motion | `src/features.py`, `notebooks/04_features.ipynb` |
| Association | Spearman correlation between students, repeated-measures correlation within students, Wilcoxon test midterm vs final | `src/association.py`, `notebooks/02_*.ipynb`, `notebooks/03_*.ipynb` |
| Models | Target: grade above or below the median ("high"/"low"). Logistic Regression (with StandardScaler in a Pipeline), a Decision Tree (max depth 3), and a baseline that always predicts the most common class | `src/model.py` |
| Evaluation | Leave-one-student-out: each student is the test set once, so the 3 exams of a student are never split between training and test. The median and the scaling are fit on the training students only. Confusion matrix, accuracy, sensitivity, specificity, ROC-AUC | `src/model.py`, `notebooks/05_modelling.ipynb` |
| Paper comparison | A regression tree like the paper's, scored with R² on its training data and on held-out students | `src/model.py` |

## Results

**Secondary analysis: is the long final more stressful than the short midterms?**(`notebooks/02_midterm_vs_final.ipynb`, Wilcoxon signed-rank test, 10 students)
 No clear difference in stress between the short midterms and the long final. Heart rate was lower in the final for 9 of 10 students, but not significantly (p = 0.08); EDA was mixed (p = 0.63). Stress was highest in the first minutes of every exam (time-course plot in `notebooks/02_midterm_vs_final.ipynb`).

**Association (RQ 1)** (`notebooks/03_stress_vs_performance.ipynb`, 30 student-exam observations). None of the six
between-student correlations of HR or EDA with grade is significant (all p ≥ 0.33, with inconsistent signs). Within
students, r_rm = 0.20 for HR (p = 0.39) and 0.20 for EDA (p = 0.38). With only 10 students, a small or moderate
effect cannot be ruled out.

**Prediction (RQ 2)** (`notebooks/05_modelling.ipynb`, all 30 exams predicted with leave-one-student-out, paper features):

| Model | Accuracy | Sensitivity | Specificity | ROC-AUC |
|---|---|---|---|---|
| Baseline (always "high") | 0.53 | 1.00 | 0.00 | 0.50 |
| Logistic Regression | 0.50 | 0.56 | 0.43 | 0.61 |
| Decision Tree | 0.57 | 0.56 | 0.57 | 0.60 |

Neither model is clearly better than the baseline, so the features cannot tell whether a new student gets a high or a
low grade. 

**Extended features (RQ 3). (`notebooks/05_modelling.ipynb`)** The richer features do not help. Logistic Regression stays about the same (accuracy
0.53, ROC-AUC 0.62), and the Decision Tree gets clearly worse (accuracy 0.30, ROC-AUC 0.26). The paper-style
regression tree drops from R² = −0.76 to −1.75 on held-out students. With 10 features and only 27 training rows per
fold, the trees overfit more easily, so more features without real signal make predictions worse, not better.

**Paper's regression tree:** our tree reaches **R² = 0.78 on its training data**, the same as the paper, but **R² = −0.76 on held-out students**. On held-out students even guessing the training students' average grade gets R² = −0.15 (leaving out a strong student lowers the training average and vice versa), so −0.15 is the bar a useful model has to beat instead of 0, and the tree is clearly below it. Lastly,the paper's high R² comes from scoring the tree on the data it was trained on.

| | R² on training data | R² on held-out students |
|---|---|---|
| Kasap & Kurt (2025), `rpart` tree | 0.78 | not reported |
| Our tree (`scikit-learn`), paper features | 0.78 | −0.76 |
| Our tree (`scikit-learn`), extended features | 0.79 | −1.75 |
| Baseline: guess the training students' average | 0.00 | −0.15 |


**Comparison with the paper.** We reproduce the paper's fit on the training data (R² = 0.78), but not its conclusion
that the signals predict grades. Other differences:

- **Session comparison:** the paper compares the three exams with ANOVA (HR, TEMP) or Kruskal–Wallis (EDA), with
  Games-Howell or Dunn post hoc tests, and checks these with Bonferroni-corrected bootstrap pairwise comparisons
  (10,000 resamples). Neither approach finds a significant difference between sessions in any signal. We compare the
  midterms with the final using a Wilcoxon signed-rank test (`notebooks/02_midterm_vs_final.ipynb`), which suits
  paired data from only 10 students, and also find no significant difference (HR p = 0.08, EDA p = 0.63).
- **Tree splits:** the paper's tree splits on TEMP (< 28 °C) and then EDA (≥ 0.19); HR does not appear in it. Our
  trees fitted on all 30 exams split first on heart rate (`hr_mean`), with temperature second and EDA least important
  (classifier shown in `figures/model_tree_paper.png`). With only 30 rows, small changes in preprocessing can change
  which variable a tree picks. The paper scores its tree only on the data it was trained on; when we score our
  version on held-out students, R² = −0.76, worse than guessing the mean grade (−0.15).
- **Preprocessing and software:** we low-pass filter EDA, drop high-motion minutes and z-score each student's
  signals for the session tests. The paper describes no filtering, motion removal or normalisation and averages the
  raw signals per student and exam. We use `scikit-learn` instead of R's `rpart`.
- **Not reproduced:** the bootstrap analysis, and the paper's within-exam test (Kruskal–Wallis or ANOVA across the
  beginning, middle and end of each exam). Notebook 02 plots how HR and EDA change over each exam but does not test
  it.

## Limitations

- **Sample size:** 10 students and 30 exams. Every test has low power, and one student moves accuracy by 10 points.
- **Bias and fairness:** the dataset has no information on age, sex or other subgroups, so we cannot check whether
  the models work equally well for different groups (Lecture 9). It is one course, one cohort and one wristband
  model, so the results may not hold for other students, exams or devices.
- **Signal quality:** wrist EDA and HR are sensitive to motion and sensor contact.
- **No automatic feature extraction:** we did not use tsfresh. It creates hundreds of features per signal, and with
  only 30 exams (27 training rows per fold) the models would overfit even more; our 10 extended features already do
  worse than the paper's 3. We chose a few features with a clear physiological meaning instead.
- **No causal claims:** coefficients and tree splits describe association in this sample only.

## How to reproduce

**Locally** (Python 3.12 or newer):

```bash
pip install -r requirements.txt
python src/download_data.py           # downloads and unpacks the dataset into data/ (about 80 MB)
python src/run_pipeline.py            # all steps, about 1 minute
```

The pipeline runs data download, loading, preprocessing, statistical tests, feature extraction and modelling, and
writes tables to `results/` and figures to `figures/`. `--skip-features` stops after preprocessing and the statistical
tests, and `--skip-model` after feature extraction. The notebooks in `notebooks/` walk through the same steps with
commentary; run them from the `notebooks/` folder.

The pipeline prints these results to the console and saves them as CSV files:

| Result | Notebook | Saved to |
|---|---|---|
| Midterms vs final: Wilcoxon signed-rank test of HR and EDA (whole exam and first 90 min) | 02 | `results/midterm_vs_final.csv` |
| Stress vs grade between students: Spearman per exam, z-scored and raw HR/EDA | 03 | `results/association_spearman.csv` |
| Stress vs grade within students: repeated-measures correlation of HR_z and EDA_z | 03 | `results/association_rm_corr.csv` |
| Prediction: accuracy, sensitivity, specificity, ROC-AUC per model | 05 | `results/model_metrics_paper.csv`, `results/model_metrics_extended.csv` |
| Paper-style regression tree R² (training data, held-out students) and the mean-grade baseline R² | 05 | `results/model_paper_tree_r2_paper.csv`, `results/model_paper_tree_r2_extended.csv` |

Per-exam predictions are in `results/model_predictions_*.csv`, the feature table in `results/features.csv`, and the
per-student/exam HR, EDA and grade summary in `results/preprocessed_summary.csv`.

**With Docker** (the dataset is downloaded into the mounted `data/` folder on first run, never into the image):

```bash
docker build -t wearable-exam-stress .
docker run --rm -v "$(pwd)/data:/app/data" -v "$(pwd)/results:/app/results" \
  -v "$(pwd)/figures:/app/figures" wearable-exam-stress
```

On Windows PowerShell, use `${PWD}` instead of `$(pwd)`. Pipeline options go after the image name.

## Repository structure

```
data/               dataset goes here (not in git); README.md explains how to get it
src/                reusable code: download_data, data_loader, preprocessing, association, features, model, run_pipeline
notebooks/          02 midterm vs final, 03 stress vs grades, 04 features, 05 modelling
presentations/      slide decks exported from the notebooks
results/, figures/  generated by src/run_pipeline.py (not in git)
requirements.txt    Python packages
Dockerfile          container image that runs the pipeline
```


## Contributions
| Member | Main contributions |
|---|---|
| Tim Eberle | Selected the dataset and set up the repository; wrote the data loading and preprocessing (`src/data_loader.py`, `src/preprocessing.py`) and the midterm analyses with their slides (`notebooks/02_*`, `notebooks/03_*`); planned and split the remaining work after the midterm; built the feature extraction (`src/features.py`, `notebooks/04_features.ipynb`); reviewed the modelling, added leakage checks to the leave-one-student-out evaluation and simplified `src/model.py`; final cleanup of the code and README |
| Luca Medina Stancioli | Selected and justified the reference paper for reproduction and wrote the methodology comparison with the paper (README "**Paper and Dataset**" and "**Comparision with the paper**"); reorganized the repository into `src/`, set up `requirements.txt`, and built the Docker image and `run_pipeline.py` orchestration |
| Zhen Ming Terence Tng | Built the prediction models (`src/model.py`, `notebooks/05_modelling.ipynb`): Logistic Regression and Decision Tree classifiers for high vs. low grade, tested with leave-one-student-out cross-validation against a majority-class baseline, and reported with accuracy, sensitivity, specificity, ROC-AUC, confusion matrices and ROC curves. Rebuilt the paper's regression tree and showed that its R² = 0.78 only holds on the training data (about −0.76 on held-out students). Wrote up the limitations of the modelling |

## External sources and AI use

- **Packages:** NumPy, pandas, SciPy, Matplotlib, scikit-learn, NeuroKit2 and Jupyter (see `requirements.txt`).
  EDA decomposition and SCR detection use NeuroKit2's published implementations.
- **Data and methods:** the dataset and the reference paper cited below. No code from the paper's authors was used.
- **Generative AI:** Claude (Anthropic) was used to review code,
  suggest fixes and draft parts of the documentation. All AI-assisted changes were reviewed, run and checked by the
  group member, which takes responsibility for the submitted work. We additionally always compared any AI generated content with the input given in the lectures.

## References

- Kasap, A. K., & Kurt, B. (2025). Exploring the Correlation of Physiological Stress Signals with Student Exam
  Performance: A Preliminary Study. *Applied Psychophysiology and Biofeedback, 50*, 149–164.
  https://doi.org/10.1007/s10484-025-09685-2
- Amin, M. R., Wickramasuriya, D., & Faghih, R. T. (2022). A Wearable Exam Stress Dataset for Predicting Cognitive
  Performance in Real-World Settings (version 1.0.0). PhysioNet. https://doi.org/10.13026/kvkb-aj90
- Amin, M. R., Wickramasuriya, D., & Faghih, R. T. (2022). A Wearable Exam Stress Dataset for Predicting Cognitive
  Performance in Real-World Settings. *2022 IEEE HI-POCT*. https://doi.org/10.1109/HI-POCT54491.2022.9744065
 - Bakdash, J. Z., & Marusich, L. R. (2017). Repeated Measures Correlation. *Frontiers in Psychology, 8*, 456.
  https://doi.org/10.3389/fpsyg.2017.00456
