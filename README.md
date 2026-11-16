# Wearable Exam Stress

## Health Data Science — Fall 2026

### Group members

- Tim Eberle
- Katharina Thurau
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

**Dataset paper (cite as well):** Amin, M. R., Wickramasuriya, D. S., & Faghih, R. T. (2022). A Wearable Exam Stress
Dataset for Predicting Grades using Physiological Signals. *2022 IEEE Healthcare Innovations and Point of Care
Technologies (HI-POCT)*. https://ieeexplore.ieee.org/abstract/document/9744065

## Research questions

1. **Reproduction:** Do average EDA, HR and skin temperature differ between Midterm 1, Midterm 2 and the Final, and
   how are they related to each other and to the grade? (Compare with Kasap & Kurt's tests and correlations.)
2. **Reproduction with honest evaluation:** Can a decision tree on per-exam EDA, HR and temperature predict a student's
   grade? We refit the paper's model, then evaluate it with leave-one-student-out cross-validation against a
   simple baseline to see how much of the reported R² = 0.78 holds on unseen students.
3. **Extension:** Do richer physiological features (EDA peaks and tonic level, heart rate variability from IBI,
   change from the start to the end of the exam) give better predictions than the plain averages?

Earlier exploratory questions (midterm presentation, notebooks 02 and 03): is the long final more stressful than the
short midterms, and is stress associated with exam performance?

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

## Suitability & Limitations
- **Suitability:** This dataset provides continuous, multimodal physiological recordings collected via wrist-worn sensors during real-world college exams. Because it connects real-world stress dynamics directly to quantitative academic performance metrics (exam grades), it offers a rich foundation for analyzing physiological stress responses outside controlled laboratory settings.
- **Limitations:** The dataset contains data from only 10 participants, limiting statistical power and generalizability. Additionally, as real-world wearable data, the signals contain motion artifacts that require pre-processing and signal filtering.

## Cohort & Annotation Preparation (Data Structure)
Before extracting features, we have defined our data hierarchy as follows:
- **Participant Identifiers:** Folders named `S1` through `S10`.
- **Record Identifiers:** Subfolders `Midterm 1`, `Midterm 2`, and `Final`.
- **Signals/Channels Used:** Continuous physiological signals from the CSV files, primarily `EDA.csv` (Electrodermal Activity) and `HR.csv` (Heart Rate).
- **Annotation/Target Source:** The target variables (grades) are sourced from `StudentGrades.txt`.

## Repository structure

```
data/            dataset goes here (not in git); README.md explains how to get it
notebooks/       analysis notebooks (02, 03 = midterm presentation analyses)
notebooks/archive/  early exploration, kept for reference
presentations/   slide decks exported from the notebooks
src/             reusable code: download_data.py, data_loader.py, preprocessing.py
requirements.txt Python packages needed
```

## Getting Started (How to load the data)
**Important:** Do NOT commit the raw `.csv` or `.zip` files to this repository. The uncompressed dataset is over 80 MB. 

To download the data locally and begin analysis, run the included programmatic download script:

1. Clone this repository.
2. Open your terminal in the project root directory and install the packages: `pip install -r requirements.txt`
3. Run the download script:
   ```bash
   python src/download_data.py
   ```
4. The script will automatically fetch and extract the PhysioNet data into a local `data/` directory (which is ignored by Git).
5. You can now run the Jupyter Notebooks (e.g., `notebooks/02_midterm_vs_final.ipynb`) to explore the data using `pandas`.

## References & Citation
When using this resource, please cite the dataset, the dataset paper (Amin et al., 2022, above) and PhysioNet:
> Amin, M. R., Wickramasuriya, D., & Faghih, R. T. (2022). A Wearable Exam Stress Dataset for Predicting Cognitive Performance in Real-World Settings (version 1.0.0). PhysioNet. [https://doi.org/10.13026/kvkb-aj90](https://doi.org/10.13026/kvkb-aj90)
> Pollard, T., Moody, B. E., Lehman, L., Gow, B., Fernandes, C., Xie, C., Johnson, A., Mark, R. G., & Heldt, T. (2026). PhysioNet as a global platform for biomedical research. *Nature Health*. https://doi.org/10.1038/s44360-026-00096-z
