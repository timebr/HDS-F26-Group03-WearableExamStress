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

## Research question

Is there an association between physiological stress measured by a wearable device during an exam and students' exam
performance?

Alternative:
Does a student's average physiological stress level (measured via Heart Rate and Electrodermal Activity) differ significantly between a short exam (Midterm, 1.5 hrs) and a long exam (Final Exam, 3 hrs)?


## Original paper

Title: A Wearable Exam Stress Dataset for Predicting Cognitive Performance in Real-World Settings  
Authors: Amin, M. R., Wickramasuriya, D., & Faghih, R. T. (2022)  
DOI / URL: https://doi.org/10.13026/kvkb-aj90  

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

## Getting Started (How to load the data)
**Important:** Do NOT commit the raw `.csv` or `.zip` files to this repository. The uncompressed dataset is over 80 MB. 

To download the data locally and begin analysis, run the included programmatic download script:

1. Clone this repository.
2. Open your terminal in the project root directory.
3. Run the download script:
   ```bash
   python notebooks/download_data.py
   ```
4. The script will automatically fetch and extract the PhysioNet data into a local `data/` directory (which is ignored by Git).
5. You can now run the Jupyter Notebooks (e.g., `notebooks/firstAnalysis.ipynb`) to explore the data using `pandas`.

## References & Citation
When using this resource, please cite the original authors:
> Amin, M. R., Wickramasuriya, D., & Faghih, R. T. (2022). A Wearable Exam Stress Dataset for Predicting Cognitive Performance in Real-World Settings (version 1.0.0). PhysioNet. [https://doi.org/10.13026/kvkb-aj90](https://doi.org/10.13026/kvkb-aj90)