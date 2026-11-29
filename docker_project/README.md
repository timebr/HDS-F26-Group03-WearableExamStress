# Group 03: Wearable exam stress, Docker confusion-matrix check

Classifier and target: logistic regression (median imputation + standardisation + LogisticRegression,
one scikit-learn pipeline) predicting high vs low exam performance (Grade_pct >= 76.0,
the median grade of the 18 training exams)
Test inputs and units: eda_mean (mean electrodermal activity during the exam, microsiemens),
hr_mean (mean heart rate, beats per minute), temp_mean (mean skin temperature, degrees C)
Test data: 12 real rows: all 3 exams of 4 held-out students (S1, S5, S8, S10) never used in
training. Per-exam averages derived from the public PhysioNet Wearable Exam Stress dataset
(ODC-By licence, de-identified student IDs).
Class meanings: 0 = low performance (Grade_pct < 76.0), 1 = high performance (Grade_pct >= 76.0)

Expected confusion matrix (rows actual, columns predicted):
          Predicted 0  Predicted 1
Actual 0            0            3
Actual 1            6            3

Start Docker Desktop. Inside docker_project run:

    docker build -t semester-project .
    docker run --rm semester-project

The program prints the confusion matrix and exits.
Rebuild after changing the files. Only load trusted model files.
