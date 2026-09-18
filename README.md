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

## Original paper

Title: A Wearable Exam Stress Dataset for Predicting Cognitive Performance in Real-World Settings  
Authors: Amin, M. R., Wickramasuriya, D., & Faghih, R. T. (2022)  
DOI / URL: https://doi.org/10.13026/kvkb-aj90  

## Dataset

Dataset name: A Wearable Exam Stress Dataset for Predicting Cognitive Performance in Real-World Settings   
Source: PhysioNet  
PhysioNet URL: https://physionet.org/content/wearable-exam-stress/1.0.0/  
Access type: Open Access  

## Project status

Work in progress.

dataset information
project_dataset = {
    "dataset_title": "A Wearable Exam Stress Dataset for Predicting Cognitive Performance in Real-World Settings",
    "physionet_url": " https://physionet.org/content/wearable-exam-stress/",
    "version": "1.0.0",
    "access_type": "open access",
    "signals_or_modalities": "electrodermal activity, heart rate, blood volume pulse, skin surface temperature, inter beat interval, accelerometer data",
    "records_or_participants": "10 participants: 2 female and 8 males; 3 exams: 2 1.5hr midterms and 1 3hr final",
    "annotations_or_labels": "exam grades corresponding to the device numbers",
    "possible_research_question": "Is there an association between physiological stress measured by a wearable device during an exam and students' exam performance?"
}

dataset_summary = pd.Series(project_dataset)
display(dataset_summary)

why this dataset may be suitable for your project; This dataset directly supports our research question because it pairs continuous physiological signals (electrodermal activity, heart rate, blood volume pulse, skin temperature) recorded during real exams with the students' actual grades from those same exams — giving us both the "stress" side and the "performance" side of the association we want to test, from the same participants and time windows. It's Open Access and manageable in scope (10 participants, 3 sessions each), making it realistic to explore within the tmimeframe of a course project, and it uses a widely-used consumer wearable (Empatica E4), so any findings would be relevant to how stress-monitoring wearables might be used in real academic settings.

one possible difficulty or limitation. the sample size of 10 participants is too small, which means the statistical power is very limited. Another limitation is there may be other factors affecting exam grades beside exam time-stress, eg. paper difficulty, how much the student studied. So the conclusion may not be very accurate, ie exam time-stress is may not be the only factor influencing the student's exam performance.

-terence 
