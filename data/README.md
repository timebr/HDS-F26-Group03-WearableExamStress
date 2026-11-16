# Data

This project uses **A Wearable Exam Stress Dataset for Predicting Cognitive Performance in Real-World Settings**
(version 1.0.0) from PhysioNet: https://physionet.org/content/wearable-exam-stress/1.0.0/

The raw data are **not** included in this repository. Download them yourself as described below.

## Access and licence

- Access: Open Access, no account or credentialing needed.
- Licence: [Open Data Commons Attribution License v1.0](https://physionet.org/content/wearable-exam-stress/view-license/1.0.0/).
  Reuse is allowed as long as the source is attributed.
- Size: about 80 MB unpacked.

## How to download

From the repository root:

```bash
python src/download_data.py
```

This downloads the PhysioNet zip into `data/`, unpacks it (including the inner `Data.zip`) and prints where the
student folders are. Alternatively, download the zip from the dataset page and unpack it into `data/` by hand.

## Expected layout

```
data/
  a-wearable-exam-stress-dataset-.../
    StudentGrades.txt          grades for Midterm 1, Midterm 2 (out of 100) and Final (out of 200)
    readme.md, LICENSE.txt
    Data/
      S1/ ... S10/             one folder per student
        Midterm 1/  Midterm 2/  Final/
          ACC.csv BVP.csv EDA.csv HR.csv IBI.csv TEMP.csv tags.csv info.txt
```

`src/data_loader.py` finds the `S1 ... S10` folders automatically, wherever they sit below `data/`.

## Contents

Empatica E4 wristband recordings from 10 students during three exams: electrodermal activity (EDA, 4 Hz), heart
rate (HR, 1 Hz), blood volume pulse (BVP, 64 Hz), skin temperature (TEMP, 4 Hz), inter-beat intervals (IBI) and
3-axis acceleration (ACC, 32 Hz). The dataset readme says each exam starts at 9:00 (US Central time); midterms last
1.5 h and the final 3 h.

## Citation

> Amin, M. R., Wickramasuriya, D., & Faghih, R. T. (2022). A Wearable Exam Stress Dataset for Predicting Cognitive
> Performance in Real-World Settings (version 1.0.0). PhysioNet. RRID:SCR_007345. https://doi.org/10.13026/kvkb-aj90
