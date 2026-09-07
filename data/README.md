# Data

This project uses the **A Wearable Exam Stress Dataset for Predicting Cognitive Performance in Real-World Settings** from PhysioNet.

Dataset:
https://physionet.org/content/wearable-exam-stress/

The data are not included in this repository.

The dataset contains physiological data collected from university students using an Empatica E4 wearable device during real exams. Measurements include electrodermal activity (EDA), heart rate, blood volume pulse (BVP), skin temperature, inter-beat intervals (IBI), and accelerometer data.

The dataset can be downloaded directly from PhysioNet. The files are provided mainly in CSV format and can be loaded in Python using pandas.

Example:

```python
import pandas as pd

data = pd.read_csv("path/to/file.csv")
print(data.head())
```

### Important

Always check the dataset page for citation, licensing, and reuse instructions before using the data.
