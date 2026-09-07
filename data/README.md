
# Data
This project uses the MIT-BIH Arrhythmia Database from PhysioNet.

Dataset:
https://physionet.org/content/mitdb/

The data are not included in this repository.

The Python WFDB package is used to access records directly from PhysioNet.

Example:

```python
import wfdb

record = wfdb.rdrecord("100", pn_dir="mitdb")
```

### Important
Always check the dataset page for citation and reuse instructions.