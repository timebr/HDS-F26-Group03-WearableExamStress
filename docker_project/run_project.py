import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix

model = joblib.load("model.joblib")
test = pd.read_csv("test.csv")

X_test = test.drop(columns="label")
y_test = test["label"]
predictions = model.predict(X_test)

classes = model.classes_
matrix = confusion_matrix(y_test, predictions, labels=classes)
table = pd.DataFrame(matrix,
                     index=[f"Actual {c}" for c in classes],
                     columns=[f"Predicted {c}" for c in classes])
print("Confusion matrix:")
print(table)
