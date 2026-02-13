import pandas as pd
from sklearn.metrics import confusion_matrix

results = pd.read_csv("output/test_predictions.csv")

cm = confusion_matrix(results["actual"], results["predicted"])
print("Confusion Matrix:")
print(cm)