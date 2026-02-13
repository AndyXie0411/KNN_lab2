from functions import prepare_data, run_knn
from sklearn.metrics import accuracy_score

#prepare the data
X_train, X_test, y_train, y_test = prepare_data(
    "data/cleaned_cc_institution_details.csv",
    target="control"
)
#train KNN and get predictions
cm, preds, probs = run_knn(
    X_train, X_test,
    y_train, y_test,
    k=5
)
#display
print("Confusion Matrix:")
print(cm)

print("Accuracy:")
print(accuracy_score(y_test, preds))
