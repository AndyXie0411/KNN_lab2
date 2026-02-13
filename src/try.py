from functions import prepare_data, run_knn
#prepare the data
X_train, X_test, y_train, y_test = prepare_data(
    "data/cleaned_cc_institution_details.csv",
    target="hbcu"
)
#evaluate KNN with different k and thresholds
for k in [3, 5, 7]:
    for t in [0.3, 0.5, 0.7]:
        cm, _, _ = run_knn(X_train, X_test, y_train, y_test, k=k, threshold=t)
        print(f"k={k}, threshold={t}")
        print(cm)