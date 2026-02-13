import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

# Load cleaned data
df = pd.read_csv("data/cleaned_cc_institution_details.csv")
# QUESTION 1: target variable
target = "hbcu"
y = df[target].astype(int)
X = df.select_dtypes(include=["int64", "float64"]).drop(columns=[target])
# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42, stratify=y
)
# QUESTION 2: kNN model (k=3)
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

# QUESTION 3: predictions + probabilities
preds = knn.predict(X_test)

if len(knn.classes_) == 2:
    probs = knn.predict_proba(X_test)[:, 1]
else:
    probs = np.zeros(len(preds))
#save results
results = pd.DataFrame({
    "actual": y_test.values,
    "predicted": preds,
    "probability": probs
})

results.to_csv("output/test_predictions.csv", index=False)
print("✅ Predictions saved to output/test_predictions.csv")