import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix

def prepare_data(filepath, target, test_size=0.3):
    df = pd.read_csv(filepath)
    df.columns = df.columns.str.strip()
    #Create target variable (y)
    unique_values = df[target].unique()
    #convert to 0 and 1
    if set(unique_values).issubset({"Public", "Private"}):
        y = df[target].map({"Public": 0, "Private": 1})
    else:
        y = df[target].astype(int)
    #Create feature matrix (X)
    X = df.drop(columns=[target])
    X = X.select_dtypes(include=["int64", "float64"])
    #Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=y
    )
    #mean=0 and std=1
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    #Return prepared datasets
    return X_train, X_test, y_train, y_test

# train KNN and get predictions
def run_knn(X_train, X_test, y_train, y_test, k=3, threshold=0.5):
    # Initialize KNN classifier with k neighbors
    model = KNeighborsClassifier(n_neighbors=k)
    # Train KNN on the training data
    model.fit(X_train, y_train)

    if len(model.classes_) == 2:
        probs = model.predict_proba(X_test)[:, 1]
        preds = (probs >= threshold).astype(int)
    else:
        preds = model.predict(X_test)
        probs = np.zeros(len(preds))
    #evaluate performance
    cm = confusion_matrix(y_test, preds, labels=[0, 1])
    # Return confusion matrix, predicted classes, and probabilities
    return cm, preds, probs