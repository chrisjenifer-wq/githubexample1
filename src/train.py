from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from joblib import dump
from pathlib import Path
import pandas as pd

def load_data():
    iris = load_iris(as_frame=True)
    X = iris.data
    y = iris.target
    return X, y

def train_model(random_state=42):
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )
    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)

    Path("outputs").mkdir(exist_ok=True)
    dump(model, "outputs/model.joblib")
    pd.DataFrame({"metric": ["accuracy"], "value": [acc]}).to_csv(
        "outputs/metrics.csv", index=False
    )
    return acc

if __name__ == "__main__":
    acc = train_model()
    print(f"accuracy={acc:.4f}")
