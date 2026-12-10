"""Training + inference code, ported from thyroid.ipynb.

Notebook steps reproduced here:
  * target = 'Response', features = every other column
  * pd.get_dummies  ->  OneHotEncoder (inside a Pipeline, so inference matches training)
  * train_test_split(test_size=0.2, random_state=42)
  * DecisionTreeClassifier(random_state=42)
"""
import json
from functools import lru_cache

import joblib
import pandas as pd
from django.conf import settings
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

TARGET = "Response"
NUMERIC = ["Age"]
CATEGORICAL = [
    "Gender", "Smoking", "Hx Smoking", "Hx Radiothreapy", "Thyroid Function",
    "Physical Examination", "Adenopathy", "Pathology", "Focality", "Risk",
    "T", "N", "M", "Stage", "Recurred",
]
FEATURES = NUMERIC + CATEGORICAL

MODEL_PATH = settings.MODEL_DIR / "model.joblib"
METRICS_PATH = settings.MODEL_DIR / "metrics.json"


def load_data() -> pd.DataFrame:
    return pd.read_csv(settings.DATA_FILE)


def train():
    data = load_data()
    X, y = data[FEATURES], data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    pipe = Pipeline([
        ("prep", ColumnTransformer(
            [("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
            remainder="passthrough",
        )),
        ("clf", DecisionTreeClassifier(random_state=42)),
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "report": classification_report(y_test, y_pred, output_dict=True, zero_division=0),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
    }
    joblib.dump(pipe, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    get_model.cache_clear()
    return metrics


@lru_cache(maxsize=1)
def get_model():
    if not MODEL_PATH.exists():
        train()
    return joblib.load(MODEL_PATH)


def get_metrics():
    if not METRICS_PATH.exists():
        train()
    return json.loads(METRICS_PATH.read_text())


def predict(values: dict):
    """values: dict keyed by FEATURES. Returns (label, {class: probability})."""
    model = get_model()
    row = pd.DataFrame([values])[FEATURES]
    label = model.predict(row)[0]
    probs = dict(zip(model.classes_, model.predict_proba(row)[0]))
    return label, {k: float(v) for k, v in sorted(probs.items(), key=lambda kv: -kv[1])}


@lru_cache(maxsize=1)
def choices():
    """Category values per column, taken from the dataset (keeps the form in sync)."""
    data = load_data()
    return {c: sorted(data[c].unique().tolist()) for c in CATEGORICAL}


def dashboard_data():
    """Counts used by the dashboard charts (mirrors the notebook's 10 visualizations)."""
    data = load_data()
    out = {}
    for col in ["Gender", "Smoking", "Hx Smoking", "Hx Radiothreapy", "Thyroid Function",
                "Pathology", "Focality", "Stage", "Response"]:
        vc = data[col].value_counts()
        out[col] = {"labels": vc.index.tolist(), "values": vc.values.tolist()}
    bins = list(range(10, 90, 10))
    cut = pd.cut(data["Age"], bins=bins, right=False)
    counts = cut.value_counts().sort_index()
    out["Age"] = {"labels": [f"{int(i.left)}-{int(i.right) - 1}" for i in counts.index],
                  "values": counts.values.tolist()}
    return out, {
        "rows": len(data),
        "age_min": int(data["Age"].min()),
        "age_max": int(data["Age"].max()),
        "recurred": int((data["Recurred"] == "Yes").sum()),
    }
