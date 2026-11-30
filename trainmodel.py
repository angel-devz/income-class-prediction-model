
import pickle
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

BASE_DIR = Path(__file__).resolve().parent

cols = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week",
    "native_country", "income"
]

# 1. Load dataset
df = pd.read_csv(
    BASE_DIR / "data" / "adult.data",
    header=None,
    names=cols,
    skipinitialspace=True,
    na_values="?"
)

# 2. Handle missing values
for col in df.columns:
    if df[col].isna().any():
        df[col] = df[col].fillna(df[col].mode()[0])

# 3. Fit and save a separate encoder for each categorical column
encoders = {}

for col in df.select_dtypes(include=["object", "string"]).columns:
    encoder = LabelEncoder()
    df[col] = encoder.fit_transform(df[col].astype(str))
    encoders[col] = encoder

# 4. Split features and target
X = df.drop("income", axis=1)
y = df["income"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# 5. Train and compare models
models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000)
    ),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ),
}

print("Model comparison (test accuracy):")
for name, candidate in models.items():
    candidate.fit(X_train, y_train)
    # 6. Evaluate
    accuracy = accuracy_score(y_test, candidate.predict(X_test))
    print(f"  {name:<20} {accuracy:.4f}")

# Random Forest performed best, so it is the model saved for the app
model = models["Random Forest"]

# 7. Save model and fitted encoders
with open(BASE_DIR / "model.pkl", "wb") as f:
    pickle.dump(model, f)

with open(BASE_DIR / "encoders.pkl", "wb") as f:
    pickle.dump(encoders, f)

print("Model and encoders saved successfully!")
