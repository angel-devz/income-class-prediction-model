
import pickle
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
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

for col in df.select_dtypes(include="object").columns:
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

# 5. Train Random Forest
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# 6. Evaluate
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"Random Forest Accuracy: {accuracy:.4f}")

# 7. Save model and fitted encoders
with open(BASE_DIR / "model.pkl", "wb") as f:
    pickle.dump(model, f)

with open(BASE_DIR / "encoders.pkl", "wb") as f:
    pickle.dump(encoders, f)

print("Model and encoders saved successfully!")
