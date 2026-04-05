"""
Run this ONCE before starting app.py:
    python train_model.py
"""
import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

df = pd.read_csv("exercise_pose_dataset.csv")
print(f"Dataset: {len(df)} rows | {df['exercise'].nunique()} poses")

FEATURES = ["knee_angle","hip_angle","back_angle","ankle_angle","elbow_angle","neck_angle","shoulder_angle"]
df["target"] = df["exercise"] + "|" + df["label"]

X = df[FEATURES].values
le = LabelEncoder()
y = le.fit_transform(df["target"].values)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1))
])
model.fit(X_train, y_train)

acc = accuracy_score(y_test, model.predict(X_test))
cv  = cross_val_score(model, X, y, cv=5).mean()
print(f"Test Accuracy: {acc*100:.1f}%  |  CV Accuracy: {cv*100:.1f}%")

with open("pose_model.pkl",    "wb") as f: pickle.dump(model, f)
with open("label_encoder.pkl", "wb") as f: pickle.dump(le,    f)
print("✓ Saved: pose_model.pkl  label_encoder.pkl")