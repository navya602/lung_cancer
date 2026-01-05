import pickle
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib
import os

model = RandomForestClassifier()
df = pd.read_csv("dataset/data.csv")

X = df.iloc[:, :15]
y = df.iloc[:, 15]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)


os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/model.pkl")

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)
print("✅ model.pkl created successfully")
