import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load Dataset
data = load_breast_cancer()

X = data.data
y = data.target

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Train Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nDisease Prediction System")
print("-" * 30)

print("\nEnter the following 30 values:")


user_data = [[
12.5,18.5,81.0,500.0,0.09,0.08,0.05,0.03,0.18,0.06,
0.3,1.2,2.1,25.0,0.005,0.02,0.02,0.01,0.02,0.003,
14.0,24.0,90.0,600.0,0.12,0.15,0.10,0.05,0.25,0.08
]]


prediction = model.predict(user_data)

if prediction[0] == 0:
    print("\nPrediction: Malignant (Possible Cancer)")
else:
    print("\nPrediction: Benign (No Cancer Detected)")