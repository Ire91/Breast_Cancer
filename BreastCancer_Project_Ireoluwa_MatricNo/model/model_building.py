import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import pickle
import os

# 1. Load the Breast Cancer Wisconsin dataset
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['diagnosis'] = data.target # 0 = Malignant, 1 = Benign (sklearn default)
# Note: In sklearn dataset:
# malignant = 0
# benign = 1
# However, usually 1 is the "positive" class (Malignant) in medical context. 
# Let's check target_names
print(f"Target names: {data.target_names}")
# 'malignant' is 0, 'benign' is 1 in sklearn's load_breast_cancer
# Let's map them to: Malignant = 1, Benign = 0 for consistency if needed, 
# or just keep track. 
# Let's stick to sklearn but be careful with interpretation.
# Actually, typically "Positive" detection means "Disease Present" (Malignant).
# So let's invert: 0->1 (Malignant), 1->0 (Benign) to make metrics (Precision/Recall) meaningful for 'Malignancy'.
# Original: 0=Malignant, 1=Benign
y = 1 - df['diagnosis'] # Now 1=Malignant, 0=Benign

# 2. Select Features
# Required: radius_mean, texture_mean, perimeter_mean, area_mean, smoothness_mean
selected_features = [
    'mean radius', 
    'mean texture', 
    'mean perimeter', 
    'mean area', 
    'mean smoothness'
]
# Note: sklearn feature names are 'mean radius' etc, mapping to 'radius_mean'
X = df[selected_features]

# 3. Data Preprocessing
# Handling missing values - dataset is usually clean but let's check
if X.isnull().sum().any():
    print("Missing values found, imputing...")
    X = X.fillna(X.mean())

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Train Model
# Using Logistic Regression as planned
model = LogisticRegression(random_state=42)
model.fit(X_train_scaled, y_train)

# 5. Evaluate Model
y_pred = model.predict(X_test_scaled)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("Model Evaluation Results:")
print(f"Accuracy:  {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall:    {rec:.4f}")
print(f"F1 Score:  {f1:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Benign', 'Malignant']))

# 6. Save Model and Scaler
model_path = 'model/breast_cancer_model.pkl'
scaler_path = 'model/scaler.pkl'

# Ensure directory exists
os.makedirs('model', exist_ok=True)

with open(model_path, 'wb') as f:
    pickle.dump(model, f)
    
with open(scaler_path, 'wb') as f:
    pickle.dump(scaler, f)

print(f"\nModel saved to {model_path}")
print(f"Scaler saved to {scaler_path}")

# 7. Demonstration of reloading
print("\nVerifying reload...")
with open(model_path, 'rb') as f:
    loaded_model = pickle.load(f)
with open(scaler_path, 'rb') as f:
    loaded_scaler = pickle.load(f)

sample = X_test.iloc[0].values.reshape(1, -1)
sample_scaled = loaded_scaler.transform(sample)
prediction = loaded_model.predict(sample_scaled)
print(f"Original prediction: {y_pred[0]}")
print(f"Reloaded prediction: {prediction[0]}")
assert y_pred[0] == prediction[0]
print("Verification Successful!")
