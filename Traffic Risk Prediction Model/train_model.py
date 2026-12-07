import pandas as pd
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

print("Loading dataset...")

# Load dataset
df = pd.read_csv("datasets/US_Accidents_Mar_cleaned.csv")
print("Original shape:", df.shape)

# Sample data for faster training
df = df.sample(30000, random_state=42)
print("After sampling:", df.shape)

# Select ONLY required numeric columns
numeric_columns = [
    "Hour",
    "DayType",
    "Temperature(F)",
    "Humidity(%)",
    "Visibility(mi)",
    "Wind_Speed(mph)",
    "Distance(mi)",
    "Traffic_Signal",
    "Risk"
]

print("Selected columns:", numeric_columns)

df = df[numeric_columns]

# Drop missing values
df.dropna(inplace=True)
print("After dropping NaN:", df.shape)

# Split features and target
X = df.drop("Risk", axis=1)
y = df["Risk"]

print("Number of features used for training:", X.shape[1])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Logistic Regression with class balancing
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# Save model
os.makedirs("model", exist_ok=True)
with open("model/risk_model.pkl", "wb") as f:
    pickle.dump(model, f)

print(" Model trained and saved successfully")




