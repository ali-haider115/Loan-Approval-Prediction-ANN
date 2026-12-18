
# 1. Import Libraries
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 2. Load Dataset
df = pd.read_csv("loan_data.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# 3. Handle Missing Values
df = df.dropna()

# 4. Separate Features and Target
target = "loan_status"

X = df.drop(columns=[target], errors="raise")
y = df[target]

# Remove ID column if available
X = X.drop(columns=["id"], errors="ignore")

# 5. Identify Numerical and Categorical Features
numeric_features = X.select_dtypes(include=np.number).columns.tolist()

categorical_features = X.select_dtypes(exclude=np.number).columns.tolist()

# Save categorical options for Streamlit dropdowns
categorical_options = {
    col: sorted(X[col].astype(str).unique().tolist())
    for col in categorical_features
}

print("\nNumerical Features:", numeric_features)
print("\nCategorical Features:", categorical_features)

# 6. Encode Categorical Features
X = pd.get_dummies(X, drop_first=True)

# Convert target to binary values
y = y.astype(int)

if not set(y.unique()).issubset({0, 1}):
    raise ValueError("Target must contain only 0 and 1.")

# 7. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 8. Feature Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 9. Build ANN Model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train.shape[1],)),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

# 10. Compile Model
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# 11. Train Model
history = model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

# 12. Evaluate Model
loss, accuracy = model.evaluate(X_test, y_test)

print("\nTest Loss:", loss)
print("Test Accuracy:", accuracy * 100, "%")

y_pred = (model.predict(X_test) > 0.5).astype(int)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 13. Save Model and Preprocessing Objects
os.makedirs("model", exist_ok=True)

model.save("model/ann_model.keras")

joblib.dump(scaler, "model/scaler.pkl")

feature_columns = list(X.columns)

joblib.dump(feature_columns, "model/feature_columns.pkl")

# 14. Save Input Metadata for Streamlit
input_metadata = {
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "categorical_options": categorical_options,
    "input_features": list(df.drop(columns=[target])
                           .drop(columns=["id"], errors="ignore").columns)
}

joblib.dump(input_metadata, "model/input_metadata.pkl")

print("\nAll model files saved successfully!")