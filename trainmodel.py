import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Load dataset
data = pd.read_csv("dataset.csv")

# Features
X = data[["hours_studied","attendance","sleep_hours","previous_score"]]

# Target
y = data["exam_score"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Evaluate
error = mean_absolute_error(y_test, predictions)

print("Mean Absolute Error:", error)

# Save model
import joblib
joblib.dump(model, "model.pkl")

print("Model trained and saved!")
