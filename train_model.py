import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
import joblib

# Load dataset
data = pd.read_csv("gesture_data.csv", header=None)

X = data.iloc[:, :-1]
y = data.iloc[:, -1]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Create model
model = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500)

# Train model
model.fit(X_train, y_train)

# Print accuracy
print("Accuracy:", model.score(X_test, y_test))

# Save model
joblib.dump(model, "gesture_model.pkl")

print("Model saved successfully!")