from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import joblib

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# SVM Model
svm = SVC()

# Cross Validation
scores = cross_val_score(svm, X, y, cv=5)

print("Cross Validation Scores:")
print(scores)

print("\nAverage Accuracy:")
print(scores.mean())

# Grid Search
parameters = {
    "C": [0.1, 1, 10],
    "kernel": ["linear", "rbf"],
    "gamma": ["scale", "auto"]
}

grid = GridSearchCV(SVC(), parameters, cv=5)

grid.fit(X_train, y_train)

print("\nBest Parameters:")
print(grid.best_params_)

best_model = grid.best_estimator_

# Test Accuracy
prediction = best_model.predict(X_test)

print("\nTest Accuracy:")
print(accuracy_score(y_test, prediction))

# Save model
joblib.dump(best_model, "svm_model.pkl")

print("\nModel saved successfully!")

# Load model
loaded_model = joblib.load("svm_model.pkl")

# Predict
sample = [X_test[0]]

prediction = loaded_model.predict(sample)

print("\nPrediction for first test sample:")
print(prediction)
