from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# 1. Load the fully labeled dataset
iris = load_iris()
X, y = iris.data, iris.target # X = features, y = labels (the known species)

# 2. Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42)

# 3. Initialize and train the model on the labeled training data
# The model learns the relationship between the features (X_train) and the labels (y_train).
model = SVC()
model.fit(X_train, y_train)

# 4. Make predictions on the unseen test data
predictions = model.predict(X_test)

# 5. Evaluate the model's performance
accuracy = accuracy_score(y_test, predictions)
print(f"--- Supervised Learning ---")
print(f"The model was trained on labeled data to predict flower species.")
print(f"Accuracy on the test set: {accuracy:.2f}")