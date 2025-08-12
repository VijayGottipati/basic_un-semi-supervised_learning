# Import necessary libraries
from sklearn.datasets import load_iris
from sklearn.semi_supervised import LabelPropagation
from sklearn.metrics import accuracy_score
import numpy as np

# 1. Load the dataset
iris = load_iris()
X, y_true = iris.data, iris.target # Keep the true labels aside for final evaluation

# 2. Create a semi-supervised dataset
# Copy the labels and hide most of them by setting them to -1.
y_semi_supervised = np.copy(y_true)
# Randomly select 90% of the data to be "unlabeled"
unlabeled_indices = np.random.RandomState(42).rand(len(y_true)) < 0.90
y_semi_supervised[unlabeled_indices] = -1 # -1 is the standard for unlabeled points

# 3. Initialize and train the model
# It uses the few known labels to infer the rest.
lp_model = LabelPropagation(kernel='knn', n_neighbors=10)
lp_model.fit(X, y_semi_supervised)

# 4. Get the model's predictions for the entire dataset
predicted_labels = lp_model.transduction_

# 5. Evaluate the accuracy against the *original* true labels
accuracy = accuracy_score(y_true, predicted_labels)
print(f"\n--- Semi-Supervised Learning ---")
print(f"The model was given only {np.sum(y_semi_supervised != -1)} labeled samples out of {len(y_true)}.")
print(f"Accuracy after propagating labels: {accuracy:.2f}")