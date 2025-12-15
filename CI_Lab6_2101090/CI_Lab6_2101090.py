# ------------------------------------------------------------
# Lab Assignment #06 - CSE473
# Double Moon Dataset (FOUR Classes) & Classification
# Author: Youssef EzzEldin AbdelRaouf
# ------------------------------------------------------------

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

# -------------------------------
# 1. FOUR-CLASS DOUBLE MOON DATASET
# -------------------------------
def generate_four_double_moons(n_per_class):
    """
    Creates four moon-shaped classes similar to the given figure
    """

    # Left moons (Class 0, 1)
    X1, y1 = make_moons(n_samples=2*n_per_class, noise=0.08, random_state=1)

    # Right moons (Class 2, 3)
    X2, y2 = make_moons(n_samples=2*n_per_class, noise=0.08, random_state=2)
    X2[:, 0] += 3.0  # horizontal shift

    # Relabel right moons
    y2[y2 == 0] = 2
    y2[y2 == 1] = 3

    X = np.vstack((X1, X2))
    y = np.hstack((y1, y2))

    return X, y

# User input
n_points = int(input("Enter number of points per class: "))
X, y = generate_four_double_moons(n_points)

# -------------------------------
# 2. DATA SPLITTING
# -------------------------------
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

# -------------------------------
# 3. NORMALIZATION
# -------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val   = scaler.transform(X_val)
X_test  = scaler.transform(X_test)

# -------------------------------
# 4. MCSVM CLASSIFIER
# -------------------------------
svm = SVC(kernel='rbf', C=10, gamma='scale', probability=True)
svm.fit(X_train, y_train)

train_acc_svm = accuracy_score(y_train, svm.predict(X_train))
val_acc_svm   = accuracy_score(y_val, svm.predict(X_val))

# -------------------------------
# 5. MLNN CLASSIFIER (4 Classes)
# -------------------------------
mlnn = MLPClassifier(
    hidden_layer_sizes=(30, 30),
    activation='relu',
    solver='adam',
    max_iter=1500,
    random_state=42
)

mlnn.fit(X_train, y_train)

train_acc_mlnn = accuracy_score(y_train, mlnn.predict(X_train))
val_acc_mlnn   = accuracy_score(y_val, mlnn.predict(X_val))

# -------------------------------
# 6. DECISION BOUNDARY FUNCTION
# -------------------------------
def plot_decision_boundary(model, X, y, title):
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 400),
        np.linspace(y_min, y_max, 400)
    )

    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(7, 5))
    plt.contourf(xx, yy, Z, alpha=0.3, cmap='tab10')
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap='tab10', edgecolor='k', s=15)
    plt.title(title)
    plt.xlabel("X1")
    plt.ylabel("X2")
    plt.show()

# -------------------------------
# 7. VISUALIZATION
# -------------------------------
plot_decision_boundary(svm, X_train, y_train, "SVM Decision Boundary (4-Class Double Moon)")
plot_decision_boundary(mlnn, X_train, y_train, "MLNN Decision Boundary (4-Class Double Moon)")

# -------------------------------
# 8. RESULTS
# -------------------------------
print("=== SVM RESULTS ===")
print(f"Training Accuracy   : {train_acc_svm:.4f}")
print(f"Validation Accuracy : {val_acc_svm:.4f}")

print("\n=== MLNN RESULTS ===")
print(f"Training Accuracy   : {train_acc_mlnn:.4f}")
print(f"Validation Accuracy : {val_acc_mlnn:.4f}")
