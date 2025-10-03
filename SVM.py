import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# 1. Load and prepare the dataset
# Make sure 'breast-cancer.csv' is in the same directory as your script
try:
    data = pd.read_csv('breast-cancer.csv')
except FileNotFoundError:
    print("Error: 'breast-cancer.csv' not found. Please ensure the file is in the correct directory.")
    exit()

X = data[['radius_mean', 'texture_mean']]
y = data['diagnosis']

# Encode the target variable ('M' and 'B') into numerical form (1 and 0)
le = LabelEncoder()
y = le.fit_transform(y)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the features for better SVM performance
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 2. Train an SVM with a linear and RBF kernel
# Linear SVM
print("Training Linear SVM...")
svm_linear = SVC(kernel='linear', random_state=42)
svm_linear.fit(X_train_scaled, y_train)
print("Linear SVM trained successfully.")

# RBF SVM
print("Training RBF SVM...")
svm_rbf = SVC(kernel='rbf', random_state=42)
svm_rbf.fit(X_train_scaled, y_train)
print("RBF SVM trained successfully.")

# 3. Visualize decision boundary using 2D data
def plot_decision_boundary(X, y, model, title):
    plt.figure(figsize=(8, 6))
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                           np.arange(y_min, y_max, 0.02))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    plt.contourf(xx, yy, Z, alpha=0.8, cmap=plt.cm.coolwarm)
    plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k', cmap=plt.cm.coolwarm)
    plt.title(title)
    plt.xlabel('Radius Mean (scaled)')
    plt.ylabel('Texture Mean (scaled)')
    plt.show()

# Plotting decision boundaries
print("Plotting decision boundaries...")
plot_decision_boundary(X_train_scaled, y_train, svm_linear, 'SVM with Linear Kernel')
plot_decision_boundary(X_train_scaled, y_train, svm_rbf, 'SVM with RBF Kernel (Default Parameters)')


# 4. Tune hyperparameters like C and gamma for the RBF SVM
print("\nTuning hyperparameters for RBF SVM...")
param_grid = {'C': [0.1, 1, 10, 100], 'gamma': [1, 0.1, 0.01, 0.001]}
grid = GridSearchCV(SVC(kernel='rbf'), param_grid, refit=True, verbose=2, cv=5)
grid.fit(X_train_scaled, y_train)


print(f"\nBest parameters for RBF kernel: {grid.best_params_}")
print(f"Best cross-validation score for RBF kernel: {grid.best_score_:.4f}")

# Plot the decision boundary for the tuned RBF SVM
plot_decision_boundary(X_train_scaled, y_train, grid.best_estimator_, 'Tuned SVM with RBF Kernel')


# 5. Use cross-validation to evaluate performance (GridSearchCV does this)
# Now, let's evaluate all models on the held-out test set
y_pred_linear = svm_linear.predict(X_test_scaled)
y_pred_rbf = svm_rbf.predict(X_test_scaled)
y_pred_grid = grid.predict(X_test_scaled)

print("\n--- Model Performance on Test Set ---")
print(f"Accuracy of linear SVM on test set: {accuracy_score(y_test, y_pred_linear):.4f}")
print(f"Accuracy of RBF SVM (default params) on test set: {accuracy_score(y_test, y_pred_rbf):.4f}")
print(f"Accuracy of tuned RBF SVM on test set: {accuracy_score(y_test, y_pred_grid):.4f}")
