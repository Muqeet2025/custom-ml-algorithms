import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import time
import numpy as np

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier as SklearnDecisionTree
from sklearn.ensemble import RandomForestClassifier as SklearnRandomForest
from sklearn.metrics import accuracy_score, precision_score

from src.decision_tree import DecisionTreeClassifier
from src.random_forest import RandomForestClassifier


# Load dataset
iris = load_iris()

X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# =========================================================
# DECISION TREE BENCHMARK
# =========================================================

print("\n===== DECISION TREE BENCHMARK =====")

# Custom Decision Tree
custom_tree = DecisionTreeClassifier(max_depth=5)

start_time = time.time()

custom_tree.fit(X_train, y_train)

custom_tree_time = time.time() - start_time

custom_tree_predictions = custom_tree.predict(X_test)

custom_tree_accuracy = accuracy_score(
    y_test,
    custom_tree_predictions
)

custom_tree_precision = precision_score(
    y_test,
    custom_tree_predictions,
    average="weighted",
    zero_division=0
)


# Scikit-Learn Decision Tree
sklearn_tree = SklearnDecisionTree(max_depth=5)

start_time = time.time()

sklearn_tree.fit(X_train, y_train)

sklearn_tree_time = time.time() - start_time

sklearn_tree_predictions = sklearn_tree.predict(X_test)

sklearn_tree_accuracy = accuracy_score(
    y_test,
    sklearn_tree_predictions
)

sklearn_tree_precision = precision_score(
    y_test,
    sklearn_tree_predictions,
    average="weighted",
    zero_division=0
)


print("\nCustom Decision Tree:")
print("Accuracy:", custom_tree_accuracy)
print("Precision:", custom_tree_precision)
print("Training Time:", custom_tree_time, "seconds")

print("\nScikit-Learn Decision Tree:")
print("Accuracy:", sklearn_tree_accuracy)
print("Precision:", sklearn_tree_precision)
print("Training Time:", sklearn_tree_time, "seconds")


# =========================================================
# RANDOM FOREST BENCHMARK
# =========================================================

print("\n===== RANDOM FOREST BENCHMARK =====")

# Custom Random Forest
custom_forest = RandomForestClassifier(
    n_trees=10,
    max_depth=5
)

start_time = time.time()

custom_forest.fit(X_train, y_train)

custom_forest_time = time.time() - start_time

custom_forest_predictions = custom_forest.predict(X_test)

custom_forest_accuracy = accuracy_score(
    y_test,
    custom_forest_predictions
)

custom_forest_precision = precision_score(
    y_test,
    custom_forest_predictions,
    average="weighted",
    zero_division=0
)


# Scikit-Learn Random Forest
sklearn_forest = SklearnRandomForest(
    n_estimators=10,
    max_depth=5,
    random_state=42
)

start_time = time.time()

sklearn_forest.fit(X_train, y_train)

sklearn_forest_time = time.time() - start_time

sklearn_forest_predictions = sklearn_forest.predict(X_test)

sklearn_forest_accuracy = accuracy_score(
    y_test,
    sklearn_forest_predictions
)

sklearn_forest_precision = precision_score(
    y_test,
    sklearn_forest_predictions,
    average="weighted",
    zero_division=0
)


print("\nCustom Random Forest:")
print("Accuracy:", custom_forest_accuracy)
print("Precision:", custom_forest_precision)
print("Training Time:", custom_forest_time, "seconds")

print("\nScikit-Learn Random Forest:")
print("Accuracy:", sklearn_forest_accuracy)
print("Precision:", sklearn_forest_precision)
print("Training Time:", sklearn_forest_time, "seconds")