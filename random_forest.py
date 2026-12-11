import numpy as np

from decision_tree import DecisionTreeClassifier


def bootstrap_sample(X, y):
    """
    Create a bootstrap sample from the dataset.
    """

    n_samples = X.shape[0]

    indices = np.random.choice(
        n_samples,
        size=n_samples,
        replace=True
    )

    X_sample = X[indices]
    y_sample = y[indices]

    return X_sample, y_sample


def random_feature_subset(n_features, max_features):
    """
    Randomly select a subset of feature indices.
    """

    if n_features <= 0:
        raise ValueError("n_features must be positive")
    if max_features is None:
        max_features = max(1, int(np.sqrt(n_features)))
    else:
        max_features = max(1, min(max_features, n_features))

    features = np.random.choice(
        n_features,
        size=max_features,
        replace=False
    )

    return features


class RandomForestClassifier:

    def __init__(self, n_trees=10, max_depth=5, max_features=None):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.max_features = max_features
        self.trees = []

    def fit(self, X, y):
        """
        Train multiple decision trees using bootstrap samples.
        """

        self.trees = []

        for _ in range(self.n_trees):

            X_sample, y_sample = bootstrap_sample(X, y)

            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                max_features=random_feature_subset(
                    X.shape[1],
                    self.max_features
                ).shape[0]
            )

            tree.fit(X_sample, y_sample)

            self.trees.append(tree)

        return self

    def predict(self, X):
        """
        Predict classes using majority voting from all trees.
        """

        tree_predictions = []

        for tree in self.trees:
            predictions = tree.predict(X)
            tree_predictions.append(predictions)

        tree_predictions = np.array(tree_predictions)

        final_predictions = []

        for sample_predictions in tree_predictions.T:

            values, counts = np.unique(
                sample_predictions,
                return_counts=True
            )

            final_predictions.append(
                values[np.argmax(counts)]
            )

        return np.array(final_predictions)