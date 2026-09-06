import numpy as np

from src.metrics import information_gain


class Node:
    def __init__(
        self,
        feature=None,
        threshold=None,
        left=None,
        right=None,
        value=None
    ):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value


class DecisionTreeClassifier:

    def __init__(self, max_depth=5, max_features=None):
        self.max_depth = max_depth
        self.max_features = max_features
        self.root = None

    def _split(self, x, y, feature, threshold):
        """
        Split dataset based on a feature and threshold.
        """

        left_mask = x[:, feature] <= threshold
        right_mask = x[:, feature] > threshold

        x_left = x[left_mask]
        y_left = y[left_mask]

        x_right = x[right_mask]
        y_right = y[right_mask]

        return x_left, y_left, x_right, y_right

    def _best_split(self, x, y):
        """
        Find the feature and threshold that produce
        the highest Information Gain.
        """

        best_gain = -1
        best_feature = None
        best_threshold = None

        n_features = x.shape[1]

        if self.max_features is None:
            feature_indices = np.arange(n_features)
        else:
            feature_indices = np.random.choice(
                n_features,
                size=min(self.max_features, n_features),
                replace=False
            )

        for feature in feature_indices:

            thresholds = np.unique(x[:, feature])

            for threshold in thresholds:

                x_left, y_left, x_right, y_right = self._split(
                    x,
                    y,
                    feature,
                    threshold
                )

                if len(y_left) == 0 or len(y_right) == 0:
                    continue

                gain = information_gain(
                    y,
                    y_left,
                    y_right
                )

                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_threshold = threshold

        return best_feature, best_threshold, best_gain

    def _most_common_label(self, y):
        """
        Return the most common class label.
        """

        values, counts = np.unique(
            y,
            return_counts=True
        )

        return values[np.argmax(counts)]

    def _build_tree(self, x, y, depth=0):
        """
        Recursively build the decision tree.
        """

        # Stopping criterion: pure node
        if len(np.unique(y)) == 1:
            return Node(value=y[0])

        # Stopping criterion: maximum depth
        if depth >= self.max_depth:
            return Node(
                value=self._most_common_label(y)
            )

        feature, threshold, gain = self._best_split(x, y)

        # No useful split found
        if feature is None or gain <= 0:
            return Node(
                value=self._most_common_label(y)
            )

        x_left, y_left, x_right, y_right = self._split(
            x,
            y,
            feature,
            threshold
        )

        left_child = self._build_tree(
            x_left,
            y_left,
            depth + 1
        )

        right_child = self._build_tree(
            x_right,
            y_right,
            depth + 1
        )

        return Node(
            feature=feature,
            threshold=threshold,
            left=left_child,
            right=right_child
        )

    def fit(self, x, y):
        """
        Train the decision tree.
        """

        self.root = self._build_tree(x, y)

        return self

    def _predict_one(self, x, node):
        """
        Predict one sample recursively.
        """

        if node.value is not None:
            return node.value

        if x[node.feature] <= node.threshold:
            return self._predict_one(
                x,
                node.left
            )

        return self._predict_one(
            x,
            node.right
        )

    def predict(self, x):
        """
        Predict classes for multiple samples.
        """

        predictions = []

        for sample in x:
            prediction = self._predict_one(
                sample,
                self.root
            )

            predictions.append(prediction)

        return np.array(predictions)