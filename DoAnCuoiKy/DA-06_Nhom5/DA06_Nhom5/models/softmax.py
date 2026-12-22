"""Softmax Regression tự cài đặt bằng NumPy."""

import numpy as np


class SoftmaxRegression:
    def __init__(
        self,
        learning_rate=0.05,
        epochs=3000,
        l2=0.01,
        random_state=42,
        print_every=500,
    ):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2
        self.random_state = random_state
        self.print_every = print_every
        self.W = None
        self.b = None
        self.classes_ = None
        self.loss_history_ = []

    @staticmethod
    def _softmax(scores):
        # Trừ max để tránh tràn số khi tính exp.
        scores = scores - np.max(scores, axis=1, keepdims=True)
        exp_scores = np.exp(scores)
        return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    def fit(self, X, y, class_weights=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)

        n_samples, n_features = X.shape
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)

        if not np.array_equal(self.classes_, np.arange(n_classes)):
            raise ValueError("Nhãn y cần được mã hóa liên tục từ 0 đến K-1.")

        rng = np.random.default_rng(self.random_state)
        self.W = rng.normal(0, 0.01, size=(n_features, n_classes))
        self.b = np.zeros((1, n_classes))

        Y = np.eye(n_classes)[y]
        if class_weights is None:
            sample_weights = np.ones(n_samples)
        else:
            class_weights = np.asarray(class_weights, dtype=float)
            sample_weights = class_weights[y]

        weight_sum = np.sum(sample_weights)

        for epoch in range(1, self.epochs + 1):
            scores = X @ self.W + self.b
            probabilities = self._softmax(scores)

            # Weighted cross-entropy.
            eps = 1e-12
            log_likelihood = -np.sum(
                sample_weights[:, None] * Y * np.log(probabilities + eps)
            ) / weight_sum
            l2_loss = (self.l2 / 2) * np.sum(self.W ** 2)
            loss = log_likelihood + l2_loss
            self.loss_history_.append(float(loss))

            # Gradient của weighted cross-entropy + L2.
            error = (probabilities - Y) * sample_weights[:, None]
            error /= weight_sum
            grad_W = X.T @ error + self.l2 * self.W
            grad_b = np.sum(error, axis=0, keepdims=True)

            self.W -= self.learning_rate * grad_W
            self.b -= self.learning_rate * grad_b

            if self.print_every and (
                epoch == 1 or epoch % self.print_every == 0 or epoch == self.epochs
            ):
                print(f"Epoch {epoch:4d}/{self.epochs} - Loss: {loss:.6f}")

        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        return self._softmax(X @ self.W + self.b)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)
