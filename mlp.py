import numpy as np


class MLPClassifier:
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / input_dim), size=(input_dim, hidden_dim)).astype(np.float32)
        self.b1 = np.zeros((1, hidden_dim), dtype=np.float32)
        self.W2 = rng.normal(0.0, np.sqrt(1.0 / hidden_dim), size=(hidden_dim, num_classes)).astype(np.float32)
        self.b2 = np.zeros((1, num_classes), dtype=np.float32)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp_vals = np.exp(shifted)
        return exp_vals / exp_vals.sum(axis=1, keepdims=True)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        h = np.maximum(0.0, X @ self.W1 + self.b1)
        return self._softmax(h @ self.W2 + self.b2)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def train_step(self, X: np.ndarray, y: np.ndarray, lr: float = 0.02, l2: float = 1e-4) -> float:
        n = X.shape[0]
        y_oh = np.eye(self.W2.shape[1], dtype=np.float32)[y]

        # Forward
        z1 = X @ self.W1 + self.b1
        h1 = np.maximum(0.0, z1)
        probs = self._softmax(h1 @ self.W2 + self.b2)

        ce = -np.mean(np.sum(y_oh * np.log(probs + 1e-12), axis=1))
        reg = 0.5 * l2 * (np.sum(self.W1**2) + np.sum(self.W2**2))
        loss = float(ce + reg)

        # Backprop
        dz2 = (probs - y_oh) / n
        dW2 = h1.T @ dz2 + l2 * self.W2
        db2 = dz2.sum(axis=0, keepdims=True)

        dh1 = dz2 @ self.W2.T
        dz1 = dh1 * (z1 > 0.0)
        dW1 = X.T @ dz1 + l2 * self.W1
        db1 = dz1.sum(axis=0, keepdims=True)

        self.W1 -= lr * dW1
        self.b1 -= lr * db1
        self.W2 -= lr * dW2
        self.b2 -= lr * db2
        return loss