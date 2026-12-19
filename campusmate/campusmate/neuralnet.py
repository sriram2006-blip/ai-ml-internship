"""A small deep neural network written with NumPy only (no deep learning library).

input -> dense 128 + ReLU -> dense 64 + ReLU -> dense (one score per class) -> softmax
Trained with backpropagation, dropout and the Adam optimiser.
"""
import numpy as np


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class NeuralNet:
    def __init__(self, sizes, seed=0):
        self.rng = np.random.default_rng(seed)
        self.weights = [self.rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes, sizes[1:])]
        self.biases = [np.zeros(b) for b in sizes[1:]]

    def forward(self, x, drop=0.0):
        """Return the output of every layer (needed for backpropagation)."""
        outputs = [x]
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = outputs[-1] @ w + b
            if i == len(self.weights) - 1:
                outputs.append(softmax(z))
            else:
                a = np.maximum(z, 0)
                if drop:
                    a = a * (self.rng.random(a.shape) >= drop) / (1 - drop)
                outputs.append(a)
        return outputs

    def predict_proba(self, x):
        return self.forward(x)[-1]

    def gradients(self, outputs, y):
        """Backpropagation for the cross-entropy loss. y holds class numbers."""
        delta = outputs[-1].copy()
        delta[np.arange(len(y)), y] -= 1
        delta /= len(y)
        grads_w, grads_b = [], []
        for i in range(len(self.weights) - 1, -1, -1):
            grads_w.insert(0, outputs[i].T @ delta)
            grads_b.insert(0, delta.sum(axis=0))
            if i:
                delta = (delta @ self.weights[i].T) * (outputs[i] > 0)
        return grads_w, grads_b

    def loss(self, x, y):
        p = self.predict_proba(x)
        return float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())

    def fit(self, x, y, epochs=60, batch=16, lr=0.003, drop=0.3, decay=1e-4):
        params = self.weights + self.biases
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        step, history = 0, []
        for _ in range(epochs):
            order = self.rng.permutation(len(x))
            for start in range(0, len(x), batch):
                rows = order[start:start + batch]
                grads_w, grads_b = self.gradients(self.forward(x[rows], drop), y[rows])
                grads = [g + decay * w for g, w in zip(grads_w, self.weights)] + grads_b
                step += 1
                for i, (p, g) in enumerate(zip(params, grads)):
                    m[i] = 0.9 * m[i] + 0.1 * g
                    v[i] = 0.999 * v[i] + 0.001 * g * g
                    p -= lr * (m[i] / (1 - 0.9 ** step)) / (np.sqrt(v[i] / (1 - 0.999 ** step)) + 1e-8)
            history.append(self.loss(x, y))
        return history

    def save(self, path, labels):
        arrays = {f"w{i}": w for i, w in enumerate(self.weights)}
        arrays.update({f"b{i}": b for i, b in enumerate(self.biases)})
        np.savez(path, labels=np.array(labels), **arrays)

    @classmethod
    def load(cls, path):
        data = np.load(path, allow_pickle=False)
        net = cls.__new__(cls)
        layers = sum(1 for key in data.files if key.startswith("w"))
        net.weights = [data[f"w{i}"] for i in range(layers)]
        net.biases = [data[f"b{i}"] for i in range(layers)]
        net.rng = np.random.default_rng(0)
        return net, [str(label) for label in data["labels"]]
