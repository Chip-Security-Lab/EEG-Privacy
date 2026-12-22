"""Independent downstream method. Only (n,22,750) reconstructed EEG and training labels."""

import numpy as np


def extract(waves):
    assert waves.ndim == 3 and waves.shape[1:] == (22, 750)
    out = []
    for k in range(0, len(waves), 128):
        w = waves[k : k + 128].astype(np.float64).reshape(-1, 22, 3, 250)
        b = np.fft.rfft(w, axis=-1)[..., 13:30]
        u = np.log(np.maximum(1e-12, np.sum(b.real**2 + b.imag**2, axis=(-2, -1))))
        out.append(u - u.mean(axis=1, keepdims=True))
    return np.vstack(out)


class WaveformLDA:
    def fit(self, train_waves, training_labels):
        A = extract(train_waves)
        self.mean = A.mean(0)
        self.scale = np.maximum(A.std(0), 1e-10)
        A = (A - self.mean) / self.scale
        self.labels = np.unique(training_labels)
        centers = np.stack([A[training_labels == c].mean(0) for c in self.labels])
        cov = sum(
            (A[training_labels == c] - m).T @ (A[training_labels == c] - m)
            for c, m in zip(self.labels, centers)
        ) / len(A)
        self.W = np.linalg.solve(cov + 0.4 * np.eye(22), centers.T)
        self.offset = -0.5 * np.einsum("ij,ji->i", centers, self.W)
        return self

    def predict(self, test_waves):
        x = (extract(test_waves) - self.mean) / self.scale
        return self.labels[np.argmax(x @ self.W + self.offset, axis=1)]
