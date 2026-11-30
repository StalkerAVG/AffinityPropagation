import numpy as np
from sklearn.datasets import load_iris

class AffinityPropagation:
    def __init__(self, S: np.array, damping_factor: float = 0.5, **kwargs):
        self.S = S.astype(float)
        self.R = np.zeros_like(self.S)
        self.A = np.zeros_like(self.S)
        self.damping_factor = damping_factor
        self.num_rows = S.shape[0]
        self.num_cols = S.shape[1]
        self.exemplars = np.array(False, dtype=bool)

    @property
    def damping_factor(self):
        return self._damping_factor

    @damping_factor.setter
    def damping_factor(self, value):
        if 0 < value <=0.9:
            self._damping_factor = value
        else:
            raise ValueError("damping_factor must be between 0 and 1")

    def _calculate_r(self):
        for col in range(self.num_cols):
            for row in range(self.num_rows):
                row_copy = (self.S[row, :] + self.A[row, :]).copy()
                row_copy[col] = -np.inf
                self.R[row, col] = self.S[row, col] - np.max(row_copy)

    def _calculate_a(self):
        for col in range(self.num_cols):
            for row in range(self.num_rows):
                col_copy = self.R[:, col].copy()
                col_copy[row] = 0
                col_copy[col] = 0
                right_formula = np.sum(np.maximum(0, col_copy))
                if row == col:
                    self.A[row, col] = right_formula
                else:
                    self.A[row, col] = min(0, self.R[col, col] + right_formula)

    def _determine_exemplars(self):
        self.exemplars = np.diag(self.A + self.R) > 0
        self.assigned_exemplars = {
            k: [k] for k in np.where(self.exemplars)[0]
        }

    def _assign_exemplars(self):
        scores = (self.A + self.R)[:, self.exemplars]
        labels = np.argmax(scores, axis=1)
        exemplar_indices = np.where(self.exemplars)[0]
        labels[self.exemplars] = np.arange(len(exemplar_indices))
        self.labels_ = labels
        self.cluster_centers_indices_ = exemplar_indices

    def fit(self, max_iter=200, convergence_iter=15):
        exemplar_history = []
        for iteration in range(max_iter):
            old_R = self.R.copy()
            old_A = self.A.copy()

            self._calculate_r()
            self.R = self.damping_factor * old_R + (1 - self.damping_factor) * self.R


            self._calculate_a()
            self.A = self.damping_factor * old_A + (1 - self.damping_factor) * self.A

            self._determine_exemplars()

            # Save current exemplar mask
            exemplar_history.append(self.exemplars.copy())

            # Check convergence
            if self.exemplars.any() and len(exemplar_history) >= convergence_iter:
                recent = exemplar_history[-convergence_iter:]

                if all(np.array_equal(recent[0], mask) for mask in recent[1:]):
                    break
        # Final cluster assignment
        self._assign_exemplars()
        return self


if __name__ == '__main__':
    iris = load_iris()
    X = iris.data  # shape (150, 4)
    y = iris.target  # true labels 0/1/2, only for evaluating at the end

    # Toy data: 3 tight blobs far apart
    rng = np.random.default_rng(42)
    X_toy = np.vstack([
        rng.normal(loc=[0, 0], scale=0.3, size=(5, 2)),
        rng.normal(loc=[10, 10], scale=0.3, size=(5, 2)),
        rng.normal(loc=[0, 10], scale=0.3, size=(5, 2)),
    ])

    diff = X[:, np.newaxis, :] - X[np.newaxis, :, :]
    S = -np.sum(diff ** 2, axis=2)
    np.fill_diagonal(S, np.median(S))
    propagation = AffinityPropagation(S, damping_factor=0.6)
    propagation.fit(max_iter=200)
    print(propagation.labels_)


