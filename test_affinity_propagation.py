import time

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.cluster import AffinityPropagation as SklearnAP

from main import AffinityPropagation


# helpers
def similarity_matrix(X, preference="median"):
    """Negative squared Euclidean distance with the preference on the diagonal."""
    diff = X[:, np.newaxis, :] - X[np.newaxis, :, :]
    S = -np.sum(diff ** 2, axis=2).astype(float)
    pref = {"median": np.median, "min": np.min}[preference](S)
    np.fill_diagonal(S, pref)
    return S


def clusters_as_sets(labels):
    """labels_ -> set of frozensets of point indices, so label numbering doesn't matter."""
    labels = np.asarray(labels)
    return {frozenset(np.where(labels == c)[0].tolist()) for c in np.unique(labels)}

def adjusted_rand_index(labels_true, labels_pred):
    labels_true = np.asarray(labels_true)
    labels_pred = np.asarray(labels_pred)

    n = len(labels_true)

    true_classes, true_inverse = np.unique(labels_true, return_inverse=True)
    pred_classes, pred_inverse = np.unique(labels_pred, return_inverse=True)

    contingency = np.zeros((len(true_classes), len(pred_classes)), dtype=int)
    np.add.at(contingency, (true_inverse, pred_inverse), 1)

    # Number of pairs in each cell with a simple n*(n-1)/2
    sum_comb = lambda x: np.sum(x * (x - 1) / 2)

    index = sum_comb(contingency)
    row_sum = sum_comb(contingency.sum(axis=1))
    col_sum = sum_comb(contingency.sum(axis=0))
    total = sum_comb(np.array([n]))

    expected_index = row_sum * col_sum / total
    max_index = (row_sum + col_sum) / 2

    denominator = max_index - expected_index

    if denominator == 0:
        return 1.0

    return (index - expected_index) / denominator

# fixtures
@pytest.fixture
def X_toy():
    rng = np.random.default_rng(42)
    return np.vstack([
        rng.normal(loc=[0, 0], scale=0.3, size=(5, 2)),
        rng.normal(loc=[10, 10], scale=0.3, size=(5, 2)),
        rng.normal(loc=[0, 10], scale=0.3, size=(5, 2)),
    ])


@pytest.fixture
def fitted_toy(X_toy):
    ap = AffinityPropagation(similarity_matrix(X_toy), damping_factor=0.6)
    ap.fit()
    return ap


@pytest.fixture(scope="module")
def fitted_iris():
    X = load_iris().data
    ap = AffinityPropagation(similarity_matrix(X), damping_factor=0.6)
    ap.fit()
    return ap


# 1. construction
class TestConstruction:
    def test_r_and_a_start_as_zeros_with_shape_of_s(self):
        S = np.full((4, 4), -1.0)
        ap = AffinityPropagation(S)
        assert ap.R.shape == S.shape and ap.A.shape == S.shape
        assert np.all(ap.R == 0) and np.all(ap.A == 0)

    @pytest.mark.parametrize("bad", [0, -0.5, 1.0, 1.5])
    def test_invalid_damping_raises(self, bad):
        with pytest.raises(ValueError):
            AffinityPropagation(np.zeros((3, 3)), damping_factor=bad)

    @pytest.mark.parametrize("ok", [0.5, 0.6, 0.9])
    def test_valid_damping_accepted(self, ok):
        ap = AffinityPropagation(np.zeros((3, 3)), damping_factor=ok)
        assert ap.damping_factor == ok

    def test_integer_similarity_matrix_does_not_truncate_messages(self):
        # Same S once as int, once as float -> results must be identical.
        S_int = np.array([[-1, -2, -5], [-2, -1, -3], [-5, -3, -1]])
        ap_int = AffinityPropagation(S_int)
        ap_float = AffinityPropagation(S_int.astype(float))
        ap_int.fit(max_iter=5)
        ap_float.fit(max_iter=5)
        np.testing.assert_allclose(ap_int.R, ap_float.R)
        np.testing.assert_allclose(ap_int.A, ap_float.A)


# 2. single updates (hand-computed)
class TestUpdates:
    S = np.array([[-1.0, -2.0, -5.0],
                  [-2.0, -1.0, -3.0],
                  [-5.0, -3.0, -1.0]])

    def test_responsibility_first_iteration(self):
        # With A = 0:  R[i,k] = S[i,k] - max_{k' != k} S[i,k']
        expected = np.array([[ 1.0, -1.0, -4.0],
                             [-1.0,  1.0, -2.0],
                             [-4.0, -2.0,  2.0]])
        ap = AffinityPropagation(self.S.copy())
        ap._calculate_r()
        np.testing.assert_allclose(ap.R, expected)

    def test_responsibility_uses_availability(self):
        # A shifts which competitor is the max; check one entry by hand.
        ap = AffinityPropagation(self.S.copy())
        ap.A = np.array([[0.0, -10.0, 0.0],
                         [0.0,   0.0, 0.0],
                         [0.0,   0.0, 0.0]])
        ap._calculate_r()
        # row 0, k=0: competitors are S+A = [-12, -5] -> max -5 -> R = -1 - (-5) = 4
        assert ap.R[0, 0] == pytest.approx(4.0)

    def test_availability(self):
        # Hand-computed from the formulas:
        #   A[k,k] = sum_{i' != k} max(0, R[i',k])
        #   A[i,k] = min(0, R[k,k] + sum_{i' not in {i,k}} max(0, R[i',k]))
        R = np.array([[-1.0,  2.0,  0.0],
                      [ 3.0, -2.0,  1.0],
                      [ 1.0,  4.0, -3.0]])
        expected = np.array([[4.0, 0.0, -2.0],
                             [0.0, 6.0, -3.0],
                             [0.0, 0.0,  1.0]])
        ap = AffinityPropagation(np.zeros((3, 3)))
        ap.R = R
        ap._calculate_a()
        np.testing.assert_allclose(ap.A, expected)

    def test_off_diagonal_availability_never_positive(self, X_toy):
        ap = AffinityPropagation(similarity_matrix(X_toy), damping_factor=0.6)
        ap.fit(max_iter=10)
        off_diag = ap.A[~np.eye(len(X_toy), dtype=bool)]
        assert np.all(off_diag <= 1e-12)


# 3. end-to-end on toy data
class TestToyData:
    def test_finds_three_clusters(self, fitted_toy):
        assert len(fitted_toy.cluster_centers_indices_) == 3

    def test_clusters_match_blobs(self, fitted_toy):
        expected = {frozenset(range(0, 5)), frozenset(range(5, 10)), frozenset(range(10, 15))}
        assert clusters_as_sets(fitted_toy.labels_) == expected

    def test_deterministic(self, X_toy):
        runs = []
        for _ in range(2):
            ap = AffinityPropagation(similarity_matrix(X_toy), damping_factor=0.6)
            ap.fit()
            runs.append(clusters_as_sets(ap.labels_))
        assert runs[0] == runs[1]

    @pytest.mark.parametrize("damping", [0.5, 0.6, 0.9])
    def test_high_damping_still_finds_three_clusters(self, X_toy, damping):
        ap = AffinityPropagation(similarity_matrix(X_toy), damping_factor=damping)
        ap.fit(max_iter=1000)
        assert len(ap.cluster_centers_indices_) == 3

    def test_same_partition_as_sklearn(self, X_toy):
        # Compare the PARTITION, not the exemplar indices: COS APPARENTLY sklearn does an extra
        # refinement step at the end that can pick a different exemplar inside a cluster. (°ロ°)
        sk = pytest.importorskip("sklearn.cluster")
        S = similarity_matrix(X_toy)
        ours_st = time.perf_counter()
        ours = AffinityPropagation(S.copy(), damping_factor=0.6)
        ours.fit()
        ours_end = time.perf_counter()
        final_ours = ours_end - ours_st
        sk_st = time.perf_counter()
        ref = sk.AffinityPropagation(affinity="precomputed", preference=S[0, 0],
                                     damping=0.6, random_state=0).fit(S)
        sk_end = time.perf_counter()
        final_sk = sk_end - sk_st

        assert final_ours >= final_sk
        assert clusters_as_sets(ours.labels_) == clusters_as_sets(ref.labels_)
        print(f"Our time {final_ours} vs Sk time {final_sk}")

    def test_compare_with_sklearn(self):
        sk = pytest.importorskip("sklearn.cluster")

        iris = load_iris()
        X = iris.data
        y = iris.target
        S = similarity_matrix(X)

        # Our implementation
        ours = AffinityPropagation(S.copy(), damping_factor=0.6)
        ours.fit()
        # Scikit-learn reference
        reference = sk.AffinityPropagation(
            affinity="precomputed",
            preference=S[0, 0],
            damping=0.6,
            random_state=0
        ).fit(S)
        # Calculate ARI against ground truth
        ours_ari = adjusted_rand_index(y, ours.labels_)
        reference_ari = adjusted_rand_index(y, reference.labels_)

        print(f"Our clusters: {len(ours.cluster_centers_indices_)}")
        print(f"Sk clusters: {len(reference.cluster_centers_indices_)}")

        print(f"Our ARI: {ours_ari:.4f}")
        print(f"Sk ARI: {reference_ari:.4f}")


# 4. structural properties on Iris
class TestIris:
    def test_every_point_has_a_valid_label(self, fitted_iris):
        labels = fitted_iris.labels_
        assert labels.shape == (150,)
        assert labels.min() >= 0
        assert labels.max() < len(fitted_iris.cluster_centers_indices_)

    def test_every_cluster_is_non_empty(self, fitted_iris):
        n_clusters = len(fitted_iris.cluster_centers_indices_)
        assert set(fitted_iris.labels_) == set(range(n_clusters))

    def test_exemplar_is_member_of_its_own_cluster(self, fitted_iris):
        for label, k in enumerate(fitted_iris.cluster_centers_indices_):
            assert fitted_iris.labels_[k] == label

    def test_lower_preference_gives_fewer_or_equal_clusters(self):
        X = load_iris().data
        counts = {}
        for pref in ("median", "min"):
            ap = AffinityPropagation(similarity_matrix(X, pref), damping_factor=0.6)
            ap.fit()
            counts[pref] = len(ap.cluster_centers_indices_)
        assert counts["min"] <= counts["median"]

    def test_same_partition_as_sklearn(self, X_toy):
        S = similarity_matrix(X_toy)

        # Your implementation
        ours = AffinityPropagation(S.copy(), damping_factor=0.6)
        ours.fit()

        # Scikit-learn reference implementation
        reference = SklearnAP(
            affinity="precomputed",
            preference=S[0, 0],
            damping=0.6,
            random_state=0
        ).fit(S)

        assert clusters_as_sets(ours.labels_) == clusters_as_sets(reference.labels_)

class TestLabels:
    def test_labels_shape_and_range(self, fitted_toy):
        labels = fitted_toy.labels_
        assert labels.shape == (15,)
        assert set(labels) == set(range(len(fitted_toy.cluster_centers_indices_)))

    def test_labels_consistent_with_clusters(self, fitted_toy):
        labels = fitted_toy.labels_
        for blob in (range(0, 5), range(5, 10), range(10, 15)):
            assert len(set(labels[list(blob)])) == 1
        assert len(set(labels)) == 3

    def test_exemplar_label_points_to_itself(self, fitted_toy):
        centers = fitted_toy.cluster_centers_indices_
        for label, k in enumerate(centers):
            assert fitted_toy.labels_[k] == label