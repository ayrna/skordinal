"""Tests for the ordinal decision tree classifier."""

import re
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.exceptions import NotFittedError
from sklearn.tree import DecisionTreeClassifier, export_text

from skordinal.tree import OrdinalDecisionTreeClassifier

PROBLEM_KINDS = ("continuous", "discrete", "duplicated", "mixed")
N_PROBLEMS = 200


@pytest.fixture
def nan_data(ordinal_data):
    """Return the ordinal problem with a missing value in every seventh sample."""
    X, y = ordinal_data
    X = X.copy()
    X[::7, 1] = np.nan
    return X, y


def _make_problem(seed):
    """Generate a seeded problem of 2 to 6 classes with ties among split gains."""
    # Cycle the kind and the number of classes with the seed, and draw the size
    rng = np.random.RandomState(seed)
    kind = PROBLEM_KINDS[seed % len(PROBLEM_KINDS)]
    n_classes = 2 + seed % 5
    n_samples = rng.randint(15, 81)
    n_features = rng.randint(1, 6)

    # Draw features of the kind, with few levels in the discrete ones
    if kind == "continuous":
        X = rng.randn(n_samples, n_features)
    else:
        n_levels = rng.randint(2, 7)
        X = rng.randint(0, n_levels, size=(n_samples, n_features)).astype(float)
        if kind == "duplicated":
            X = np.hstack([X, X[:, :1]])
        elif kind == "mixed":
            X = np.hstack([X, rng.randn(n_samples, 1)])

    # Cut a noisy linear score into classes of equal size, so every class is present
    latent = X @ rng.randn(X.shape[1]) + rng.uniform(0.2, 2.0) * rng.randn(n_samples)
    y = np.empty(n_samples, dtype=int)
    y[np.argsort(latent, kind="stable")] = np.arange(n_samples) * n_classes // n_samples
    return X, y


def _ogini(y, n_classes):
    """Return the exact ordinal Gini impurity of the labels y."""
    cumulative = np.cumsum(np.bincount(y, minlength=n_classes))[:-1]
    return Fraction(int(np.sum(cumulative * (len(y) - cumulative))), len(y) ** 2)


def _exact_gains(X32, y, n_classes):
    """Return the exact OGini decrease of every split of a node by brute force."""
    parent, n, gains = _ogini(y, n_classes), len(y), {}
    for j in range(X32.shape[1]):
        values = np.unique(X32[:, j]).astype(np.float64)
        # Take the midpoints in float64, as the splitter does
        for threshold in values[:-1] / 2.0 + values[1:] / 2.0:
            left = X32[:, j] <= threshold
            gains[j, threshold] = (
                parent
                - Fraction(int(left.sum()), n) * _ogini(y[left], n_classes)
                - Fraction(int((~left).sum()), n) * _ogini(y[~left], n_classes)
            )
    return gains


def _assert_same_tree(clf_a, clf_b):
    """Assert two fitted trees have the same structure, thresholds and values."""
    for name in ("children_left", "children_right", "feature", "threshold", "value"):
        assert_array_equal(getattr(clf_a.tree_, name), getattr(clf_b.tree_, name))


def test_ordinal_tree_delegates_to_estimator(ordinal_data):
    """Tree attributes, parameters and methods are those of estimator_."""
    X, y = ordinal_data
    clf = OrdinalDecisionTreeClassifier(max_depth=4, random_state=0).fit(X, y)
    tree = clf.estimator_

    # Expect a single-output tree over the classes with the parameters of clf
    assert isinstance(tree, DecisionTreeClassifier)
    assert tree.get_params() == {
        **DecisionTreeClassifier().get_params(),
        **clf.get_params(),
    }
    assert clf.n_classes_ == tree.n_classes_ == len(clf.classes_)
    assert clf.n_outputs_ == tree.n_outputs_ == 1

    # Compare the attributes and methods of the tree with those of estimator_
    assert clf.tree_ is tree.tree_
    assert clf.max_features_ == tree.max_features_
    assert_array_equal(clf.feature_importances_, tree.feature_importances_)
    assert_array_equal(clf.apply(X), tree.apply(X))
    assert (clf.decision_path(X) != tree.decision_path(X)).nnz == 0
    assert clf.get_depth() == tree.get_depth()
    assert clf.get_n_leaves() == tree.get_n_leaves()


@pytest.mark.parametrize("criterion", ["ogini", "gini"])
def test_ordinal_tree_estimator_leaf_counts(nan_data, criterion):
    """The leaves of estimator_ hold the class weights of the samples reaching them."""
    X, y = nan_data
    clf = OrdinalDecisionTreeClassifier(
        criterion=criterion, max_depth=3, random_state=0
    ).fit(X, y)

    # Read the class weights of each leaf from the exported text
    text = export_text(clf.estimator_, show_weights=True)
    exported = [
        np.array(weights.split(", "), dtype=float)
        for weights in re.findall(r"weights: \[([^\]]*)\]", text)
    ]

    # Count the training samples of each class in each leaf, missing values included
    y_enc = np.searchsorted(clf.classes_, y)
    leaves = clf.apply(X)
    expected = [
        np.bincount(y_enc[leaves == leaf], minlength=clf.n_classes_)
        for leaf in np.flatnonzero(clf.tree_.children_left == -1)
    ]

    assert_array_equal(exported, expected)


def test_ordinal_tree_fractions_with_fractional_weights(ordinal_data):
    """Pure leaves hold exactly 1 and every node sums to 1 under fractional weights."""
    X, y = ordinal_data
    sample_weight = np.random.default_rng(0).uniform(0.1, 1.0, len(y))
    clf = OrdinalDecisionTreeClassifier(random_state=0).fit(X, y, sample_weight)

    # Find the nodes whose training samples all belong to one class
    values = clf.tree_.value[:, 0]
    pure = np.count_nonzero(values, axis=1) == 1

    assert pure.any()
    assert_array_equal(values[pure].max(axis=1), 1.0)
    assert_allclose(values.sum(axis=1), 1.0)


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda clf, X: clf.apply(X), id="apply"),
        pytest.param(lambda clf, X: clf.decision_path(X), id="decision_path"),
        pytest.param(lambda clf, X: clf.get_depth(), id="get_depth"),
        pytest.param(lambda clf, X: clf.get_n_leaves(), id="get_n_leaves"),
        pytest.param(lambda clf, X: clf.tree_, id="tree_"),
        pytest.param(lambda clf, X: clf.max_features_, id="max_features_"),
    ],
)
def test_ordinal_tree_unfitted_methods_raise(X, call):
    """The tree methods and properties raise NotFittedError before fit."""
    with pytest.raises(NotFittedError, match="is not fitted yet"):
        call(OrdinalDecisionTreeClassifier(), X)


@pytest.mark.parametrize("method", ["apply", "decision_path"])
def test_ordinal_tree_rejects_wrong_n_features(X, y, method):
    """apply and decision_path reject X with another number of features."""
    clf = OrdinalDecisionTreeClassifier(random_state=0).fit(X, y)

    with pytest.raises(ValueError, match="X has 1 features"):
        getattr(clf, method)(X[:, :1])


@pytest.mark.parametrize(
    "class_counts, tied_class",
    [
        pytest.param([2, 2], 0, id="two-classes"),
        pytest.param([2, 2, 2], 0, id="three-classes"),
        pytest.param([2, 2, 2, 2], 0, id="four-classes"),
        pytest.param([1, 2, 2], 1, id="upper-pair"),
        pytest.param([3, 1, 3], 0, id="outer-pair"),
    ],
)
def test_ordinal_tree_tie_predicts_lower_class(class_counts, tied_class):
    """An exact tie of leaf fractions goes to the lower class."""
    y = np.repeat(np.arange(len(class_counts)), class_counts)
    X = np.zeros((y.shape[0], 1))
    clf = OrdinalDecisionTreeClassifier(random_state=0).fit(X, y)

    proba = np.array(class_counts) / y.shape[0]
    assert_allclose(clf.predict_proba(X[:1])[0], proba)
    assert_array_equal(clf.predict(X[:1]), clf.classes_[[tied_class]])


def test_ordinal_tree_optimal_ogini_splits():
    """Every split has the maximum exact OGini decrease of its node."""
    for seed in range(N_PROBLEMS):
        X, y = _make_problem(seed)
        X32, n_classes = X.astype(np.float32), y.max() + 1
        tree = OrdinalDecisionTreeClassifier(random_state=0).fit(X, y).tree_

        # Walk the tree from the root with the training samples of each node
        nodes = [(0, np.arange(len(y)))]
        while nodes:
            node, samples = nodes.pop()
            gains = _exact_gains(X32[samples], y[samples], n_classes)
            feature, threshold = tree.feature[node], tree.threshold[node]

            # Expect a leaf without a useful split, or the split of the largest gain
            if feature < 0:
                assert len(np.unique(y[samples])) == 1 or not gains, f"seed {seed}"
                continue
            best = max(gains.values())
            assert gains.get((feature, threshold)) == best, f"seed {seed}"

            # Send the samples of the node to its children
            left = X32[samples, feature] <= threshold
            nodes.append((tree.children_left[node], samples[left]))
            nodes.append((tree.children_right[node], samples[~left]))


@pytest.mark.parametrize("seed", range(4), ids=PROBLEM_KINDS)
def test_ordinal_tree_impurity_in_ogini_units(seed):
    """The impurity of every node of tree_ is the exact OGini of its samples."""
    X, y = _make_problem(seed)
    clf = OrdinalDecisionTreeClassifier(random_state=0).fit(X, y)

    node_samples = clf.decision_path(X).T.tocsr()
    expected_impurity = [
        float(_ogini(y[node_samples[node].indices], y.max() + 1))
        for node in range(clf.tree_.node_count)
    ]
    assert_allclose(clf.tree_.impurity, expected_impurity)


@pytest.mark.parametrize(
    "name, value",
    [
        ("criterion", "gini"),
        ("criterion", "entropy"),
        ("criterion", "log_loss"),
        ("splitter", "random"),
        ("max_depth", 3),
        ("min_samples_split", 10),
        ("min_samples_leaf", 5),
        ("min_weight_fraction_leaf", 0.1),
        ("max_features", 2),
        ("max_leaf_nodes", 5),
        ("min_impurity_decrease", 0.02),
        pytest.param("class_weight", {0: 1.0, 1: 3.0, 2: 0.5}, id="class_weight"),
        ("ccp_alpha", 0.02),
    ],
)
def test_ordinal_tree_nominal_is_decision_tree(ordinal_data, name, value):
    """A nominal criterion gives the DecisionTreeClassifier of the same parameters."""
    X, y = ordinal_data
    params = {"criterion": "gini", "random_state": 0, name: value}

    clf = OrdinalDecisionTreeClassifier(**params).fit(X, y)
    reference = DecisionTreeClassifier(**params).fit(X, y)

    _assert_same_tree(clf, reference)
    assert_array_equal(clf.predict_proba(X), reference.predict_proba(X))


def test_ordinal_tree_nominal_categorical_order(ordinal_data):
    """With a nominal criterion predict_proba follows an ordered categorical y."""
    X, y = ordinal_data
    names = np.array(["low", "mid", "high"])
    y_categorical = pd.Series(pd.Categorical(names[y], categories=names, ordered=True))
    params = {"criterion": "gini", "random_state": 0}

    clf = OrdinalDecisionTreeClassifier(**params).fit(X, y_categorical)
    reference = OrdinalDecisionTreeClassifier(**params).fit(X, y)

    assert_array_equal(clf.classes_, names)
    assert_array_equal(clf.predict_proba(X), reference.predict_proba(X))


@pytest.mark.parametrize("seed", range(4), ids=PROBLEM_KINDS)
def test_ordinal_tree_min_impurity_decrease(seed):
    """The root splits only when min_impurity_decrease is below its OGini decrease."""
    X, y = _make_problem(seed)
    gains = _exact_gains(X.astype(np.float32), y, y.max() + 1)
    root_decrease = float(max(gains.values()))

    above = OrdinalDecisionTreeClassifier(
        min_impurity_decrease=root_decrease * (1 + 1e-6), random_state=0
    ).fit(X, y)
    below = OrdinalDecisionTreeClassifier(
        min_impurity_decrease=root_decrease * (1 - 1e-6), random_state=0
    ).fit(X, y)

    assert above.get_n_leaves() == 1
    assert below.get_n_leaves() > 1


@pytest.mark.parametrize("seed", range(4), ids=PROBLEM_KINDS)
def test_ordinal_tree_ccp_alpha_in_ogini_units(seed):
    """Each alpha of the pruning path, as ccp_alpha, gives the OGini of the path."""
    X, y = _make_problem(seed)
    clf = OrdinalDecisionTreeClassifier(random_state=0)
    path = clf.cost_complexity_pruning_path(X, y)

    for alpha in path.ccp_alphas:
        # Tied alphas prune together, so the tree is that of the last one
        step = np.searchsorted(path.ccp_alphas, alpha, side="right") - 1
        tree = clf.set_params(ccp_alpha=alpha).fit(X, y).tree_

        # Sum the OGini of the leaves, weighted by their share of the samples
        leaves = tree.children_left == -1
        shares = tree.weighted_n_node_samples[leaves] / tree.weighted_n_node_samples[0]
        leaf_ogini = (shares * tree.impurity[leaves]).sum()
        assert_allclose(leaf_ogini, path.impurities[step])


def test_ordinal_tree_pruning_path_unfitted(X, y):
    """cost_complexity_pruning_path does not fit the estimator."""
    clf = OrdinalDecisionTreeClassifier(random_state=0)
    clf.cost_complexity_pruning_path(X, y)

    with pytest.raises(NotFittedError, match="is not fitted yet"):
        clf.predict(X)


@pytest.mark.parametrize("splitter", ["best", "random"])
def test_ordinal_tree_nan_matches_decision_tree(nan_data, splitter):
    """With NaN in X the gini tree routes samples as DecisionTreeClassifier does."""
    X, y = nan_data
    params = {"criterion": "gini", "splitter": splitter, "random_state": 0}

    clf = OrdinalDecisionTreeClassifier(**params).fit(X, y)
    reference = DecisionTreeClassifier(**params).fit(X, y)

    _assert_same_tree(clf, reference)
    assert_array_equal(clf.apply(X), reference.apply(X))


@pytest.mark.parametrize("container", [sp.csc_array, sp.csr_array])
@pytest.mark.parametrize("criterion", ["ogini", "gini"])
def test_ordinal_tree_sparse_matches_dense(ordinal_data, criterion, container):
    """A sparse X gives the tree and the probabilities of its dense twin."""
    X, y = ordinal_data
    X = np.maximum(X, 0.0)
    params = {"criterion": criterion, "random_state": 0}

    clf = OrdinalDecisionTreeClassifier(**params).fit(container(X), y)
    reference = OrdinalDecisionTreeClassifier(**params).fit(X, y)

    assert_array_equal(clf.tree_.threshold, reference.tree_.threshold)
    assert_array_equal(clf.tree_.value, reference.tree_.value)
    assert_array_equal(clf.predict_proba(container(X)), reference.predict_proba(X))


def test_ordinal_tree_rejects_int64_sparse(X, y):
    """Prediction rejects a CSR X with int64 indices as DecisionTreeClassifier does."""
    clf = OrdinalDecisionTreeClassifier(random_state=0).fit(sp.csr_array(X), y)
    X_csr = sp.csr_array(X)
    X_csr.indices = X_csr.indices.astype(np.int64)
    X_csr.indptr = X_csr.indptr.astype(np.int64)

    with pytest.raises(ValueError, match="No support for np.int64 index"):
        clf.predict(X_csr)
