"""Ordinal decision tree classifier."""

import numpy as np
from scipy.sparse import issparse
from sklearn.base import BaseEstimator, _fit_context, clone
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree._tree import ccp_pruning_path
from sklearn.utils import Bunch, check_consistent_length
from sklearn.utils._param_validation import StrOptions
from sklearn.utils.validation import check_is_fitted, validate_data

from skordinal.base import OrdinalClassifierMixin
from skordinal.utils.validation import (
    _check_sample_weight,
    _weight_by_class,
    check_ordinal_targets,
)


class OrdinalDecisionTreeClassifier(OrdinalClassifierMixin, BaseEstimator):
    """An ordinal decision tree classifier.

    With ``criterion="ogini"`` the tree is grown on the ordinal Gini impurity
    (OGini) of each node, ``sum_k C_k * (1 - C_k)`` with ``C_k`` the cumulative
    frequency of the first ``k`` classes [1]_ [2]_. A multi-output
    ``DecisionTreeClassifier`` is fitted on the ``n_classes - 1`` indicators
    ``y <= k``, whose Gini impurity is ``2 / (n_classes - 1)`` times the OGini,
    so it chooses the splits of the OGini, up to the choice among exactly tied
    ones. It is then turned into a tree over the classes, with the class
    fractions and the OGini of each node.

    Parameters
    ----------
    criterion : {"ogini", "gini", "entropy", "log_loss"}, default="ogini"
        The function to measure the quality of a split. Supported criteria are
        "ogini" for the ordinal Gini impurity, "gini" for the Gini impurity and
        "log_loss" and "entropy" both for the Shannon information gain.

    splitter : {"best", "random"}, default="best"
        The strategy used to choose the split at each node. Supported
        strategies are "best" to choose the best split and "random" to choose
        the best random split among considered features for this split.

    max_depth : int, default=None
        The maximum depth of the tree. If None, then nodes are expanded until
        all leaves are pure or until all leaves contain less than
        min_samples_split samples.

    min_samples_split : int or float, default=2
        The minimum number of samples required to split an internal node.

        - If int, then consider `min_samples_split` as the minimum number.
        - If float, then `min_samples_split` is a fraction and
          `ceil(min_samples_split * n_samples)` are the minimum
          number of samples for each split.

    min_samples_leaf : int or float, default=1
        The minimum number of samples required to be at a leaf node.
        A split point at any depth will only be considered if it leaves at
        least ``min_samples_leaf`` training samples in each of the left and
        right branches. This may have the effect of smoothing the model,
        especially in regression.

        - If int, then consider `min_samples_leaf` as the minimum number.
        - If float, then `min_samples_leaf` is a fraction and
          `ceil(min_samples_leaf * n_samples)` are the minimum
          number of samples for each node.

    min_weight_fraction_leaf : float, default=0.0
        The minimum weighted fraction of the sum total of weights (of all
        the input samples) required to be at a leaf node. Samples have
        equal weight when sample_weight is not provided.

    max_features : int, float or {"sqrt", "log2"}, default=None
        The number of features to consider when looking for the best split.

        - If int, then consider `max_features` features at each split.
        - If float, then `max_features` is a fraction and
          `max(1, int(max_features * n_features_in_))` features are considered
          at each split.
        - If "sqrt", then `max_features=sqrt(n_features)`.
        - If "log2", then `max_features=log2(n_features)`.
        - If None, then `max_features=n_features`.

        Note, splitting may inspect more than ``max_features`` features if
        needed to find a valid split.

    random_state : int, RandomState instance or None, default=None
        Controls the randomness of the estimator. The features are always
        randomly permuted at each split, even if ``splitter`` is set to
        ``"best"``. When ``max_features < n_features``, the algorithm will
        select ``max_features`` at random at each split before finding the best
        split among them. But the best found split may vary across different
        runs, even if ``max_features=n_features``. That is the case, if the
        improvement of the criterion is identical for several splits and one
        split has to be selected at random. To obtain a deterministic behaviour
        during fitting, ``random_state`` has to be fixed to an integer.
        See :term:`Glossary <random_state>` for details.

    max_leaf_nodes : int, default=None
        Grow a tree with ``max_leaf_nodes`` in best-first fashion.
        Best nodes are defined as relative reduction in impurity.
        If None then unlimited number of leaf nodes.

    min_impurity_decrease : float, default=0.0
        A node will be split if this split induces a decrease of the impurity
        greater than or equal to this value.

        The weighted impurity decrease equation is the following::

            N_t / N * (impurity - N_t_R / N_t * right_impurity
                                - N_t_L / N_t * left_impurity)

        where ``N`` is the total number of samples, ``N_t`` is the number of
        samples at the current node, ``N_t_L`` is the number of samples in the
        left child, and ``N_t_R`` is the number of samples in the right child.

        ``N``, ``N_t``, ``N_t_R`` and ``N_t_L`` all refer to the weighted sum,
        if ``sample_weight`` is passed. With ``criterion="ogini"`` the impurity
        is the OGini.

    class_weight : dict, "balanced" or None, default=None
        Weights associated with classes in the form ``{class_label: weight}``.
        If None, all classes are supposed to have weight one. The "balanced"
        mode uses the values of y to automatically adjust weights inversely
        proportional to class frequencies in the input data as
        ``n_samples / (n_classes * np.bincount(y))``. Note that these weights
        will be multiplied with sample_weight (passed through the fit method)
        if sample_weight is specified. With ``sample_weight``, ``n_samples``
        and ``np.bincount(y)`` sum the sample weights of all samples and of
        each class.

    ccp_alpha : non-negative float, default=0.0
        Complexity parameter used for Minimal Cost-Complexity Pruning. The
        subtree with the largest cost complexity that is smaller than
        ``ccp_alpha`` will be chosen. By default, no pruning is performed. With
        ``criterion="ogini"`` it is in OGini units.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        The classes labels.

    n_classes_ : int
        The number of classes.

    n_features_in_ : int
        Number of features seen during :term:`fit`.

    feature_names_in_ : ndarray of shape (`n_features_in_`,)
        Names of features seen during :term:`fit`. Defined only when `X`
        has feature names that are all strings.

    estimator_ : DecisionTreeClassifier
        The fitted tree as a single-output ``DecisionTreeClassifier`` over the
        classes, which ``sklearn.tree.plot_tree``, ``export_text`` and
        ``export_graphviz`` accept. With ``criterion="ogini"`` it cannot be
        refitted.

    tree_ : Tree instance
        The underlying Tree object. Please refer to
        ``help(sklearn.tree._tree.Tree)`` for attributes of Tree object. It is
        ``estimator_.tree_``.

    feature_importances_ : ndarray of shape (n_features,)
        The impurity-based feature importances.
        The higher, the more important the feature.
        The importance of a feature is computed as the (normalized)
        total reduction of the criterion brought by that feature. It is also
        known as the Gini importance.

        Warning, impurity-based feature importances can be misleading for
        high cardinality features (many unique values). See
        :func:`sklearn.inspection.permutation_importance` as an alternative.

    max_features_ : int
        The inferred value of max_features.

    n_outputs_ : int
        The number of outputs when ``fit`` is performed, always 1.

    See Also
    --------
    sklearn.tree.DecisionTreeClassifier : A decision tree classifier with
        nominal criteria.

    Notes
    -----
    Missing values in ``X`` are handled as in ``DecisionTreeClassifier``.

    As in ``DecisionTreeClassifier``, a node is a leaf when its impurity is at
    most the machine epsilon. With ``criterion="ogini"`` that impurity is the
    OGini times ``2 / (n_classes - 1)``, so the tolerance in OGini units grows
    with the number of classes. Rounding, mostly under fractional sample
    weights, can leave a pure node with an impurity above the tolerance, and
    the node is then split into pure children that predict its class. With
    extreme weight ratios a node with a positive OGini can stay a leaf.

    References
    ----------
    .. [1] R. Piccarreta, "Classification trees for ordinal variables",
       Computational Statistics, vol. 23, no. 3, pp. 407-427, 2008,
       https://doi.org/10.1007/s00180-007-0077-5

    .. [2] R. Ayllón-Gavilán, F. J. Martínez-Estudillo, D. Guijo-Rubio,
       C. Hervás-Martínez and P. A. Gutiérrez, "Splitting criteria for ordinal
       decision trees: An experimental study", Pattern Recognition, vol. 171,
       112273, 2026, https://doi.org/10.1016/j.patcog.2025.112273

    Examples
    --------
    >>> import numpy as np
    >>> from skordinal.tree import OrdinalDecisionTreeClassifier
    >>> rng = np.random.default_rng(0)
    >>> y = np.repeat([1, 2, 3, 4], 20)
    >>> X = y[:, None] + 0.3 * rng.standard_normal((80, 2))
    >>> clf = OrdinalDecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)
    >>> clf.predict(X[::20])
    array([1, 2, 3, 4])
    >>> clf.predict_cumproba(X[:1])
    array([[1., 1., 1.]])
    """

    _parameter_constraints: dict = {
        **{
            name: DecisionTreeClassifier._parameter_constraints[name]
            for name in (
                "splitter",
                "max_depth",
                "min_samples_split",
                "min_samples_leaf",
                "min_weight_fraction_leaf",
                "max_features",
                "random_state",
                "max_leaf_nodes",
                "min_impurity_decrease",
                "ccp_alpha",
            )
        },
        "criterion": [StrOptions({"ogini", "gini", "entropy", "log_loss"})],
        "class_weight": [dict, StrOptions({"balanced"}), None],
    }

    def __init__(
        self,
        *,
        criterion="ogini",
        splitter="best",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        min_weight_fraction_leaf=0.0,
        max_features=None,
        random_state=None,
        max_leaf_nodes=None,
        min_impurity_decrease=0.0,
        class_weight=None,
        ccp_alpha=0.0,
    ):
        self.criterion = criterion
        self.splitter = splitter
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.max_leaf_nodes = max_leaf_nodes
        self.min_impurity_decrease = min_impurity_decrease
        self.class_weight = class_weight
        self.ccp_alpha = ccp_alpha

    @_fit_context(prefer_skip_nested_validation=True)
    def fit(self, X, y, sample_weight=None):
        """Build a decision tree classifier from the training set (X, y).

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, n_features)
            The training input samples. Internally, it will be converted to
            ``dtype=np.float32`` and if a sparse matrix is provided
            to a sparse ``csc_matrix``.

        y : array-like of shape (n_samples,)
            The target values (class labels).

        sample_weight : array-like of shape (n_samples,), default=None
            Sample weights. If None, then samples are equally weighted. Splits
            that would create child nodes with net zero weight are ignored
            while searching for a split in each node. Negative weights, given
            here or by ``class_weight``, raise a ``ValueError``.

        Returns
        -------
        self : object
            Fitted estimator.
        """
        # Validate the data and weight each sample by its class
        X = validate_data(
            self,
            X,
            accept_sparse="csc",
            dtype=np.float32,
            ensure_all_finite=True if issparse(X) else "allow-nan",
        )
        self.classes_, y_enc = check_ordinal_targets(y)
        check_consistent_length(X, y_enc)
        sample_weight = _check_sample_weight(
            sample_weight, X, dtype=np.float64, ensure_non_negative=True
        )
        sample_weight = _weight_by_class(
            self.class_weight, self.classes_, y_enc, sample_weight
        )
        n_samples, n_classes = X.shape[0], len(self.classes_)
        self.n_classes_, self.n_outputs_ = n_classes, 1

        # With OGini, fit on the cumulative indicators, whose Gini is scale times OGini
        ogini = self.criterion == "ogini"
        scale = 2.0 / (n_classes - 1) if ogini else 1.0
        y_inner = y_enc[:, None] <= np.arange(n_classes - 1) if ogini else y_enc
        estimator = DecisionTreeClassifier(
            criterion="gini" if ogini else self.criterion,
            splitter=self.splitter,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            min_weight_fraction_leaf=self.min_weight_fraction_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            max_leaf_nodes=self.max_leaf_nodes,
            min_impurity_decrease=self.min_impurity_decrease * scale,
        ).fit(X, y_inner, sample_weight)

        if ogini:
            # Sum the weights of each class over the training samples of each node
            weights = np.zeros((n_samples, n_classes))
            weights[np.arange(n_samples), y_enc] = sample_weight
            # Without checks decision_path takes sparse X only as CSR
            X = X.tocsr() if issparse(X) else X
            counts = estimator.decision_path(X, check_input=False).T @ weights

            # Rebuild the tree over the classes, with their fractions and the OGini
            tree_class, (n_features, _, _, *rest), state = estimator.tree_.__reduce__()
            nodes = state["nodes"].copy()
            nodes["impurity"] /= scale
            values = counts / counts.sum(axis=1, keepdims=True)
            estimator.n_classes_, estimator.n_outputs_ = n_classes, 1
            estimator.tree_ = tree_class(
                n_features, np.array([n_classes], dtype=np.intp), 1, *rest
            )
            estimator.tree_.__setstate__(
                dict(state, nodes=nodes, values=values[:, None])
            )

        # Label the tree, give it the parameters of the estimator and prune it
        estimator.classes_ = self.classes_
        self.estimator_ = estimator.set_params(**self.get_params())
        self.estimator_._prune_tree()
        return self

    def predict(self, X):
        """Predict class labels for samples in X.

        The predicted class is the mode of the leaf that each sample reaches,
        the most probable class of ``predict_proba``, and the lowest one in
        case of a tie.

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, n_features)
            The input samples. Internally, it will be converted to
            ``dtype=np.float32`` and if a sparse matrix is provided
            to a sparse ``csr_matrix``.

        Returns
        -------
        y : ndarray of shape (n_samples,)
            The predicted classes.
        """
        X = self._validate_X_predict(X)
        return self.estimator_.predict(X, check_input=False)

    def predict_proba(self, X):
        """Predict class probabilities of the input samples X.

        The predicted class probability is the fraction of samples of the same
        class in a leaf.

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, n_features)
            The input samples. Internally, it will be converted to
            ``dtype=np.float32`` and if a sparse matrix is provided
            to a sparse ``csr_matrix``.

        Returns
        -------
        proba : ndarray of shape (n_samples, n_classes)
            The class probabilities of the input samples. The order of the
            classes corresponds to that in the attribute :term:`classes_`.
        """
        X = self._validate_X_predict(X)
        return self.estimator_.predict_proba(X, check_input=False)

    def apply(self, X):
        """Return the index of the leaf that each sample is predicted as.

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, n_features)
            The input samples. Internally, it will be converted to
            ``dtype=np.float32`` and if a sparse matrix is provided
            to a sparse ``csr_matrix``.

        Returns
        -------
        X_leaves : ndarray of shape (n_samples,)
            For each datapoint x in X, return the index of the leaf x
            ends up in. Leaves are numbered within
            ``[0, self.tree_.node_count)``, possibly with gaps in the
            numbering.
        """
        X = self._validate_X_predict(X)
        return self.estimator_.apply(X, check_input=False)

    def decision_path(self, X):
        """Return the decision path in the tree.

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, n_features)
            The input samples. Internally, it will be converted to
            ``dtype=np.float32`` and if a sparse matrix is provided
            to a sparse ``csr_matrix``.

        Returns
        -------
        indicator : sparse matrix of shape (n_samples, n_nodes)
            Return a node indicator CSR matrix where non zero elements
            indicates that the samples goes through the nodes.
        """
        X = self._validate_X_predict(X)
        return self.estimator_.decision_path(X, check_input=False)

    def get_depth(self):
        """Return the depth of the decision tree.

        The depth of a tree is the maximum distance between the root
        and any leaf.

        Returns
        -------
        self.tree_.max_depth : int
            The maximum depth of the tree.
        """
        check_is_fitted(self)
        return self.estimator_.get_depth()

    def get_n_leaves(self):
        """Return the number of leaves of the decision tree.

        Returns
        -------
        self.tree_.n_leaves : int
            Number of leaves.
        """
        check_is_fitted(self)
        return self.estimator_.get_n_leaves()

    def cost_complexity_pruning_path(self, X, y, sample_weight=None):
        """Compute the pruning path during Minimal Cost-Complexity Pruning.

        With ``criterion="ogini"`` the path is in OGini units.

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, n_features)
            The training input samples. Internally, it will be converted to
            ``dtype=np.float32`` and if a sparse matrix is provided
            to a sparse ``csc_matrix``.

        y : array-like of shape (n_samples,)
            The target values (class labels).

        sample_weight : array-like of shape (n_samples,), default=None
            Sample weights. If None, then samples are equally weighted. Splits
            that would create child nodes with net zero weight are ignored
            while searching for a split in each node. Negative weights, given
            here or by ``class_weight``, raise a ``ValueError``.

        Returns
        -------
        ccp_path : :class:`~sklearn.utils.Bunch`
            Dictionary-like object, with the following attributes.

            ccp_alphas : ndarray
                Effective alphas of subtree during pruning.

            impurities : ndarray
                Sum of the impurities of the subtree leaves for the
                corresponding alpha value in ``ccp_alphas``.
        """
        est = clone(self).set_params(ccp_alpha=0.0)
        est.fit(X, y, sample_weight=sample_weight)
        return Bunch(**ccp_pruning_path(est.tree_))

    @property
    def tree_(self):
        """The underlying Tree object of ``estimator_``."""
        check_is_fitted(self)
        return self.estimator_.tree_

    @property
    def feature_importances_(self):
        """The impurity-based feature importances of ``estimator_``."""
        check_is_fitted(self)
        return self.estimator_.feature_importances_

    @property
    def max_features_(self):
        """The inferred value of max_features."""
        check_is_fitted(self)
        return self.estimator_.max_features_

    def __sklearn_tags__(self):
        """Allow NaN and sparse X, as DecisionTreeClassifier does."""
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        tags.input_tags.sparse = True
        return tags

    def _validate_X_predict(self, X):
        """Check that the tree is fitted and validate X as in DecisionTreeClassifier."""
        check_is_fitted(self)
        X = validate_data(
            self,
            X,
            reset=False,
            accept_sparse="csr",
            dtype=np.float32,
            ensure_all_finite=True if issparse(X) else "allow-nan",
        )
        if issparse(X) and (X.indices.dtype != np.intc or X.indptr.dtype != np.intc):
            raise ValueError("No support for np.int64 index based sparse matrices")
        return X
