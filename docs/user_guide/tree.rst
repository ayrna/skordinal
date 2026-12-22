.. _tree:

Decision trees
==============

.. currentmodule:: skordinal.tree

This page describes the decision tree of ``skordinal.tree`` and its ordinal impurity.

The classes and functions of the module are listed in :doc:`/api/tree`.

.. figure:: ../auto_examples/tree/images/sphx_glr_plot_ogini_tree_001.png
   :target: ../auto_examples/tree/plot_ogini_tree.html
   :align: center
   :scale: 50%

A decision tree splits the feature space with a sequence of tests on one feature
and gives every leaf the class fractions of the training samples that reach it.
:class:`OrdinalDecisionTreeClassifier` is scikit-learn's
:class:`~sklearn.tree.DecisionTreeClassifier` with an extra splitting criterion,
the ordinal Gini impurity (OGini), which measures how mixed the classes of a
node are taking their order into account.

The estimator follows the ordinal classification API of the
library. ``classes_`` holds the labels in increasing order, ``predict_proba`` the
class fractions of the leaf, ``predict_cumproba`` their cumulative sums and
``score`` the negative mean absolute error.

OrdinalDecisionTreeClassifier
-----------------------------

The estimator is used as any scikit-learn classifier. The LEV dataset has five
ordered classes and four features, and a tree does not need scaled features.

>>> import numpy as np
>>> from sklearn.model_selection import train_test_split
>>> from skordinal.datasets import load_lev
>>> from skordinal.tree import OrdinalDecisionTreeClassifier
>>> X, y = load_lev(return_X_y=True)
>>> X_train, X_test, y_train, y_test = train_test_split(
...     X, y, test_size=0.3, random_state=0, stratify=y
... )
>>> clf = OrdinalDecisionTreeClassifier(max_depth=3, random_state=0)
>>> clf = clf.fit(X_train, y_train)
>>> clf.classes_.tolist()
[0, 1, 2, 3, 4]
>>> clf.predict(X_test[:5]).tolist()
[1, 1, 2, 1, 3]

The probabilities are the fractions of each class among the training samples of
the leaf, and the cumulative probabilities are their running sums, without the
last one, which is always 1.

>>> print(np.round(clf.predict_proba(X_test[:2]), 3))
[[0.103 0.569 0.31  0.017 0.   ]
 [0.382 0.482 0.109 0.009 0.018]]
>>> print(np.round(clf.predict_cumproba(X_test[:2]), 3))
[[0.103 0.672 0.983 1.   ]
 [0.382 0.864 0.973 0.982]]
>>> print(clf.get_depth(), clf.get_n_leaves())
3 8

``predict`` returns the most probable class of the leaf, and the lowest one in
case of a tie.

The fitted tree is the single-output
:class:`~sklearn.tree.DecisionTreeClassifier` ``estimator_``, over the classes.
Every tool of scikit-learn for trees accepts it, such as
:func:`~sklearn.tree.plot_tree`, :func:`~sklearn.tree.export_text` and
:func:`~sklearn.tree.export_graphviz`. The attributes ``tree_``,
``feature_importances_`` and ``max_features_`` are those of ``estimator_``, and
the methods ``apply``, ``decision_path``, ``get_depth`` and ``get_n_leaves``
are those of :class:`~sklearn.tree.DecisionTreeClassifier`.

>>> from sklearn.tree import export_text
>>> print(export_text(clf.estimator_, max_depth=1))
|--- feature_1 <= 2.50
|   |--- feature_1 <= 1.50
|   |   |--- truncated branch of depth 2
|   |--- feature_1 >  1.50
|   |   |--- truncated branch of depth 2
|--- feature_1 >  2.50
|   |--- feature_0 <= 2.50
|   |   |--- truncated branch of depth 2
|   |--- feature_0 >  2.50
|   |   |--- truncated branch of depth 2
<BLANKLINE>

Missing values in ``X`` are handled as in
:class:`~sklearn.tree.DecisionTreeClassifier`, and sparse matrices are accepted.

>>> X_nan = X_train.astype(float)
>>> X_nan[::7, 0] = np.nan
>>> nan_clf = OrdinalDecisionTreeClassifier(max_depth=3, random_state=0)
>>> nan_clf.fit(X_nan, y_train).predict(X_nan[:3]).tolist()
[1, 3, 3]

The ordinal Gini impurity
-------------------------

A tree grows by choosing, at each node, the test that most reduces an impurity
measure, which is 0 for a node with a single class. The Gini impurity of
scikit-learn, ``criterion="gini"``, depends on the class fractions only, so a
node that mixes the first and the last class is as impure as one that mixes two
neighboring classes. The OGini of Piccarreta [1]_ replaces the class fractions by
the cumulative ones, which makes use of the order. With ``Q`` classes and
``C_k`` the fraction of the node's samples in the first ``k`` classes, the
impurity of a node is

.. math::

    \mathrm{OG} = \sum_{k=1}^{Q-1} C_k (1 - C_k)

and a split of a node with ``N_t`` samples into a left child with ``N_L`` and a
right child with ``N_R`` is chosen to maximize the decrease

.. math::

    \mathrm{OG}_t - \frac{N_L}{N_t} \mathrm{OG}_L - \frac{N_R}{N_t} \mathrm{OG}_R

as the splitting criterion that [2]_ calls OGini. This is the default,
``criterion="ogini"``. Two nodes with the same class fractions have the same Gini
impurity whatever the order of the classes, but not the same OGini.

>>> for p in (np.array([0.5, 0.0, 0.5]), np.array([0.5, 0.5, 0.0])):
...     c = np.cumsum(p)[:-1]
...     print(round(1 - np.sum(p**2), 3), round(np.sum(c * (1 - c)), 3))
0.5 0.5
0.5 0.25

The first node mixes the lowest and the highest class and has twice the OGini
of the second, which mixes neighbors. The tree stores the impurity of every
node in ``tree_.impurity``, and for ``"ogini"`` it is the OGini. The root of the
tree fitted above has the OGini of the training labels.

>>> cumulative = np.cumsum(np.bincount(y_train))[:-1] / len(y_train)
>>> print(round(float(np.sum(cumulative * (1 - cumulative))), 3))
0.518
>>> print(round(float(clf.tree_.impurity[0]), 3))
0.518

The estimator reaches the OGini without a new tree builder. It fits a
multi-output :class:`~sklearn.tree.DecisionTreeClassifier` on the ``Q - 1``
indicators ``y <= k``. The Gini impurity of the multi-output node is the mean over
the indicators of ``2 C_k (1 - C_k)``, which is ``2 / (Q - 1)`` times the OGini, so
the best splits of both criteria are the same up to the choice among splits that
tie exactly. The estimator then rebuilds the tree over the classes, with the
class fractions and the OGini of each node. Two consequences follow.

* ``estimator_`` of an ``"ogini"`` tree cannot be refitted. Fit the
  :class:`OrdinalDecisionTreeClassifier` again.
* The parameters expressed in impurity units, ``min_impurity_decrease`` and
  ``ccp_alpha``, are in OGini units.

The criteria ``"gini"``, ``"entropy"`` and ``"log_loss"`` are those of
scikit-learn, and ``"entropy"`` and ``"log_loss"`` are the same criterion. They
ignore the order of the classes, so they are the nominal baselines of the
ordinal one.

>>> for criterion in ("ogini", "gini", "entropy"):
...     tree = OrdinalDecisionTreeClassifier(
...         criterion=criterion, max_depth=4, random_state=0
...     ).fit(X_train, y_train)
...     print(criterion, round(-tree.score(X_test, y_test), 3))
ogini 0.383
gini 0.413
entropy 0.45

The figure at the top of the page draws the OGini tree and the Gini tree of the
same depth on this dataset.

.. rubric:: Which criterion to use

Ayllón-Gavilán and coauthors [2]_ compared OGini with Gini, entropy and two other
ordinal criteria on 45 ordinal datasets, growing trees whose depth was chosen by
cross validation. OGini had the best mean value of the mean absolute error, the
quadratic weighted kappa and the ranked probability score. On the datasets with
six classes or more its mean absolute error was significantly lower than that of
Gini and of entropy, and on the datasets with fewer classes the differences with
them were not significant. The advantage grows with the number of classes, so
OGini is a good default for a tree on an ordinal target, and the nominal
criteria remain available to compare against.

Growing, limiting and pruning
-----------------------------

The parameters that limit the tree are those of
:class:`~sklearn.tree.DecisionTreeClassifier`, with the same defaults and
meaning. The deepest tree, ``max_depth=None``, splits until its leaves are pure
or cannot be split, and overfits noisy data. The tree is controlled by

* ``max_depth``, ``max_leaf_nodes``, ``min_samples_split``,
  ``min_samples_leaf`` and ``min_weight_fraction_leaf``, which stop the growth
  early,
* ``min_impurity_decrease``, which stops splitting a node when the weighted
  decrease of the impurity is below the value, in OGini units with
  ``criterion="ogini"``,
* ``max_features`` and ``splitter``, which restrict the features or the cut
  points that a split considers, and ``random_state``, which fixes the choice
  among features and among exactly tied splits (see :term:`sklearn:random_state`),
* ``class_weight`` and the ``sample_weight`` of ``fit``, which weight the
  samples in the impurity and in the leaf fractions.

>>> for value in (0.0, 0.01):
...     tree = OrdinalDecisionTreeClassifier(
...         min_impurity_decrease=value, random_state=0
...     ).fit(X_train, y_train)
...     print(value, tree.get_n_leaves())
0.0 91
0.01 6

The weights are applied before the tree is grown, so the ``tree_.value`` of a
node holds the weighted class fractions. Imbalanced data with rare extreme
classes may need ``class_weight="balanced"``, which weights each class inversely
to its frequency. It makes the tree predict the rare classes more often. In the run
below it raises the mean absolute error and lowers its average over the classes.

>>> from skordinal.metrics import (
...     average_mean_absolute_error,
...     mean_absolute_error,
... )
>>> for class_weight in (None, "balanced"):
...     tree = OrdinalDecisionTreeClassifier(
...         max_depth=4, class_weight=class_weight, random_state=0
...     ).fit(X_train, y_train)
...     y_pred = tree.predict(X_test)
...     print(
...         class_weight,
...         round(mean_absolute_error(y_test, y_pred), 3),
...         round(average_mean_absolute_error(y_test, y_pred), 3),
...     )
None 0.383 0.599
balanced 0.523 0.571

Minimal cost-complexity pruning removes, after the growth, the subtrees whose
impurity reduction per leaf is below ``ccp_alpha``, as in scikit-learn. The
larger the value, the smaller the tree. With ``criterion="ogini"`` the cost is
measured in OGini units.
:meth:`~OrdinalDecisionTreeClassifier.cost_complexity_pruning_path` returns the
effective values of ``ccp_alpha`` at which the subtrees of the fully grown tree
are pruned, from which a value can be chosen by cross validation with a search
such as :class:`~sklearn.model_selection.GridSearchCV`.

>>> path = OrdinalDecisionTreeClassifier(random_state=0)
>>> path = path.cost_complexity_pruning_path(X_train, y_train)
>>> print(len(path.ccp_alphas), round(float(path.ccp_alphas[-1]), 3))
82 0.083
>>> for alpha in (0.0, 0.001, 0.005):
...     tree = OrdinalDecisionTreeClassifier(ccp_alpha=alpha, random_state=0)
...     tree = tree.fit(X_train, y_train)
...     print(alpha, tree.get_n_leaves(), round(-tree.score(X_test, y_test), 3))
0.0 91 0.407
0.001 36 0.397
0.005 10 0.443

.. rubric:: Tips on practical use

* A single tree has a high variance. Boosting small ones, as in
  :class:`~skordinal.ensemble.ORBoost`, gives better and smoother predictions.
* Choose ``max_depth`` or ``ccp_alpha`` by cross validation with an ordinal
  metric, for instance with the scorer that
  :func:`~skordinal.metrics.get_ordinal_scorer` gives for
  ``"neg_mean_absolute_error"``, not with accuracy.
* Impurity-based ``feature_importances_`` are biased towards features with many
  distinct values. :func:`~sklearn.inspection.permutation_importance` is an
  alternative on held-out data.
* ``predict_proba`` of a deep tree is made of the fractions of small leaves.
  Limit the size of the leaves with ``min_samples_leaf`` if the probabilities
  are used.
* Trees are not sensitive to the scale of the features, so no scaling is needed.

.. rubric:: Examples

* :ref:`sphx_glr_auto_examples_tree_plot_ogini_tree.py`

.. rubric:: References

.. [1] R. Piccarreta, "Classification trees for ordinal variables",
   Computational Statistics, vol. 23, no. 3, pp. 407-427, 2008,
   https://doi.org/10.1007/s00180-007-0077-5

.. [2] R. Ayllón-Gavilán, F. J. Martínez-Estudillo, D. Guijo-Rubio,
   C. Hervás-Martínez and P. A. Gutiérrez, "Splitting criteria for ordinal
   decision trees: An experimental study", Pattern Recognition, vol. 171,
   112273, 2026, https://doi.org/10.1016/j.patcog.2025.112273
