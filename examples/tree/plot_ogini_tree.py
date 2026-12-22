"""
The ordinal Gini criterion of a decision tree
=============================================

A decision tree chooses each split by a criterion that measures how mixed the
classes of a node are. ``OrdinalDecisionTreeClassifier`` has the usual
nominal criteria and the ordinal Gini impurity (OGini), which uses the order
of the classes. This example grows trees with both criteria on the LEV
dataset, draws them and compares their errors across depths.
"""

# %%
# The data
# --------
# LEV has five ordered classes and four features. The tree does not need
# scaled features, so the split is the only preparation.

from sklearn.model_selection import train_test_split

from skordinal.datasets import load_lev

X, y = load_lev(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0, stratify=y
)

print(f"Train: {X_train.shape},  Test: {X_test.shape}")

# %%
# The ordinal Gini impurity
# -------------------------
# With ``criterion="ogini"``, the default, the impurity of a node is
# ``sum_k C_k * (1 - C_k)``, where ``C_k`` is the cumulative fraction of the
# node's samples in the first ``k`` classes and the sum runs over the cut
# points between classes. The Gini impurity of scikit-learn is
# ``sum_k p_k * (1 - p_k)`` over the class fractions ``p_k`` and ignores
# their order. The fitted tree keeps the impurity of each node in
# ``tree_.impurity``, which for ``"ogini"`` is the OGini. The root below
# checks it against the formula.

import numpy as np

from skordinal.tree import OrdinalDecisionTreeClassifier

ogini_tree = OrdinalDecisionTreeClassifier(max_depth=4, random_state=0)
ogini_tree.fit(X_train, y_train)

cumulative = np.cumsum(np.bincount(y_train))[:-1] / len(y_train)
print(f"OGini of the root by the formula:  {np.sum(cumulative * (1 - cumulative)):.4f}")
print(f"Impurity of the root in the tree:  {ogini_tree.tree_.impurity[0]:.4f}")

# %%
# Two trees side by side
# ----------------------
# ``estimator_`` is a ``DecisionTreeClassifier`` over the classes, which
# ``plot_tree`` draws. The ``ogini`` line of each node of the left tree is
# its OGini, the impurity that the tree stores. The right tree is grown on
# the Gini impurity and shows it in its ``gini`` line.

import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

gini_tree = OrdinalDecisionTreeClassifier(
    criterion="gini", max_depth=4, random_state=0
).fit(X_train, y_train)

fig, axes = plt.subplots(1, 2, figsize=(20, 8))
for ax, tree, title in zip(
    axes, [ogini_tree, gini_tree], ["criterion='ogini'", "criterion='gini'"]
):
    plot_tree(tree.estimator_, filled=True, impurity=True, fontsize=5, ax=ax)
    ax.set_title(title)
fig.tight_layout()
plt.show()

for name, tree in [("ogini", ogini_tree), ("gini", gini_tree)]:
    print(
        f"{name}: {tree.tree_.node_count} nodes, root splits feature "
        f"{tree.tree_.feature[0]}"
    )

# %%
# Errors across depths
# --------------------
# MAE is the mean distance between the predicted and the true class, and AMAE
# is the mean of that distance over the classes, so that the rare classes
# weigh as much as the common ones. Both are lower for a better tree. The
# curves are the test errors of the two criteria for each maximum depth.

from skordinal.metrics import average_mean_absolute_error, mean_absolute_error

depths = range(1, 9)
errors = {}
for criterion in ["ogini", "gini"]:
    errors[criterion] = {"MAE": [], "AMAE": []}
    for depth in depths:
        tree = OrdinalDecisionTreeClassifier(
            criterion=criterion, max_depth=depth, random_state=0
        ).fit(X_train, y_train)
        y_pred = tree.predict(X_test)
        errors[criterion]["MAE"].append(mean_absolute_error(y_test, y_pred))
        errors[criterion]["AMAE"].append(average_mean_absolute_error(y_test, y_pred))

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
for ax, metric in zip(axes, ["MAE", "AMAE"]):
    for criterion in errors:
        ax.plot(depths, errors[criterion][metric], marker="o", label=criterion)
    ax.set_xlabel("max_depth")
    ax.set_ylabel(metric)
    ax.set_title(f"Test {metric} across depths")
    ax.legend()
fig.tight_layout()
plt.show()

for depth, mae_o, mae_g in zip(depths, errors["ogini"]["MAE"], errors["gini"]["MAE"]):
    print(f"depth {depth}:  MAE ogini {mae_o:.3f},  MAE gini {mae_g:.3f}")
