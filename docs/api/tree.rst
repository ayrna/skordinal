Decision trees
==============

Read more in the :ref:`user guide <tree>`.

Decision trees for ordinal targets. OrdinalDecisionTreeClassifier grows a
tree on the ordinal Gini impurity (OGini), which accounts for the distance
between classes. The nominal criteria of scikit-learn's
``DecisionTreeClassifier`` are also available to compare against.

.. currentmodule:: skordinal.tree

.. autosummary::
   :toctree: generated/

   OrdinalDecisionTreeClassifier
