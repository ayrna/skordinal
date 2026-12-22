Preprocessing
=============

The preprocessing module provides ordinal-specific coding utilities, such as
building the coding matrix used by ordinal decomposition methods, and the soft
labels that spread the probability of each class over its neighbors. Each soft
label function takes the number of classes and returns a matrix whose row
``j`` is the target distribution of class ``j``, the soft counterpart of the
one-hot rows of :func:`~sklearn.preprocessing.label_binarize`. They follow the
distributions of dlordinal.

.. currentmodule:: skordinal.preprocessing

.. autosummary::
   :toctree: generated/

   build_coding_matrix
   get_triangular_soft_labels
   get_beta_soft_labels
   get_binomial_soft_labels
   get_poisson_soft_labels
   get_exponential_soft_labels
   get_geometric_soft_labels
   get_general_triangular_soft_labels
   get_sord_soft_labels
