Base classes
============

The mixin of the ordinal classifiers. It inherits from scikit-learn's
``ClassifierMixin``, so ``is_classifier`` and the classifier tags keep working,
and it makes ``score`` return the negative mean absolute error and
``predict_cumproba`` follow from ``predict_proba``. Third-party ordinal
classifiers can derive from it.

.. currentmodule:: skordinal.base

.. autosummary::
   :toctree: generated/

   OrdinalClassifierMixin
