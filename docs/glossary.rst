.. _glossary:

Glossary
========

This glossary defines the concepts of ordinal classification and the conventions of
skordinal that the documentation uses. For the terms shared with scikit-learn, such as
:term:`sklearn:n_jobs` and :term:`sklearn:random_state`, see `scikit-learn's glossary
<https://scikit-learn.org/stable/glossary.html>`_.

.. glossary::
   :sorted:

   all-threshold loss
      A loss of a :term:`threshold model` that adds, for every threshold, a penalty
      that grows as the :term:`projection` of a sample moves to the wrong side of that
      threshold. :class:`~skordinal.linear_model.LogisticAT` uses the logistic loss as
      this penalty.

   class position
      The index of a class in :term:`sklearn:classes_`, from 0 for the lowest class to
      ``n_classes - 1`` for the highest. The ``score`` of
      :class:`~skordinal.base.OrdinalClassifierMixin` measures the errors between
      class positions, not between label values.

   coding matrix
      The matrix of shape ``(n_classes, n_classes - 1)`` that defines an
      :term:`ordinal decomposition`, with one row for each class and one column for
      each binary subproblem. An entry is 1 when the subproblem puts the class in its
      upper group, -1 when it puts it in its lower group and 0 when it leaves the class
      out. :class:`~skordinal.reduction.OrdinalDecompositionClassifier` stores it in
      ``coding_matrix_``.

   cost matrix
      The matrix of shape ``(n_classes, n_classes)`` whose entry ``C[y, k]`` is the
      cost of predicting the class at :term:`class position` ``k`` for a sample of the
      class at position ``y``.

   cumulative link model
      A :term:`threshold model` whose :term:`cumulative probabilities` are
      ``P(Y <= k) = F(thresholds_[k] - f(x))``, where ``f(x)`` is the
      :term:`projection` and ``F`` is the inverse of the :term:`link function`. With
      the logit link and :term:`parallel effects` it is the proportional odds model,
      which :class:`~skordinal.linear_model.POM` fits by default.

   cumulative probabilities
      The probabilities ``P(Y <= k)`` that a sample belongs to the class at
      :term:`class position` ``k`` or to a lower class, for ``k`` from 0 to
      ``n_classes - 2``. ``predict_cumproba`` returns them in an array of shape
      ``(n_samples, n_classes - 1)``.

   imbalance ratio
      A measure of how unequal the sizes of the classes of a dataset are. See
      :func:`~skordinal.datasets.average_imbalance_ratio` and
      :func:`~skordinal.datasets.maximum_imbalance_ratio`.

   immediate-threshold loss
      A loss of a :term:`threshold model` that adds the penalty of the
      :term:`all-threshold loss` only for the one or two thresholds that bound the
      class of a sample. :class:`~skordinal.linear_model.LogisticIT` uses the logistic
      loss as this penalty.

   latent variable
      An unobserved continuous variable whose value gives the class of a sample by the
      interval, among those that the :term:`thresholds` delimit, in which it falls. A
      :term:`cumulative link model` takes it as the :term:`projection` plus a noise
      whose cumulative distribution function is ``F``.

   link function
      The function that maps a cumulative probability to the scale of the
      :term:`projection` and the :term:`thresholds`. The ``link`` parameter of
      :class:`~skordinal.linear_model.POM` selects the logit, probit, cloglog, loglog
      or cauchit link.

   nominal classifier
      A classifier that treats the classes as unordered categories, so that every
      misclassification costs the same. Examples include
      :class:`~sklearn.linear_model.LogisticRegression`.

   ordinal classification
      A classification problem whose classes have a natural order but no known
      distance between them, such as a rating from ``poor`` to ``excellent``. Also
      known as ordinal regression.

   ordinal decomposition
      The reduction of an :term:`ordinal classification` problem to ``n_classes - 1``
      binary subproblems, each of which separates some classes above a point of the
      :term:`ordinal order` from some classes below it. A :term:`coding matrix` defines
      them, and :class:`~skordinal.reduction.OrdinalDecompositionClassifier` fits one
      binary classifier for each.

   ordinal order
      The order of the classes of the target, from the lowest to the highest.
      Estimators sort the labels and store them in this order in
      :term:`sklearn:classes_`, see :func:`~skordinal.utils.check_ordinal_targets`.
      Metrics take the sort order of the labels, or the order of their ``labels``
      argument when it is given.

   parallel effects
      Feature coefficients shared by all the :term:`thresholds`, so that a single
      :term:`projection` of a sample is compared with every threshold.

   projection
      The real value that a :term:`threshold model` computes for a sample and compares
      with the :term:`thresholds`. ``predict_projection`` returns it in an array of
      shape ``(n_samples,)``.

   rank consistency
      The property that the :term:`cumulative probabilities` of every sample do not
      decrease with ``k``, as the probabilities of the nested events ``Y <= k`` must.
      :func:`~skordinal.utils.repair_cumproba` restores it with an isotonic regression
      of each row of an array of cumulative probabilities.

   recipe
      A Python file whose ``RECIPE`` dictionary holds the arguments of a
      :class:`~skordinal.experiments.Benchmark`. See
      :meth:`~skordinal.experiments.Benchmark.from_recipe`.

   resample
      One of the splits of a dataset into a train and a test set, identified by an
      integer, on which a :class:`~skordinal.experiments.Benchmark` evaluates every
      model.

   soft labels
      Targets that move part of the probability of the true class to the classes near
      it, where one-hot targets give all of it to the true class.

   threshold model
      An ordinal classifier that compares a :term:`projection` of each sample with
      ``n_classes - 1`` :term:`thresholds` and predicts the class at the
      :term:`class position` given by the number of thresholds that the projection
      exceeds. Some, such as :class:`~skordinal.linear_model.POM`, predict the most
      probable class instead.

   thresholds
      The ``n_classes - 1`` ordered values that a :term:`threshold model` compares with
      its :term:`projection`, which split the real line into ``n_classes`` intervals,
      one for each class. A fitted threshold model stores them in ``thresholds_``.
