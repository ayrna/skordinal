"""Loaders for bundled ordinal classification datasets."""

from sklearn.utils._param_validation import validate_params

from ._base import _load_bundled


@validate_params(
    {"return_X_y": ["boolean"], "as_frame": ["boolean"]},
    prefer_skip_nested_validation=True,
)
def load_era(*, return_X_y=False, as_frame=False):
    """Load and return the bundled ERA dataset (ordinal classification).

    Four ordinal input attributes describe job candidates, and the target is
    an overall acceptance level on a 1-9 scale (9 ordered classes) [1]_.

    =================   =========================================
    Classes                                                     9
    Samples per class   [92, 142, 181, 172, 158, 118, 88, 31, 18]
    Samples total                                            1000
    Dimensionality                                              4
    Features                                              ordinal
    =================   =========================================

    Parameters
    ----------
    return_X_y : bool, default=False
        If True, returns ``(data, target)`` instead of a Bunch object. See
        below for more information about the ``data`` and ``target`` objects.

    as_frame : bool, default=False
        If True, the data is a pandas DataFrame including columns with
        appropriate dtypes (numeric). The target is a pandas DataFrame or
        Series depending on the number of target columns. If ``return_X_y`` is
        True, then (``data``, ``target``) will be pandas DataFrames or Series
        as described below.

    Returns
    -------
    data : :class:`~sklearn.utils.Bunch`
        Dictionary-like object, with the following attributes.

        data : {ndarray, dataframe} of shape (1000, 4)
            The data matrix. If ``as_frame=True``, ``data`` will be a pandas
            DataFrame.
        target : {ndarray, Series} of shape (1000,)
            The classification target. If ``as_frame=True``, ``target`` will
            be a pandas Series. Its labels are 0 to 8.
        feature_names : list of str
            The names of the dataset columns, ``in1`` to ``in4``.
        target_names : ndarray of shape (9,)
            The names of target classes, ``"1"`` to ``"9"``.
        n_classes : int
            The number of classes, that of ``target_names``.
        frame : DataFrame of shape (1000, 5) or None
            DataFrame with ``data`` and ``target`` if ``as_frame=True``, else
            ``None``.
        DESCR : str
            The full description of the dataset.
        filename : str
            The name of the CSV file.
        data_module : str
            The module of the dataset, from which ``importlib.resources``
            reads it.

    (data, target) : tuple if ``return_X_y`` is True
        A tuple of two ndarrays. The first contains a 2D array of shape
        (1000, 4) with each row representing one sample and the columns
        representing the features. The second array of shape (1000,) contains
        the target samples. If ``as_frame=True``, both arrays are pandas
        objects, i.e. ``X`` a dataframe and ``y`` a series.

    References
    ----------
    .. [1] A. Ben-David, "Automatic generation of symbolic multiattribute
           ordinal knowledge-based DSSs: methodology and applications",
           Decision Sciences, vol. 23, no. 6, pp. 1357-1372, 1992.

    Examples
    --------
    >>> from skordinal.datasets import load_era
    >>> bunch = load_era()
    >>> bunch.data.shape
    (1000, 4)
    >>> int(bunch.target.min()), int(bunch.target.max())
    (0, 8)
    >>> bunch.target_names.tolist()
    ['1', '2', '3', '4', '5', '6', '7', '8', '9']
    """
    return _load_bundled(
        "era",
        [f"in{i + 1}" for i in range(4)],
        return_X_y=return_X_y,
        as_frame=as_frame,
    )


@validate_params(
    {"return_X_y": ["boolean"], "as_frame": ["boolean"]},
    prefer_skip_nested_validation=True,
)
def load_esl(*, return_X_y=False, as_frame=False):
    """Load and return the bundled ESL dataset (ordinal classification).

    Expert psychologists assign four ordinal psychometric scores to candidates
    for industrial jobs, and the target is an overall fitness rating on a 1-9
    scale (9 ordered classes) [1]_.

    =================   =====================================
    Classes                                                 9
    Samples per class   [2, 12, 38, 100, 116, 135, 62, 19, 4]
    Samples total                                         488
    Dimensionality                                          4
    Features                                          ordinal
    =================   =====================================

    Parameters
    ----------
    return_X_y : bool, default=False
        If True, returns ``(data, target)`` instead of a Bunch object. See
        below for more information about the ``data`` and ``target`` objects.

    as_frame : bool, default=False
        If True, the data is a pandas DataFrame including columns with
        appropriate dtypes (numeric). The target is a pandas DataFrame or
        Series depending on the number of target columns. If ``return_X_y`` is
        True, then (``data``, ``target``) will be pandas DataFrames or Series
        as described below.

    Returns
    -------
    data : :class:`~sklearn.utils.Bunch`
        Dictionary-like object, with the following attributes.

        data : {ndarray, dataframe} of shape (488, 4)
            The data matrix. If ``as_frame=True``, ``data`` will be a pandas
            DataFrame.
        target : {ndarray, Series} of shape (488,)
            The classification target. If ``as_frame=True``, ``target`` will
            be a pandas Series. Its labels are 0 to 8.
        feature_names : list of str
            The names of the dataset columns, ``in1`` to ``in4``.
        target_names : ndarray of shape (9,)
            The names of target classes, ``"1"`` to ``"9"``.
        n_classes : int
            The number of classes, that of ``target_names``.
        frame : DataFrame of shape (488, 5) or None
            DataFrame with ``data`` and ``target`` if ``as_frame=True``, else
            ``None``.
        DESCR : str
            The full description of the dataset.
        filename : str
            The name of the CSV file.
        data_module : str
            The module of the dataset, from which ``importlib.resources``
            reads it.

    (data, target) : tuple if ``return_X_y`` is True
        A tuple of two ndarrays. The first contains a 2D array of shape
        (488, 4) with each row representing one sample and the columns
        representing the features. The second array of shape (488,) contains
        the target samples. If ``as_frame=True``, both arrays are pandas
        objects, i.e. ``X`` a dataframe and ``y`` a series.

    References
    ----------
    .. [1] A. Ben-David, "Automatic generation of symbolic multiattribute
           ordinal knowledge-based DSSs: methodology and applications",
           Decision Sciences, vol. 23, no. 6, pp. 1357-1372, 1992.

    Examples
    --------
    >>> from skordinal.datasets import load_esl
    >>> bunch = load_esl()
    >>> bunch.data.shape
    (488, 4)
    >>> bunch.target_names.tolist()
    ['1', '2', '3', '4', '5', '6', '7', '8', '9']
    """
    return _load_bundled(
        "esl",
        [f"in{i + 1}" for i in range(4)],
        return_X_y=return_X_y,
        as_frame=as_frame,
    )


@validate_params(
    {"return_X_y": ["boolean"], "as_frame": ["boolean"]},
    prefer_skip_nested_validation=True,
)
def load_lev(*, return_X_y=False, as_frame=False):
    """Load and return the bundled LEV dataset (ordinal classification).

    Four ordinal student-rating attributes come from anonymous university
    course evaluations, and the target is an overall lecturer rating on a
    1-5 scale (5 ordered classes) [1]_.

    =================   =======================
    Classes                                   5
    Samples per class   [93, 280, 403, 197, 27]
    Samples total                          1000
    Dimensionality                            4
    Features                            ordinal
    =================   =======================

    Parameters
    ----------
    return_X_y : bool, default=False
        If True, returns ``(data, target)`` instead of a Bunch object. See
        below for more information about the ``data`` and ``target`` objects.

    as_frame : bool, default=False
        If True, the data is a pandas DataFrame including columns with
        appropriate dtypes (numeric). The target is a pandas DataFrame or
        Series depending on the number of target columns. If ``return_X_y`` is
        True, then (``data``, ``target``) will be pandas DataFrames or Series
        as described below.

    Returns
    -------
    data : :class:`~sklearn.utils.Bunch`
        Dictionary-like object, with the following attributes.

        data : {ndarray, dataframe} of shape (1000, 4)
            The data matrix. If ``as_frame=True``, ``data`` will be a pandas
            DataFrame.
        target : {ndarray, Series} of shape (1000,)
            The classification target. If ``as_frame=True``, ``target`` will
            be a pandas Series. Its labels are 0 to 4.
        feature_names : list of str
            The names of the dataset columns, ``in1`` to ``in4``.
        target_names : ndarray of shape (5,)
            The names of target classes, ``"1"`` to ``"5"``.
        n_classes : int
            The number of classes, that of ``target_names``.
        frame : DataFrame of shape (1000, 5) or None
            DataFrame with ``data`` and ``target`` if ``as_frame=True``, else
            ``None``.
        DESCR : str
            The full description of the dataset.
        filename : str
            The name of the CSV file.
        data_module : str
            The module of the dataset, from which ``importlib.resources``
            reads it.

    (data, target) : tuple if ``return_X_y`` is True
        A tuple of two ndarrays. The first contains a 2D array of shape
        (1000, 4) with each row representing one sample and the columns
        representing the features. The second array of shape (1000,) contains
        the target samples. If ``as_frame=True``, both arrays are pandas
        objects, i.e. ``X`` a dataframe and ``y`` a series.

    References
    ----------
    .. [1] A. Ben-David, "Automatic generation of symbolic multiattribute
           ordinal knowledge-based DSSs: methodology and applications",
           Decision Sciences, vol. 23, no. 6, pp. 1357-1372, 1992.

    Examples
    --------
    >>> from skordinal.datasets import load_lev
    >>> bunch = load_lev()
    >>> bunch.data.shape
    (1000, 4)
    >>> bunch.target_names.tolist()
    ['1', '2', '3', '4', '5']
    """
    return _load_bundled(
        "lev",
        [f"in{i + 1}" for i in range(4)],
        return_X_y=return_X_y,
        as_frame=as_frame,
    )


@validate_params(
    {"return_X_y": ["boolean"], "as_frame": ["boolean"]},
    prefer_skip_nested_validation=True,
)
def load_swd(*, return_X_y=False, as_frame=False):
    """Load and return the bundled SWD dataset (ordinal classification).

    Qualified social workers fill in ten ordinal risk-assessment attributes for
    child-safety cases, and the target is the ordinal risk level used in
    family-court decisions, on a 1-4 scale (4 ordered classes) [1]_.

    =================   ===================
    Classes                               4
    Samples per class   [32, 352, 399, 217]
    Samples total                      1000
    Dimensionality                       10
    Features                        ordinal
    =================   ===================

    Parameters
    ----------
    return_X_y : bool, default=False
        If True, returns ``(data, target)`` instead of a Bunch object. See
        below for more information about the ``data`` and ``target`` objects.

    as_frame : bool, default=False
        If True, the data is a pandas DataFrame including columns with
        appropriate dtypes (numeric). The target is a pandas DataFrame or
        Series depending on the number of target columns. If ``return_X_y`` is
        True, then (``data``, ``target``) will be pandas DataFrames or Series
        as described below.

    Returns
    -------
    data : :class:`~sklearn.utils.Bunch`
        Dictionary-like object, with the following attributes.

        data : {ndarray, dataframe} of shape (1000, 10)
            The data matrix. If ``as_frame=True``, ``data`` will be a pandas
            DataFrame.
        target : {ndarray, Series} of shape (1000,)
            The classification target. If ``as_frame=True``, ``target`` will
            be a pandas Series. Its labels are 0 to 3.
        feature_names : list of str
            The names of the dataset columns, ``in1`` to ``in10``.
        target_names : ndarray of shape (4,)
            The names of target classes, ``"1"`` to ``"4"``.
        n_classes : int
            The number of classes, that of ``target_names``.
        frame : DataFrame of shape (1000, 11) or None
            DataFrame with ``data`` and ``target`` if ``as_frame=True``, else
            ``None``.
        DESCR : str
            The full description of the dataset.
        filename : str
            The name of the CSV file.
        data_module : str
            The module of the dataset, from which ``importlib.resources``
            reads it.

    (data, target) : tuple if ``return_X_y`` is True
        A tuple of two ndarrays. The first contains a 2D array of shape
        (1000, 10) with each row representing one sample and the columns
        representing the features. The second array of shape (1000,) contains
        the target samples. If ``as_frame=True``, both arrays are pandas
        objects, i.e. ``X`` a dataframe and ``y`` a series.

    References
    ----------
    .. [1] A. Ben-David, "Automatic generation of symbolic multiattribute
           ordinal knowledge-based DSSs: methodology and applications",
           Decision Sciences, vol. 23, no. 6, pp. 1357-1372, 1992.

    Examples
    --------
    >>> from skordinal.datasets import load_swd
    >>> bunch = load_swd()
    >>> bunch.data.shape
    (1000, 10)
    >>> bunch.target_names.tolist()
    ['1', '2', '3', '4']
    """
    return _load_bundled(
        "swd",
        [f"in{i + 1}" for i in range(10)],
        return_X_y=return_X_y,
        as_frame=as_frame,
    )


@validate_params(
    {"return_X_y": ["boolean"], "as_frame": ["boolean"]},
    prefer_skip_nested_validation=True,
)
def load_balance_scale(*, return_X_y=False, as_frame=False):
    """Load and return the bundled Balance Scale dataset (ordinal classification).

    A synthetic dataset models Piaget-style balance-scale experiments [1]_.
    Each sample gives the weight and distance of the objects on the left and
    right pans, and the ordinal target tells which way the scale tips, ``L``
    (left), ``B`` (balanced) or ``R`` (right).

    =================   ==============
    Classes                          3
    Samples per class   [288, 49, 288]
    Samples total                  625
    Dimensionality                   4
    Features              integer 1..5
    =================   ==============

    Parameters
    ----------
    return_X_y : bool, default=False
        If True, returns ``(data, target)`` instead of a Bunch object. See
        below for more information about the ``data`` and ``target`` objects.

    as_frame : bool, default=False
        If True, the data is a pandas DataFrame including columns with
        appropriate dtypes (numeric). The target is a pandas DataFrame or
        Series depending on the number of target columns. If ``return_X_y`` is
        True, then (``data``, ``target``) will be pandas DataFrames or Series
        as described below.

    Returns
    -------
    data : :class:`~sklearn.utils.Bunch`
        Dictionary-like object, with the following attributes.

        data : {ndarray, dataframe} of shape (625, 4)
            The data matrix. If ``as_frame=True``, ``data`` will be a pandas
            DataFrame.
        target : {ndarray, Series} of shape (625,)
            The classification target. If ``as_frame=True``, ``target`` will
            be a pandas Series. Its labels are 0 to 2.
        feature_names : list of str
            The names of the dataset columns, ``left_weight``,
            ``left_distance``, ``right_weight`` and ``right_distance``.
        target_names : ndarray of shape (3,)
            The names of target classes, ``"L"``, ``"B"`` and ``"R"``.
        n_classes : int
            The number of classes, that of ``target_names``.
        frame : DataFrame of shape (625, 5) or None
            DataFrame with ``data`` and ``target`` if ``as_frame=True``, else
            ``None``.
        DESCR : str
            The full description of the dataset.
        filename : str
            The name of the CSV file.
        data_module : str
            The module of the dataset, from which ``importlib.resources``
            reads it.

    (data, target) : tuple if ``return_X_y`` is True
        A tuple of two ndarrays. The first contains a 2D array of shape
        (625, 4) with each row representing one sample and the columns
        representing the features. The second array of shape (625,) contains
        the target samples. If ``as_frame=True``, both arrays are pandas
        objects, i.e. ``X`` a dataframe and ``y`` a series.

    References
    ----------
    .. [1] R. S. Siegler, "Three aspects of cognitive development",
           Cognitive Psychology, vol. 8, pp. 481-520, 1976.

    Examples
    --------
    >>> from skordinal.datasets import load_balance_scale
    >>> bunch = load_balance_scale()
    >>> bunch.data.shape
    (625, 4)
    >>> bunch.target_names.tolist()
    ['L', 'B', 'R']
    """
    return _load_bundled(
        "balance_scale",
        ["left_weight", "left_distance", "right_weight", "right_distance"],
        return_X_y=return_X_y,
        as_frame=as_frame,
    )
