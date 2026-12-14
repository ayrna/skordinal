"""Tests for the parameter validation of the public functions."""

from importlib import import_module

import pytest
from sklearn.tests.test_public_functions import (
    _check_function_param_validation,
    _get_func_info,
)

import skordinal

PARAM_VALIDATION_FUNCTION_LIST = [
    f"{module.__name__}.{name}"
    for module in [import_module(f"skordinal.{name}") for name in skordinal.__all__]
    for name in module.__all__
    if hasattr(getattr(module, name), "_skl_parameter_constraints")
    and getattr(module, name).__module__.startswith("skordinal.")
]


@pytest.mark.parametrize("func_module", PARAM_VALIDATION_FUNCTION_LIST)
def test_function_param_validation(func_module):
    """Each parameter of a public function rejects an invalid type and value."""
    func, func_name, func_params, required_params = _get_func_info(func_module)
    _check_function_param_validation(
        func,
        func_name,
        func_params,
        required_params,
        func._skl_parameter_constraints,
    )
