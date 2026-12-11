"""Tests for the link functions of the likelihood losses."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from skordinal._loss import get_link
from skordinal._loss.link import _LINKS

LINKS = list(_LINKS)
METHODS = ["inverse", "logcdf", "logsf", "dlogcdf", "dlogsf", "d2logcdf", "d2logsf"]
T_VALUES = np.concatenate(
    [
        np.linspace(-700.0, 700.0, 141),
        np.linspace(-3.0, 3.0, 25),
        [-750.0, -30.5, -29.5, 750.0],
        # Margins where erfcx or exprel overflow but the curvature is a normal double
        [-37.7, -6.575, 6.575, 37.7],
    ]
)


def mp_distribution(mp, name, t):
    """Return F, 1 - F, F' and F'' of a link at ``t`` with mpmath."""
    t = mp.mpf(t)
    if name == "logit":
        cdf, sf = 1 / (1 + mp.exp(-t)), 1 / (1 + mp.exp(t))
        pdf = cdf * sf
        return cdf, sf, pdf, pdf * (sf - cdf)
    if name == "probit":
        pdf = mp.npdf(t)
        return mp.ncdf(t), mp.ncdf(-t), pdf, -t * pdf
    if name == "cloglog":
        w = mp.exp(t)
        sf = mp.exp(-w)
        return -mp.expm1(-w), sf, w * sf, w * sf * (1 - w)
    if name == "loglog":
        w = mp.exp(-t)
        cdf = mp.exp(-w)
        return cdf, -mp.expm1(-w), w * cdf, w * cdf * (w - 1)
    pdf = 1 / (mp.pi * (1 + t * t))
    return mp.atan2(1, -t) / mp.pi, mp.atan2(1, t) / mp.pi, pdf, -2 * t * pdf**2 * mp.pi


def mp_method(mp, name, method, t):
    """Return the exact value of one method of a link at ``t`` with mpmath."""
    cdf, sf, pdf, dpdf = mp_distribution(mp, name, t)
    return {
        "inverse": cdf,
        "logcdf": mp.log(cdf),
        "logsf": mp.log(sf),
        "dlogcdf": pdf / cdf,
        "dlogsf": -pdf / sf,
        "d2logcdf": dpdf / cdf - (pdf / cdf) ** 2,
        "d2logsf": -dpdf / sf - (pdf / sf) ** 2,
    }[method]


def max_relative_error(mp, values, references):
    """Return the largest relative error, with each overflow or underflow as a limit."""
    tiny = np.finfo(float).tiny
    errors = []
    for value, ref in zip(values, references):
        limit = float(ref)
        # Ask for the infinity or the zero that a reference beyond the doubles rounds to
        if np.isinf(limit):
            errors.append(0.0 if value == limit else mp.inf)
        elif abs(limit) < tiny:
            errors.append(0.0 if abs(value) < tiny else mp.inf)
        elif np.isfinite(value):
            errors.append(abs(mp.mpf(float(value)) - ref) / abs(ref))
        else:
            errors.append(mp.inf)
    return float(max(errors))


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("name", LINKS)
def test_link_mpmath(name, method):
    """Every method matches mpmath to a relative error of 3e-11, or its limit."""
    mp = pytest.importorskip("mpmath")
    values = getattr(get_link(name), method)(T_VALUES)
    # Resolve with 400 digits the complements of distributions within 1e-326 of 1
    with mp.workdps(400):
        references = [mp_method(mp, name, method, t) for t in T_VALUES]
        assert max_relative_error(mp, values, references) < 3e-11


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("name", LINKS)
def test_link_extreme_margins(name):
    """No method gives a NaN or a warning at margins up to the largest double."""
    link = get_link(name)
    fmax = np.finfo(float).max
    big = np.logspace(0.0, 308.0, 309)
    t = np.concatenate([[-fmax], -big[::-1], [0.0], big, [fmax]])

    for method in METHODS:
        assert not np.isnan(getattr(link, method)(t)).any()


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("name", LINKS)
def test_link_infinite_margins(name):
    """The distribution and its logarithms reach their limits at infinite margins."""
    link = get_link(name)
    t = np.array([-np.inf, np.inf])

    assert_array_equal(link.inverse(t), [0.0, 1.0])
    assert_array_equal(link.logcdf(t), [-np.inf, 0.0])
    assert_array_equal(link.logsf(t), [0.0, -np.inf])


@pytest.mark.parametrize("name", LINKS)
def test_link_inverse_identity(name):
    """The link of the inverse gives back its argument."""
    link = get_link(name)
    t = np.linspace(-2.0, 2.0, 21)
    assert_allclose(link.link(link.inverse(t)), t)


@pytest.mark.parametrize(
    "name, method, x, asymptote",
    [
        pytest.param(
            "probit",
            "dlogcdf",
            -np.finfo(float).max,
            np.finfo(float).max,
            id="probit_rate_largest_double",
        ),
        pytest.param("cauchit", "link", 1e-310, -np.inf, id="cauchit_subnormal"),
        pytest.param(
            "cauchit", "link", 1e-10, -1.0 / (np.pi * 1e-10), id="cauchit_near_0"
        ),
        pytest.param(
            "cauchit",
            "link",
            1.0 - 2.0**-40,
            1.0 / (np.pi * 2.0**-40),
            id="cauchit_near_1",
        ),
    ],
)
def test_link_tail_asymptote(name, method, x, asymptote):
    """A method nears its closed-form asymptote far in a tail."""
    assert_allclose(getattr(get_link(name), method)(np.array([x])), [asymptote])


@pytest.mark.parametrize("name", LINKS)
def test_link_reflect(name):
    """The reflected link is ``1 - F(-t)`` and reflects back to the link."""
    link = get_link(name)
    # Stay where F(-t) is far enough from 1 for its complement to keep its precision
    t = np.linspace(-2.0, 2.0, 21)

    reflected = link.reflect()

    assert_allclose(reflected.inverse(t), 1.0 - link.inverse(-t))
    assert reflected.reflect() is link


@pytest.mark.parametrize("name", LINKS)
def test_get_link(name):
    """A name gives the shared link of that name, and a link gives itself."""
    link = get_link(name)
    assert get_link(name) is link
    assert link.name == name
    assert get_link(link) is link


def test_get_link_unknown():
    """An unknown name raises a ValueError."""
    with pytest.raises(ValueError, match="Unknown link 'tobit'"):
        get_link("tobit")
