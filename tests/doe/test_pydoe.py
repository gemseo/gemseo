# Copyright 2021 IRT Saint Exupéry, https://www.irt-saintexupery.com
#
# This program is free software; you can redistribute it and/or
# modify it under the terms of the GNU Lesser General Public
# License version 3 as published by the Free Software Foundation.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program; if not, write to the Free Software Foundation,
# Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301, USA.
# Contributors:
#    INITIAL AUTHORS - API and implementation and/or documentation
#      :author: Damien Guenot - 20 avr. 2016
#      :author: Francois Gallard
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
from __future__ import annotations

import logging
from typing import Any

import pytest
from numpy import array
from numpy import array_equal
from numpy import unique
from numpy.linalg import norm
from numpy.random import default_rng
from numpy.testing import assert_equal
from pydantic import ValidationError

from gemseo.doe import PYDOE_CCDESIGN_Settings
from gemseo.doe import PYDOE_LHS_Settings
from gemseo.doe.factory import doe_library_factory
from gemseo.doe.pydoe.pydoe import PyDOELibrary
from gemseo.problem.optimization.rosenbrock import Rosenbrock
from gemseo.space import DesignSpace
from gemseo.space import RandomSpace
from gemseo.uncertainty.distribution import SPUniformDistribution_Settings
from gemseo.util.testing.helper import assert_exception

from .utils import execute_problem
from .utils import generate_test_functions

doe_lib_name = "PyDOELibrary"


def test_invalid_algo(snapshot) -> None:
    """Check that an invalid algorithm name."""
    with assert_exception(ValueError, snapshot):
        execute_problem(
            "unknown_algo",
            dim=2,
            n_samples=3,
        )


def test_lhs_maximin() -> None:
    """Check that an optimal LHS and LHS are different."""
    dim = 3
    algo_name = "PYDOE_LHS"
    n_samples = 100
    doe_library = execute_problem(
        algo_name,
        dim=dim,
        n_samples=n_samples,
        criterion="maximin",
    )
    samples_maximin = doe_library.unit_samples
    doe_library = execute_problem(algo_name, dim=dim, n_samples=n_samples)
    samples = doe_library.unit_samples
    assert norm(samples - samples_maximin) / norm(samples_maximin) >= 1e-8


@pytest.mark.parametrize(
    ("algo_name", "options"),
    [
        ("PYDOE_CCDESIGN", {"alpha": "unknown_value"}),
        ("PYDOE_CCDESIGN", {"face": "unknown_value"}),
        ("PYDOE_CCDESIGN", {"center": 1}),
        ("PYDOE_BBDESIGN", {"center": (4, 4)}),
        (
            "PYDOE_LHS",
            {"criterion": "corr", "iterations": "unknown_value", "n_samples": 2},
        ),
        ("PYDOE_LHS", {"criterion": "unknown_value", "n_samples": 2}),
    ],
)
def test_algo_with_unknown_options(algo_name, options, snapshot) -> None:
    """Check that exceptions are raised when unknown options are passed to an algo."""
    with assert_exception(ValidationError, snapshot):
        execute_problem(algo_name, dim=3, **options)


@pytest.mark.parametrize(
    ("algo_name", "dim", "n_samples", "options"),
    [
        ("PYDOE_CCDESIGN", 5, 62, {"center": [10, 10]}),
        ("PYDOE_BBDESIGN", 5, 41, {"center": 1}),
        ("PYDOE_LHS", 2, 3, {"n_samples": 3, "criterion": "corr"}),
        ("PYDOE_LHS", 2, 3, {"n_samples": 3, "criterion": "centermaximin"}),
        ("PYDOE_LHS", 2, 3, {"n_samples": 3, "criterion": "center"}),
        ("PYDOE_LHS", 2, 3, {"n_samples": 3, "criterion": "maximin"}),
    ],
)
def test_algos(algo_name, dim, n_samples, options) -> None:
    """Check that the PyDOE library returns samples correctly shaped."""
    doe_library = execute_problem(algo_name, dim=dim, **options)
    assert doe_library.unit_samples.shape == (n_samples, dim)


@pytest.mark.parametrize("relax_integer_variables", [False, True])
def test_integer_lhs(relax_integer_variables) -> None:
    """Check that a DOE over an integer variable stores integers.

    A DOE handles integer variables,
    so the driver never relaxes them,
    whatever `relax_integer_variables` asks for.
    """
    problem = Rosenbrock()
    problem.input_space.add_integer_variable("y", lower_bound=10, upper_bound=15)
    doe_library_factory.execute(
        problem,
        settings=PYDOE_LHS_Settings(
            n_samples=10, relax_integer_variables=relax_integer_variables
        ),
    )

    samples = array(problem.database.get_x_vect_history())[:, -1]
    assert all(int(sample) == sample for sample in samples)
    assert ((samples >= 10.0) & (samples <= 15.0)).all()


def get_expected_nsamples(
    algo: str,
    dim: int,
    n_samples: int | None = None,
) -> int | None:
    """Returns the expected number of samples.

    This number depends on the dimension of the problem.

    Args:
       algo: The name of the DOE algorithm.
       dim: The dimension of the variables space.
       n_samples: The number of samples.
           If None, deduce it from the dimension of the variables space.

    Returns:
        The expected number of samples.
    """
    if algo == "PYDOE_FF2N":
        return 2**dim
    if algo == "PYDOE_BBDESIGN" and dim == 5:
        return 46
    if algo == "PYDOE_PBDESIGN":
        if dim == 1:
            return 4
        if dim == 5:
            return 8
    if algo == "PYDOE_CCDESIGN" and dim == 5:
        return 50
    if algo == "PYDOE_FULLFACT":
        return None
    return n_samples


def get_options(
    algo_name: str,
    dim: int,
) -> dict[str, Any]:
    """Returns the options of the algorithms.

    Args:
        algo_name: The name of the DOE algorithm.
        dim: The dimension of the variables spaces.:param algo_name: param dim:

    Returns:
        The options of the DOE algorithm.
    """
    if algo_name in ["PYDOE_LHS", "PYDOE_FULLFACT"]:
        return {"n_samples": 13}
    return {}


@pytest.mark.parametrize(
    "test_method",
    generate_test_functions(doe_lib_name, get_expected_nsamples, get_options),
)
def test_methods(test_method) -> None:
    """Apply the tests generated by the."""
    test_method()


def test_lhs_seed():
    lhs = PyDOELibrary("PYDOE_LHS")
    reference = lhs.sample_unit_hypercube(2, PYDOE_LHS_Settings(n_samples=3))
    # Same seed, same samples.
    assert_equal(
        lhs.sample_unit_hypercube(2, PYDOE_LHS_Settings(n_samples=3, seed=lhs.seed)),
        reference,
    )
    assert_equal(
        lhs.sample_unit_hypercube(2, PYDOE_LHS_Settings(n_samples=3, seed=2)),
        lhs.sample_unit_hypercube(2, PYDOE_LHS_Settings(n_samples=3, seed=2)),
    )
    # Different seeds, different samples.
    assert not array_equal(
        lhs.sample_unit_hypercube(2, PYDOE_LHS_Settings(n_samples=3, seed=2)), reference
    )
    assert not array_equal(
        lhs.sample_unit_hypercube(
            2, PYDOE_LHS_Settings(n_samples=3, seed=default_rng(seed=123))
        ),
        reference,
    )


@pytest.mark.parametrize(
    ("algo_name", "options"),
    [
        ("PYDOE_BBDESIGN", {}),
        ("PYDOE_CCDESIGN", {"face": "cci"}),
        ("PYDOE_FF2N", {}),
        ("PYDOE_FULLFACT", {"n_samples": 13}),
        ("PYDOE_LHS", {"n_samples": 13}),
        ("PYDOE_PBDESIGN", {}),
    ],
    ids=["bbdesign", "ccdesign-cci", "ff2n", "fullfact", "lhs", "pbdesign"],
)
def test_unit_samples_in_bounds(algo_name, options) -> None:
    """Check that the unit samples lie in [0, 1]."""
    unit_samples = execute_problem(algo_name, dim=3, **options).unit_samples
    assert unit_samples.min() >= 0.0
    assert unit_samples.max() <= 1.0


def test_ccdesign_default_levels() -> None:
    """Check that the default central composite design has three levels per input."""
    unit_samples = execute_problem("PYDOE_CCDESIGN", dim=3).unit_samples
    assert_equal(unique(unit_samples), array([0.0, 0.5, 1.0]))


@pytest.fixture
def random_space() -> RandomSpace:
    """A random space with two uniform random variables."""
    random_space = RandomSpace()
    random_space.add_variable("x", SPUniformDistribution_Settings())
    random_space.add_variable("y", SPUniformDistribution_Settings())
    return random_space


@pytest.mark.parametrize(
    "sample",
    [
        lambda library, space, settings: library.sample_space(
            space, settings, use_unit_samples=True
        ),
        lambda library, space, settings: library.sample_unit_hypercube(2, settings),
    ],
    ids=["sample_space", "sample_unit_hypercube"],
)
def test_ccdesign_circumscribed_unit_samples(caplog, random_space, sample) -> None:
    """Check that the circumscribed unit samples exceed [0, 1] without warning."""
    unit_samples = sample(
        PyDOELibrary("PYDOE_CCDESIGN"),
        random_space,
        PYDOE_CCDESIGN_Settings(face="ccc"),
    )
    assert unit_samples.min() < 0.0
    assert unit_samples.max() > 1.0
    # The unit samples are not mapped to a space.
    assert not caplog.records


def test_ccdesign_circumscribed_design_space(caplog) -> None:
    """Check the warning of the circumscribed design with a design space."""
    unit_samples = execute_problem("PYDOE_CCDESIGN", dim=3, face="ccc").unit_samples
    assert unit_samples.min() < 0.0
    assert unit_samples.max() > 1.0
    assert any(
        name == "gemseo.space._design.normalizer"
        and level == logging.WARNING
        and message.startswith(
            "All components of the normalized vector should be between 0 and 1; "
            "lower bounds violated: "
        )
        for name, level, message in caplog.record_tuples
    )


def test_ccdesign_circumscribed_random_space(random_space, snapshot) -> None:
    """Check that the circumscribed central composite design rejects a random space."""
    with assert_exception(ValueError, snapshot):
        PyDOELibrary("PYDOE_CCDESIGN").sample_space(
            random_space, PYDOE_CCDESIGN_Settings(face="ccc")
        )


def test_ccdesign_circumscribed_unbounded(caplog, snapshot) -> None:
    """Check that an unbounded design space is rejected before checking the bounds.

    The unit samples outside the bounds are not reported, as the space is unbounded.
    """
    design_space = DesignSpace()
    design_space.add_real_variable("x", lower_bound=0.0)
    design_space.add_real_variable("y", lower_bound=0.0, upper_bound=1.0)
    with assert_exception(ValueError, snapshot):
        PyDOELibrary("PYDOE_CCDESIGN").sample_space(
            design_space, PYDOE_CCDESIGN_Settings(face="ccc")
        )

    assert not caplog.records


@pytest.mark.parametrize(
    ("settings", "logged"),
    [
        ({}, False),
        ({"alpha": "rotatable", "face": "ccc"}, False),
        ({"alpha": "rotatable"}, True),
        ({"alpha": "r", "face": "faced"}, True),
    ],
    ids=[
        "default",
        "ccc-alpha",
        "ccf-alpha",
        "faced-alpha",
    ],
)
def test_ccdesign_alpha_warning(caplog, settings, logged) -> None:
    """Check the warning about alpha with a face-centred design."""
    settings = PYDOE_CCDESIGN_Settings(**settings)
    message = (
        "The setting alpha has no effect "
        f"with a face-centred central composite design (face='{settings.face}')."
    )
    record = ("gemseo.doe.pydoe.settings.pydoe_ccdesign", logging.WARNING, message)
    assert (record in caplog.record_tuples) is logged
