# Copyright 2022 Airbus SAS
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
"""Tests for the knapsack problem."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Final

import pytest
from numpy import array
from numpy import inf
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal

from gemseo.enum import VariableType
from gemseo.problem.optimization.knapsack import Knapsack
from gemseo.util.derivative.check.function import FunctionJacobianChecker
from gemseo.util.testing.helper import assert_exception

if TYPE_CHECKING:
    from gemseo.util.typing import RealArray

_values: Final[tuple[float, ...]] = (1.0, 2.0, 3.0)
"""The values of the items."""

_weights: Final[tuple[float, ...]] = (4.0, 5.0, 6.0)
"""The weights of the items."""

_x: Final[RealArray] = array([1.0, 0.0, 2.0])
"""The numbers of copies of the items at which to evaluate the functions."""


@pytest.fixture(scope="module")
def problem() -> Knapsack:
    """A knapsack problem limited in weight and number of items."""
    return Knapsack(_values, _weights, capacity_weight=10.0, capacity_items=2)


@pytest.mark.parametrize(
    ("index", "expected"),
    [
        pytest.param(None, array([-7.0]), id="objective"),
        pytest.param(0, array([6.0]), id="weight_surpass"),
        pytest.param(1, array([1.0]), id="items_surpass"),
    ],
)
def test_function_value(problem, index, expected) -> None:
    """Check the values of the objective, maximized, and of the constraints."""
    function = problem.objective if index is None else problem.constraints[index]
    assert_allclose(function.evaluate(_x), expected)


@pytest.mark.parametrize(
    "index", [None, 0, 1], ids=["objective", "weight_surpass", "items_surpass"]
)
def test_jacobian(problem, index) -> None:
    """Check the analytical Jacobians of the objective and constraints."""
    function = problem.objective if index is None else problem.constraints[index]
    assert FunctionJacobianChecker(function).check(_x, step=1e-7)


def test_jacobian_is_a_copy() -> None:
    """Check that scaling the weight Jacobian in place keeps the weights."""
    constraint = Knapsack(_values, _weights, capacity_weight=10.0).constraints[0]
    jacobian = constraint.jac(_x)
    jacobian *= 2.0
    assert_allclose(constraint.evaluate(_x), array([6.0]))


@pytest.mark.parametrize(
    ("kwargs", "names"),
    [
        pytest.param({"capacity_weight": 1.0}, ("weight_surpass",), id="weight"),
        pytest.param({"capacity_items": 1}, ("items_surpass",), id="items"),
    ],
)
def test_constraints(kwargs, names) -> None:
    """Check that a constraint is added for each capacity."""
    problem = Knapsack(_values, _weights, **kwargs)
    assert tuple(constraint.name for constraint in problem.constraints) == names


@pytest.mark.parametrize(
    ("kwargs", "upper_bound"),
    [
        pytest.param({}, array([1, 1, 1]), id="binary"),
        pytest.param({"binary": False}, array([inf, inf, inf]), id="unbounded"),
        pytest.param({"items_ub": (2, 3, 4)}, array([2, 3, 4]), id="bounded"),
    ],
)
def test_design_space(kwargs, upper_bound) -> None:
    """Check the design space of the different variants of the problem."""
    design_space = Knapsack(
        _values, _weights, capacity_weight=1.0, initial_guess=(1, 0, 1), **kwargs
    ).design_space
    assert design_space.variables["x"].type == VariableType.INTEGER
    assert_array_equal(design_space.get_lower_bounds(), array([0, 0, 0]))
    assert_array_equal(design_space.get_upper_bounds(), upper_bound)
    assert_array_equal(design_space.get_current_value(), array([1, 0, 1]))


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"weights": (1.0,), "capacity_weight": 1.0}, id="weights"),
        pytest.param({"weights": _weights}, id="no_capacity"),
        pytest.param(
            {"values": (), "weights": (), "capacity_weight": 1.0}, id="no_item"
        ),
        pytest.param(
            {
                "values": array([_values]),
                "weights": array([_weights]).T,
                "capacity_weight": 1.0,
            },
            id="dimensions",
        ),
        pytest.param(
            {"weights": _weights, "capacity_weight": 0.0, "capacity_items": 0},
            id="capacities",
        ),
        pytest.param(
            {
                "weights": (1.0,),
                "items_ub": (1, 2),
                "initial_guess": (1, 0, 1, 0),
            },
            id="all",
        ),
    ],
)
def test_errors(kwargs, snapshot) -> None:
    """Check the errors raised for an ill-defined problem."""
    with assert_exception(ValueError, snapshot):
        Knapsack(**({"values": _values} | kwargs))


def test_create_random_unbounded() -> None:
    """Check that a random unbounded knapsack problem has no upper bound."""
    problem = Knapsack.create_random(4, binary=False)
    assert_array_equal(
        problem.design_space.get_upper_bounds(), array([inf, inf, inf, inf])
    )


def test_create_random_capacity() -> None:
    """Check that the capacity of a random knapsack problem uses capacity_level."""
    problem = Knapsack.create_random(4, capacity_level=0.5)
    assert_allclose(
        problem.constraints[0].evaluate(array([0.0, 0.0, 0.0, 0.0])),
        array([-0.5 * problem._weights.sum()]),
    )


def test_create_random_seed() -> None:
    """Check that the seed makes a random knapsack problem reproducible."""
    problem = Knapsack.create_random(4, seed=3)
    other_problem = Knapsack.create_random(4, seed=3)
    assert_array_equal(other_problem._values, problem._values)
    assert_array_equal(other_problem._weights, problem._weights)


@pytest.mark.parametrize(
    ("n_items", "capacity_level"),
    [
        pytest.param(0, 0.5, id="n_items"),
        pytest.param(2, 1.0, id="capacity_level"),
        pytest.param(-1, 0.0, id="all"),
    ],
)
def test_create_random_errors(n_items, capacity_level, snapshot) -> None:
    """Check the errors raised when creating a random knapsack problem."""
    with assert_exception(ValueError, snapshot):
        Knapsack.create_random(n_items, capacity_level=capacity_level)
