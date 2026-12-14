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

"""Tests of the incremental penalty optimization driver."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Final

import pytest
from numpy import arange
from numpy import array
from numpy import concatenate
from numpy.testing import assert_allclose

from gemseo.core.function.array_function import ArrayFunction
from gemseo.enum import ApproximationMode
from gemseo.optimization import OptimizationProblem
from gemseo.optimization.penalty.incremental_penalty_optimization import (
    IncrementalPenaltyOptimization,
)
from gemseo.space import DesignSpace
from gemseo.util.derivative.check.function import FunctionJacobianChecker
from gemseo.util.testing.helper import assert_exception

from .helper import choices
from .helper import encoded_value
from .helper import incremental

if TYPE_CHECKING:
    from gemseo.util.typing import RealArray


def compute_variance(increments: RealArray, values: RealArray) -> float:
    """Compute the normalized variance of the values under the weights of increments.

    Args:
        increments: The increments.
        values: The admissible values.

    Returns:
        The variance divided by its largest value.
    """
    weights = concatenate(([1.0], increments)) - concatenate((increments, [0.0]))
    mean = weights @ values
    return 4 * (weights @ values**2 - mean**2) / (values[-1] - values[0]) ** 2


mixed_value: Final[RealArray] = array([0.3, 1.0, 0.7, 0.2, 0.6, 0.1, 0.9, 0.5, 0.4])
"""A value of the encoded space of the mixed problem with relaxed increments.

The encoded vector is `[x, m_0 (3 increments), m_1 (2), d (3)]`,
`m_2` having a single admissible value.
"""

parametrize_mixed_penalties: Final[pytest.MarkDecorator] = pytest.mark.parametrize(
    ("penalty_name", "increment_slice", "values"),
    [
        ("m[0]_incremental_penalty", slice(1, 4), arange(4.0)),
        ("m[1]_incremental_penalty", slice(4, 6), arange(3.0)),
        ("d_incremental_penalty", slice(6, 9), choices),
    ],
    ids=["m_0", "m_1", "d"],
)
"""The penalties of the mixed problem, their increments and admissible values."""

parametrize_use_value_distances: Final[pytest.MarkDecorator] = pytest.mark.parametrize(
    "use_value_distances", [True, False], ids=["value_distances", "rank_distances"]
)
"""Whether the penalties use the admissible values rather than their ranks."""


def get_mixed_penalties(use_value_distances: bool) -> dict[str, ArrayFunction]:
    """Return the penalties of a problem with real, integer and discrete variables.

    The integer variable `m` has 3 components, with 4, 3 and 1 admissible values.

    Args:
        use_value_distances: Whether to use the admissible values
            rather than their ranks.

    Returns:
        The penalties bound to their names.
    """
    design_space = DesignSpace()
    design_space.add_real_variable("x", lower_bound=-2.0, upper_bound=2.0, value=0.0)
    design_space.add_integer_variable(
        "m", size=3, lower_bound=0, upper_bound=[3, 2, 0], value=[1, 1, 0]
    )
    design_space.add_discrete_variable("d", choices=choices, value=1.0)
    problem = OptimizationProblem(design_space)
    ((_, penalties),) = incremental.create_penalties(
        problem, use_value_distances=use_value_distances
    )
    return {penalty.name: penalty for penalty in penalties}


def test_penalty_names() -> None:
    """Check the names of the penalties.

    A component with a single admissible value is not penalized.
    """
    assert list(get_mixed_penalties(True)) == [
        "m[0]_incremental_penalty",
        "m[1]_incremental_penalty",
        "d_incremental_penalty",
    ]


@parametrize_use_value_distances
@parametrize_mixed_penalties
def test_penalty_values(
    use_value_distances, penalty_name, increment_slice, values
) -> None:
    """Check that a penalty is the normalized variance of the admissible values.

    The variance is computed under the weights that the increments stand for,
    with the admissible values or their ranks.
    """
    if not use_value_distances:
        values = arange(float(values.size))

    penalty = get_mixed_penalties(use_value_distances)[penalty_name]
    assert_allclose(
        penalty.evaluate(mixed_value),
        compute_variance(mixed_value[increment_slice], values),
        rtol=1e-12,
    )


@pytest.mark.parametrize(
    "approximation_mode",
    [ApproximationMode.CENTERED_DIFFERENCES, ApproximationMode.COMPLEX_STEP],
    ids=["centered_differences", "complex_step"],
)
@parametrize_use_value_distances
@parametrize_mixed_penalties
def test_penalty_jacobians(
    approximation_mode, use_value_distances, penalty_name, increment_slice, values
) -> None:
    """Check the Jacobian of a penalty."""
    penalty = get_mixed_penalties(use_value_distances)[penalty_name]
    assert FunctionJacobianChecker(penalty).check(
        mixed_value, approximation_mode=approximation_mode
    )


@parametrize_use_value_distances
@parametrize_mixed_penalties
def test_penalty_zero_at_binary_increments(
    use_value_distances, penalty_name, increment_slice, values
) -> None:
    """Check that a penalty is zero at binary increments."""
    penalty = get_mixed_penalties(use_value_distances)[penalty_name]
    binary_value = array([0.3, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0])
    assert_allclose(penalty.evaluate(binary_value), 0.0, atol=1e-15)


def test_infinite_integer_bound(snapshot) -> None:
    """Check that an integer variable must have finite bounds before the run."""
    design_space = DesignSpace()
    design_space.add_integer_variable("n", lower_bound=0, value=1)
    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(lambda x: x**2, name="f")
    with assert_exception(ValueError, snapshot):
        incremental.execute(problem)

    assert not problem.database


def test_no_state_after_a_run(mixed_problem) -> None:
    """Check that the driver keeps no encoding after a run."""
    driver = IncrementalPenaltyOptimization()
    driver.execute(mixed_problem, settings=incremental.create_settings())
    assert driver._IncrementalPenaltyOptimization__encoding is None


@pytest.mark.parametrize(
    ("method_name", "shape"),
    [("evaluate", (1,)), ("jac", (1, 34))],
    ids=["value", "jacobian"],
)
def test_penalty_shapes(mixed_problem, method_name, shape) -> None:
    """Check that a penalty is a 1-D array of size 1 with a 2-D Jacobian."""
    ((_, penalties),) = incremental.create_penalties(mixed_problem)
    assert getattr(penalties[0], method_name)(encoded_value).shape == shape
