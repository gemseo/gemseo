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
from __future__ import annotations

from typing import Final

import pytest
from numpy import array
from numpy.testing import assert_array_equal
from scipy.interpolate import PchipInterpolator

from gemseo.core.function.array_function import ArrayFunction
from gemseo.enum import ApproximationMode
from gemseo.optimization import JoinesHouckAdditivePenalty_Settings
from gemseo.optimization import OptimizationProblem
from gemseo.optimization.penalty.sine_penalty_optimization import _ContinuousIndex
from gemseo.space import DesignSpace
from gemseo.util.derivative.check.function import FunctionJacobianChecker

from .helper import choices
from .helper import sine

discrete_values: Final[dict[str, float]] = {
    "left_extrapolation": 0.5,
    "first_piece": 1.3,
    "second_piece": 3.2,
    "third_piece": 7.4,
    "right_extrapolation": 11.0,
}
"""Values of the discrete variable, one per region of its continuous index.

They are bound to the regions:
the extrapolations below and above the choices
and the cubic pieces between two consecutive choices.
"""


@pytest.mark.parametrize("value", discrete_values.values(), ids=discrete_values.keys())
def test_continuous_index(value) -> None:
    """Check the continuous index and its derivative against SciPy."""
    interpolator = PchipInterpolator(choices, [0.0, 1.0, 2.0, 3.0])
    index, derivative = _ContinuousIndex(choices).compute(array(value))
    assert index == pytest.approx(interpolator(value), abs=1e-12)
    assert derivative == pytest.approx(interpolator.derivative()(value), abs=1e-12)


@pytest.mark.parametrize("value", discrete_values.values(), ids=discrete_values.keys())
def test_continuous_index_complex_step(value) -> None:
    """Check the derivative of the continuous index with the complex step.

    The interpolation of SciPy does not support the complex step.
    """
    continuous_index = _ContinuousIndex(choices)
    _, derivative = continuous_index.compute(array(value))
    step = 1e-30
    complex_index, _ = continuous_index.compute(array(value + step * 1j))
    assert complex_index.imag / step == pytest.approx(derivative, abs=1e-12)


@pytest.mark.parametrize(("index", "choice"), enumerate(choices))
def test_continuous_index_at_the_choices(index, choice) -> None:
    """Check that the continuous index of a choice is its index."""
    assert _ContinuousIndex(choices).compute(array(choice))[0] == pytest.approx(
        index, abs=1e-12
    )


@pytest.mark.parametrize(
    ("penalty_index", "x", "expected"),
    [
        (1, [3.0, 2.0, 7.5, 5.0, 0.0], 0.0),
        (2, [3.0, 2.0, 7.5, 5.0, 0.0], 1.0),
        (3, [3.0, 2.0, 7.0, 5.0, 0.0], 0.0),
    ],
    ids=["integer", "half_integer", "choice"],
)
def test_penalty_values(mixed_problem, penalty_index, x, expected) -> None:
    """Check the values of the penalties at admissible and relaxed values."""
    penalty = sine.create_penalties(mixed_problem)[0][1][penalty_index]
    assert penalty.evaluate(array(x))[0] == pytest.approx(expected, abs=1e-30)


def test_penalty_value_between_choices(mixed_problem) -> None:
    """Check that the penalty of a discrete variable is positive between choices."""
    penalty = sine.create_penalties(mixed_problem)[0][1][3]
    assert penalty.evaluate(array([3.0, 2.0, 7.0, 3.0, 0.0]))[0] > 0.1


def test_penalty_jacobian_at_an_integer_design_vector(mixed_problem) -> None:
    """Check that an integer design vector does not truncate the Jacobian."""
    penalty = sine.create_penalties(mixed_problem)[0][1][3]
    assert penalty.jac(array([3, 2, 7, 3, 0]))[0, 3] != 0.0


@pytest.mark.parametrize(
    "approximation_mode",
    [ApproximationMode.CENTERED_DIFFERENCES, ApproximationMode.COMPLEX_STEP],
    ids=["centered_differences", "complex_step"],
)
@pytest.mark.parametrize(
    "x",
    [array([3.3, 2.3, 7.6, 3.3, 0.3]), array([3.0, 2.0, 7.0, 6.2, 0.3])],
    ids=["relaxed", "admissible_integers"],
)
@pytest.mark.parametrize("penalty_index", [0, 1, 2, 3], ids=["n", "m_0", "m_1", "d"])
def test_penalty_jacobian(mixed_problem, penalty_index, x, approximation_mode) -> None:
    """Check the Jacobian of a penalty against its approximation."""
    penalty = sine.create_penalties(mixed_problem)[0][1][penalty_index]
    assert FunctionJacobianChecker(penalty).check(
        x, approximation_mode=approximation_mode
    )


def test_projection_of_a_discrete_variable() -> None:
    r"""Check that a discrete variable is projected in index space.

    The relaxed solution $d = 5.4$ of the first sub-problem,
    unpenalized,
    minimizing $(d - 5.4)^2$ over the choices $0, 1, 10$,
    has the continuous index $\sigma(5.4) \approx 1.78$,
    so that its penalty, about 0.42, drives it towards the choice 10,
    while its nearest choice is 1.
    This penalty is lower than the tolerance, which stops the run,
    and the outer iterate recorded is the choice 10.
    """
    design_space = DesignSpace()
    design_space.add_discrete_variable("d", choices=[0.0, 1.0, 10.0], value=0.0)
    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(
        lambda x: (x - 5.4) ** 2, name="f", jac=lambda x: 2 * (x - 5.4)[None, :]
    )
    result = sine.execute(
        problem, strategy_settings=JoinesHouckAdditivePenalty_Settings(tolerance=0.9)
    )
    assert result.message == "Every penalty strategy has converged."
    assert_array_equal(problem.database.get_x_vect(-1), [10.0])


@pytest.mark.parametrize(
    ("value", "choice"), [(-2.0, 0.0), (25.0, 10.0)], ids=["below", "above"]
)
def test_projection_outside_the_choices(value, choice) -> None:
    """Check that a value outside the choices is projected onto the nearest one.

    Outside the choices,
    the continuous index extends its first and last cubic pieces
    and is not monotone:
    for the choices 0, 1, 10,
    the index of -2 is closer to the index of 10 than to the index of 0.
    """
    assert _ContinuousIndex(array([0.0, 1.0, 10.0])).project(value) == choice


@pytest.mark.filterwarnings("error")
def test_projection_of_a_complex_value() -> None:
    """Check that the projection of a complex value ignores its imaginary part."""
    assert _ContinuousIndex(choices).project(choices[1] + 1e-30j) == choices[1]
