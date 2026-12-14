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
"""Tests of the relaxation of the integer variables."""

from __future__ import annotations

import itertools
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from numpy import cos
from numpy import pi
from numpy import sin
from numpy.testing import assert_allclose

from gemseo.core.function.array_function import ArrayFunction
from gemseo.optimization import OptimizationProblem
from gemseo.optimization import SLSQP_Settings
from gemseo.optimization.penalty.strategy.settings.joines_houck_additive import (
    JoinesHouckAdditivePenalty_Settings,
)
from gemseo.problem.optimization.power_2 import Power2
from gemseo.space import DesignSpace

from .helper import PenaltyOptimizationForTest
from .helper import add_penalty
from .helper import assert_run_refused
from .helper import create_integer_problem
from .helper import create_settings
from .helper import get_last_outer_iterate
from .helper import not_converged_message

if TYPE_CHECKING:
    from typing import ClassVar
    from typing import Final

    from _pytest.mark.structures import ParameterSet

    from gemseo.optimization.core.base_optimization_library import (
        OptimizationAlgorithmDescription,
    )


class IntegerPenaltyOptimizationForTest(PenaltyOptimizationForTest):
    """A penalty driver declaring to handle the integer variables."""

    ALGORITHM_INFOS: ClassVar[dict[str, OptimizationAlgorithmDescription]] = {
        "PenaltyOptimizationForTest": replace(
            PenaltyOptimizationForTest.ALGORITHM_INFOS["PenaltyOptimizationForTest"],
            handle_integer_variables=True,
        )
    }


integer_drivers: Final[list[ParameterSet]] = [
    pytest.param(PenaltyOptimizationForTest, True, id="relax_integer_variables"),
    pytest.param(
        IntegerPenaltyOptimizationForTest, False, id="driver_handles_integers"
    ),
]
"""The drivers relaxing the integer variables, with `relax_integer_variables`.

A driver declaring to handle the integer variables relaxes them
without `relax_integer_variables`.
"""


@pytest.mark.parametrize(("driver_class", "relax_integer_variables"), integer_drivers)
def test_no_relaxed_variable_in_the_database(
    driver_class, relax_integer_variables
) -> None:
    """Check that the database of the problem marks no variable as relaxed.

    It holds the starting point and the projected outer iterates only,
    so its integer variables take integer values
    and are exported as integers.
    The solution is the best admissible point visited,
    the best feasible one of the database,
    as for the other drivers.
    """
    problem = create_integer_problem()
    result = driver_class().execute(
        problem,
        settings=create_settings(
            strategy_settings=JoinesHouckAdditivePenalty_Settings(tolerance=1e-6),
            relax_integer_variables=relax_integer_variables,
        ),
    )
    assert not problem.database.relaxed_variable_names
    dataset = problem.to_dataset()
    assert dataset.get_view(variable_names="x").to_numpy().dtype.kind == "i"
    assert_allclose(result.x_opt, 3.0)
    assert_allclose(result.x_opt_projected, 3.0)
    for x in problem.database.get_x_vect_history():
        assert_allclose(x, x.round())

    assert_allclose(result.f_opt, 0.16)
    assert_allclose(result.x_opt, problem.optimum.design)


def test_outer_iterates_projected_onto_the_same_point(recorder) -> None:
    """Check the outer iterates whose projections coincide.

    Each outer iterate is an iteration,
    while the database of the problem records a projection once
    and its new-iteration listeners see each new point once.
    """
    problem = create_integer_problem()
    new_points = []
    problem.database.add_new_iter_listener(new_points.append)
    PenaltyOptimizationForTest().execute(
        problem, settings=create_settings(relax_integer_variables=True)
    )
    assert problem.evaluation_counter.current == len(recorder.sub_problems)
    assert len(problem.database) < len(recorder.sub_problems)
    assert len(new_points) == len(problem.database)


def test_integer_variable_not_relaxed(snapshot) -> None:
    """Check that an integer variable must be relaxed by the driver."""
    problem = create_integer_problem()
    assert_run_refused(
        PenaltyOptimizationForTest(), problem, create_settings(), snapshot
    )


def test_create_penalties_from_the_problem_of_the_user() -> None:
    """Check that the penalties are created from the problem the user built.

    Its integer variables are still declared as such,
    so that a derived driver can select the variables to penalize.
    """
    problem = create_integer_problem()
    problems = []
    driver = PenaltyOptimizationForTest()
    create_penalties = driver._create_variable_penalties

    def spy_create_penalties(problem):
        problems.append(problem)
        return create_penalties(problem)

    driver._create_variable_penalties = spy_create_penalties
    driver.execute(problem, settings=create_settings(relax_integer_variables=True))
    assert problems == [problem]
    assert problems[0].design_space.variables["x"].type == "integer"


@pytest.mark.parametrize(("driver_class", "relax_integer_variables"), integer_drivers)
def test_continuation_from_relaxed_outer_iterates(
    driver_class, relax_integer_variables, recorder
) -> None:
    r"""Check that a sub-problem starts from the relaxed previous outer iterate.

    The integer variable is relaxed in the sub-problems,
    and the outer iterates are not projected onto the integers,
    otherwise each sub-problem would start at an integer,
    where $\sin^2(\pi x)$ and its gradient are zero.
    """
    problem = create_integer_problem()
    driver_class().execute(
        problem,
        settings=create_settings(relax_integer_variables=relax_integer_variables),
    )
    sub_problems = recorder.sub_problems
    # The first sub-problem is unpenalized, so its solution is not an integer.
    assert_allclose(sub_problems[0].solution.x_opt, 3.4, atol=1e-6)
    for previous, current in itertools.pairwise(sub_problems):
        assert_allclose(current.database.get_x_vect(1), previous.solution.x_opt)


@pytest.mark.parametrize(
    "differentiation_method",
    ["finite_differences", "centered_differences", "complex_step"],
)
def test_relaxed_integer_variable_with_approximated_jacobian(
    differentiation_method,
) -> None:
    r"""Check an integer variable relaxed by the sub-driver, without Jacobian.

    The perturbations of the integer variable must not be rounded,
    otherwise its approximated derivatives are zero
    and the outer iterate stays at the starting point.
    The sub-problem $k$ minimizes $(x - 3.4)^2 + \mu_k \sin^2(\pi x)$.
    """
    problem = create_integer_problem(with_jacobian=False)
    problem.differentiation_method = differentiation_method
    result = PenaltyOptimizationForTest().execute(
        problem,
        settings=create_settings(
            strategy_settings=JoinesHouckAdditivePenalty_Settings(tolerance=1e-6),
            sub_algorithm_settings=SLSQP_Settings(max_iter=100),
            max_iter=10,
            relax_integer_variables=True,
        ),
    )
    assert_allclose(result.x_opt, 3.0, atol=1e-2)


def create_power2() -> Power2:
    r"""Create Power2 without its equality constraint, with an integrality penalty.

    The penalty $\sum_i \sin^2(\pi x_i)$ is zero at the integer points.

    Returns:
        The problem.
    """
    problem = Power2(initial_value=0.5)
    problem.constraints = [c for c in problem.constraints if c.name != "eq"]

    add_penalty(
        problem,
        "integrality",
        lambda x: (sin(pi * x) ** 2).sum(keepdims=True),
        lambda x: (2 * pi * sin(pi * x) * cos(pi * x))[None, :],
    )
    return problem


def test_power2_without_equality(caplog) -> None:
    """Check that the integrality penalty drives Power2 to the point (1, 1, 0).

    The variables are float ones,
    so the solution is the best feasible point of the database,
    the unpenalized solution,
    while the last outer iterate is the integer point.
    """
    problem = create_power2()
    result = PenaltyOptimizationForTest().execute(
        problem,
        settings=create_settings(
            ("integrality",),
            strategy_settings=JoinesHouckAdditivePenalty_Settings(tolerance=1e-3),
            sub_algorithm_settings=SLSQP_Settings(max_iter=100),
            max_iter=20,
        ),
    )
    assert result.is_feasible
    assert_allclose(result.x_opt, problem.optimum.design)
    assert_allclose(get_last_outer_iterate(problem), [1.0, 1.0, 0.0], atol=2e-2)
    assert result.message == "Every penalty strategy has converged."
    assert not_converged_message not in caplog.messages


def test_missing_starting_value() -> None:
    """Check the starting point of an integer variable without value.

    It is the center of the relaxed domain projected onto the declared domain,
    so that the database of the problem holds points of this domain only
    and can be exported with integer values.
    """
    design_space = DesignSpace()
    design_space.add_integer_variable("x", lower_bound=0, upper_bound=3)
    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(
        lambda x: (x - 1.5) ** 2, name="f", jac=lambda x: 2 * (x - 1.5)
    )
    add_penalty(
        problem,
        "P",
        lambda x: sin(pi * x) ** 2,
        lambda x: 2 * pi * sin(pi * x) * cos(pi * x),
    )
    result = IntegerPenaltyOptimizationForTest().execute(
        problem,
        settings=create_settings(
            strategy_settings=JoinesHouckAdditivePenalty_Settings(tolerance=1e-6)
        ),
    )
    assert result.x_opt[0] in (1.0, 2.0)
    for x in problem.database.get_x_vect_history():
        assert x[0] == round(x[0])

    dataset = problem.to_dataset()
    assert dataset.get_view(variable_names="x").to_numpy().dtype.kind == "i"
