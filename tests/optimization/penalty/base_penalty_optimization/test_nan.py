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
"""Tests of the NaN met by a penalty driver or its sub-driver."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from numpy import array
from numpy import nan
from numpy import where
from numpy.testing import assert_allclose

from gemseo.core.function.array_function import ArrayFunction
from gemseo.doe import CustomDOE_Settings
from gemseo.optimization import DIFFERENTIAL_EVOLUTION_Settings
from gemseo.optimization import MultiStart_Settings
from gemseo.optimization import OptimizationProblem
from gemseo.optimization import SLSQP_Settings
from gemseo.optimization.penalty.strategy.settings.static_additive import (
    StaticAdditivePenalty_Settings,
)
from gemseo.optimization.scipy_local.scipy_local import ScipyOpt

from .helper import PenaltyOptimizationForTest
from .helper import add_penalty
from .helper import compute_objective
from .helper import compute_objective_jacobian
from .helper import compute_penalty
from .helper import compute_penalty_jacobian
from .helper import create_design_space
from .helper import create_integer_problem
from .helper import create_problem
from .helper import create_settings
from .helper import get_last_outer_iterate

if TYPE_CHECKING:
    from collections.abc import Callable

    from gemseo.util.typing import NumberArray


def test_nan_at_a_projected_outer_iterate() -> None:
    """Check that a NaN at a projected outer iterate stops the run.

    The sub-drivers never evaluate the integer point 3,
    where the objective is NaN;
    the solution is the best feasible point of the database.
    """
    problem = create_integer_problem()
    problem.objective = ArrayFunction(
        lambda x: where(x == 3.0, nan, (x - 3.4) ** 2),
        name="f",
        jac=lambda x: 2 * (x - 3.4),
    )
    result = PenaltyOptimizationForTest().execute(
        problem, settings=create_settings(relax_integer_variables=True)
    )
    assert result.message == (
        "Found a NaN in the output data of the function f "
        "evaluated at the input array [3.].GEMSEO stopped the driver."
    )
    assert_allclose(result.x_opt, 1.0)
    assert problem.evaluation_counter.current == 0


def test_nan_without_database(recorder) -> None:
    """Check the last evaluation after a NaN without database.

    The functions are evaluated last at the last projected outer iterate,
    the objective being NaN at any new point of the second sub-problem.
    """
    objective_inputs = []
    seen_points = set()

    def compute_objective(x: NumberArray) -> NumberArray:
        objective_inputs.append(x.copy())
        point = tuple(x)
        if len(recorder.sub_problems) == 2 and point not in seen_points:
            return array([nan])

        seen_points.add(point)
        return (x - 3.4) ** 2

    problem = create_integer_problem()
    problem.objective = ArrayFunction(
        compute_objective, name="f", jac=lambda x: 2 * (x - 3.4)
    )
    result = PenaltyOptimizationForTest().execute(
        problem,
        settings=create_settings(relax_integer_variables=True, use_database=False),
    )
    assert result.message.startswith("Found a NaN in the output data")
    assert_allclose(recorder.sub_problems[0].solution.x_opt, 3.4, atol=1e-6)
    assert_allclose(objective_inputs[-1], 3.0)


def create_nan_problem(
    nan_name: str,
    is_nan: Callable[[NumberArray], bool],
    x_0: float,
    objective_inputs: list[NumberArray],
) -> OptimizationProblem:
    """Create a problem whose objective or penalty is NaN in a region.

    The objective is $(x-1)^2$ and the penalty is $x^2$.

    Args:
        nan_name: The name of the function NaN in the region, either "f" or "P".
        is_nan: Whether a point is in the region.
        x_0: The starting point.
        objective_inputs: The list to append the inputs of the objective to.

    Returns:
        The problem.
    """
    problem = OptimizationProblem(create_design_space(x_0))

    def add_nan(name: str, value: NumberArray, x: NumberArray) -> NumberArray:
        if name == "f":
            objective_inputs.append(x.copy())

        return array([nan]) if name == nan_name and is_nan(x) else value

    problem.objective = ArrayFunction(
        lambda x: add_nan("f", compute_objective(x), x),
        name="f",
        jac=compute_objective_jacobian,
    )
    add_penalty(
        problem,
        "P",
        lambda x: add_nan("P", compute_penalty(x), x),
        compute_penalty_jacobian,
    )
    return problem


@pytest.mark.parametrize("nan_name", ["f", "P"])
@pytest.mark.parametrize(
    ("is_nan", "x_0", "sub_settings"),
    [
        (lambda x: x[0] >= 0.8, -1.5, SLSQP_Settings(max_iter=50)),
        (lambda x: x[0] < 0, 1.5, DIFFERENTIAL_EVOLUTION_Settings(max_iter=200)),
    ],
    ids=["SLSQP", "DIFFERENTIAL_EVOLUTION"],
)
def test_nan_in_the_first_sub_problem(nan_name, is_nan, x_0, sub_settings) -> None:
    """Check that a NaN stopping the first sub-driver stops the run.

    The result is then the one of the base class, at the starting point,
    where the functions are evaluated last.
    """
    objective_inputs = []
    problem = create_nan_problem(nan_name, is_nan, x_0, objective_inputs)
    settings = create_settings(sub_algorithm_settings=sub_settings)
    result = PenaltyOptimizationForTest().execute(problem, settings=settings)
    assert result.message.startswith(
        f"Found a NaN in the output data of the function {nan_name} "
    )
    assert result.message.endswith("GEMSEO stopped the driver.")
    assert_allclose(result.x_opt, [x_0])
    assert_allclose(objective_inputs[-1], [x_0])
    assert problem.evaluation_counter.current == 0


def test_nan_in_a_later_sub_problem(recorder) -> None:
    """Check that a NaN stopping a later sub-driver stops the run.

    The result is the last outer iterate,
    where the functions are evaluated last.
    The objective is NaN at any new point
    once the database of the problem holds the starting point
    and the first outer iterate.
    """
    iterates = []
    seen_points = set()

    def is_nan(x: NumberArray) -> bool:
        point = tuple(x)
        if len(iterates) == 2 and point not in seen_points:
            return True
        seen_points.add(point)
        return False

    objective_inputs = []
    problem = create_nan_problem("f", is_nan, 1.5, objective_inputs)
    problem.database.add_new_iter_listener(iterates.append)
    result = PenaltyOptimizationForTest().execute(problem, settings=create_settings())
    assert result.message.startswith(
        "Found a NaN in the output data of the function f "
    )
    assert len(recorder.sub_problems) == 2
    x_1 = recorder.sub_problems[0].solution.x_opt
    assert_allclose(result.x_opt, x_1)
    assert_allclose(objective_inputs[-1], x_1)
    assert problem.evaluation_counter.current == 1


def compute_objective_nan_below_minus_one(x: NumberArray) -> NumberArray:
    """Compute $(x-1)^2$, NaN for $x < -1$.

    The function is defined at the module level to be sent to other processes.

    Args:
        x: The input value.

    Returns:
        The output value.
    """
    return where(x < -1, nan, (x - 1) ** 2)


@pytest.mark.parametrize(
    "objective",
    [compute_objective, compute_objective_nan_below_minus_one],
    ids=["without_nan", "with_nan"],
)
def test_parallel_sub_driver(objective, caplog) -> None:
    """Check a sub-driver evaluating the functions in other processes.

    The objective may be NaN at the second starting point of the multi-start
    sub-driver,
    which tolerates it, as when it runs alone,
    so the run does not stop.
    """
    problem = OptimizationProblem(create_design_space())
    problem.objective = ArrayFunction(
        objective, name="f", jac=compute_objective_jacobian
    )
    add_penalty(problem, "P", compute_penalty, compute_penalty_jacobian)
    sub_settings = MultiStart_Settings(
        max_iter=60,
        opt_algo_settings=SLSQP_Settings(),
        doe_algo_settings=CustomDOE_Settings(samples=array([[0.5], [-1.9]])),
        n_processes=2,
    )
    settings = create_settings(
        strategy_settings=StaticAdditivePenalty_Settings(coefficient=1.0),
        max_iter=1,
        sub_algorithm_settings=sub_settings,
    )
    result = PenaltyOptimizationForTest().execute(problem, settings=settings)
    assert result.message == "Every penalty strategy has converged."
    assert_allclose(get_last_outer_iterate(problem), [0.5], atol=1e-6)
    assert not any("the sub-optimization failed" in m for m in caplog.messages)


@pytest.mark.parametrize(
    ("samples", "skip_failed_starting_points"),
    [([[-0.5], [-1.9]], True), ([[0.5], [-1.9]], False)],
    ids=["every_starting_point_nan", "failed_starting_points_not_skipped"],
)
def test_multi_start_sub_driver_meeting_a_nan(
    samples, skip_failed_starting_points
) -> None:
    """Check a multi-start sub-driver whose sub-optimizations meet a NaN.

    It treats them as when it runs alone,
    without considering them failed,
    so the run does not raise.
    """
    problem = OptimizationProblem(create_design_space())
    problem.objective = ArrayFunction(
        lambda x: where(x < 0, nan, (x - 1) ** 2),
        name="f",
        jac=compute_objective_jacobian,
    )
    add_penalty(problem, "P", compute_penalty, compute_penalty_jacobian)
    sub_settings = MultiStart_Settings(
        max_iter=60,
        opt_algo_settings=SLSQP_Settings(),
        doe_algo_settings=CustomDOE_Settings(samples=array(samples)),
        skip_failed_starting_points=skip_failed_starting_points,
    )
    settings = create_settings(max_iter=2, sub_algorithm_settings=sub_settings)
    result = PenaltyOptimizationForTest().execute(problem, settings=settings)
    assert result.x_opt is not None


@pytest.mark.parametrize(
    ("store_jacobian", "function_name"), [(False, "[f+[0.0*P]]"), (True, "f")]
)
def test_nan_in_a_jacobian(store_jacobian, function_name) -> None:
    """Check that a NaN in a Jacobian stops the run.

    This holds even when no database stores the Jacobians;
    the message then names the objective of the sub-problem
    instead of the function of the problem.
    """
    problem = create_problem()
    problem.objective = ArrayFunction(
        compute_objective,
        name="f",
        jac=lambda x: array([[nan]]) if x[0] < 1.2 else 2 * (x - 1),
    )
    settings = create_settings(
        store_jacobian=store_jacobian, sub_settings={"store_jacobian": store_jacobian}
    )
    result = PenaltyOptimizationForTest().execute(problem, settings=settings)
    assert result.message.startswith(
        f"Found a NaN in the output data of the function {function_name} "
    )
    assert_allclose(result.x_opt, [1.5])


def test_nan_point_of_a_sub_driver(monkeypatch) -> None:
    """Check that a sub-driver stopped at a NaN point stops the run."""
    run = ScipyOpt._run

    def run_at_a_nan_point(self, problem):
        problem.objective.evaluate(array([nan]))
        return run(self, problem)

    monkeypatch.setattr(ScipyOpt, "_run", run_at_a_nan_point)
    problem = create_problem()
    result = PenaltyOptimizationForTest().execute(problem, settings=create_settings())
    assert result.message == (
        "Found a NaN in the input array [nan].GEMSEO stopped the driver."
    )
    assert problem.evaluation_counter.current == 0


def test_nan_at_the_starting_point() -> None:
    """Check the result when the objective is NaN at the starting point."""
    problem = OptimizationProblem(create_design_space())
    problem.objective = ArrayFunction(
        lambda x: x * float("nan"), name="f", jac=lambda x: array([[1.0]])
    )
    result = PenaltyOptimizationForTest().execute(problem, settings=create_settings(()))
    assert result.message.startswith("Found a NaN in the output data of the function f")


def test_stop_if_nan_false() -> None:
    """Check that a NaN does not stop the sub-driver when `stop_if_nan` is `False`."""
    problem = OptimizationProblem(create_design_space())
    problem.objective = ArrayFunction(
        lambda x: (x - 1) ** 2 if x[0] > -1.9 else x * float("nan"),
        name="f",
        jac=compute_objective_jacobian,
    )
    problem.stop_if_nan = False
    result = PenaltyOptimizationForTest().execute(problem, settings=create_settings(()))
    assert_allclose(result.x_opt, 1.0, atol=1e-6)
