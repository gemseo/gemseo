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
"""Tests of the re-optimization of the real variables at the end of a run."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from numpy import array
from numpy import array_equal
from numpy import nan
from numpy import pi
from numpy import sin
from numpy.testing import assert_allclose

from gemseo.core.algorithm import base_driver_library
from gemseo.core.function.array_function import ArrayFunction
from gemseo.optimization import JoinesHouckAdditivePenalty_Settings
from gemseo.optimization import OptimizationProblem
from gemseo.optimization.factory import optimization_library_factory
from gemseo.optimization.result import OptimizationResult
from gemseo.space import DesignSpace

from .helper import PenaltyOptimizationForTest
from .helper import create_integer_problem
from .helper import create_problem
from .helper import create_settings
from .helper import get_last_outer_iterate

if TYPE_CHECKING:
    from collections.abc import MutableSequence

    from gemseo.util.typing import NumberArray


def create_mixed_problem(
    calls: MutableSequence[tuple[str, NumberArray]] | None = None,
) -> OptimizationProblem:
    r"""Create a problem whose rounded solution breaks a constraint.

    The objective $x^2 + 2.2 n$, with $x \in [0, 3]$ real
    and $n \in \{0, \dots, 5\}$ integer,
    is minimized under the constraint $x + n \geq 2.5$,
    active at the solution $(x, n) = (1.5, 1)$;
    the objective is NaN for $x > 2.9$,
    a value the run does not reach.
    The penalty $\sin^2(\pi n)$ leaves $n$ slightly above 1
    and $x$ slightly below 1.5,
    so that rounding $n$ breaks the constraint.

    Args:
        calls: The sequence receiving the name of the function and the point
            at each call of the objective and of the constraint, if any.

    Returns:
        The problem.
    """
    if calls is None:
        calls = []

    design_space = DesignSpace()
    design_space.add_real_variable("x", lower_bound=0.0, upper_bound=3.0, value=0.0)
    design_space.add_integer_variable("n", lower_bound=0, upper_bound=5, value=0)
    problem = OptimizationProblem(design_space)

    def compute_objective(x):
        calls.append(("f", x.real.copy()))
        return array([nan if x[0] > 2.9 else x[0] ** 2 + 2.2 * x[1]])

    def compute_constraint(x):
        calls.append(("g", x.real.copy()))
        return array([2.5 - x[0] - x[1]])

    problem.objective = ArrayFunction(
        compute_objective,
        name="f",
        jac=lambda x: array([[2 * x[0], 2.2]]),
    )
    problem.add_constraint(
        ArrayFunction(
            compute_constraint,
            name="g",
            jac=lambda x: array([[-1.0, -1.0]]),
        ),
        constraint_type=ArrayFunction.ConstraintType.INEQ,
    )
    problem.add_observable(
        ArrayFunction(
            lambda x: array([sin(pi * x[1]) ** 2]),
            name="P",
            jac=lambda x: array([[0.0, pi * sin(2 * pi * x[1])]]),
        )
    )
    return problem


def create_mixed_settings(**settings):
    """Create the settings of the driver for the mixed problem.

    Args:
        **settings: The other settings of the driver.

    Returns:
        The settings of the driver.
    """
    return create_settings(
        strategy_settings=JoinesHouckAdditivePenalty_Settings(tolerance=1e-4),
        relax_integer_variables=True,
        **settings,
    )


@pytest.mark.parametrize(
    ("reoptimize", "x_opt", "is_feasible", "n_sub_problems", "last_variables"),
    [
        (False, [1.49748281, 1.0], False, 5, {"x", "n"}),
        (True, [1.5, 1.0], True, 6, {"x"}),
    ],
    ids=["without", "with"],
)
def test_reoptimization(
    reoptimize, x_opt, is_feasible, n_sub_problems, last_variables, recorder
):
    """Check that the re-optimization makes the rounded solution feasible.

    The last sub-problem is solved with respect to the real variable only,
    from the last projected outer iterate,
    and its solution is the last outer iterate, an iteration.
    """
    problem = create_mixed_problem()
    result = PenaltyOptimizationForTest().execute(
        problem,
        settings=create_mixed_settings(reoptimize_continuous_variables=reoptimize),
    )
    assert result.message == "Every penalty strategy has converged."
    assert_allclose(result.x_opt, x_opt, atol=1e-6)
    assert_allclose(get_last_outer_iterate(problem), x_opt, atol=1e-6)
    assert result.is_feasible is is_feasible
    assert len(recorder.sub_problems) == n_sub_problems
    assert problem.evaluation_counter.current == n_sub_problems
    assert problem.evaluation_counter.maximum == n_sub_problems
    assert len(problem.database) == n_sub_problems + 1
    assert recorder.sub_problems[-1].design_space.variables.keys() == last_variables


@pytest.mark.parametrize(
    ("create", "settings"),
    [(create_integer_problem, {"relax_integer_variables": True}), (create_problem, {})],
    ids=["no_real_variable", "unchanged_projection"],
)
def test_reoptimization_skipped(create, settings, recorder):
    """Check that the re-optimization is skipped when it cannot change anything.

    Without real variable, there is nothing to re-optimize.
    Without integer or discrete variable,
    the projection leaves the last outer iterate unchanged.
    """
    problem = create()
    PenaltyOptimizationForTest().execute(
        problem,
        settings=create_settings(
            strategy_settings=JoinesHouckAdditivePenalty_Settings(tolerance=1e-4),
            reoptimize_continuous_variables=True,
            **settings,
        ),
    )
    assert all(
        sub_problem.design_space.dimension == problem.design_space.dimension
        for sub_problem in recorder.sub_problems
    )


@pytest.mark.parametrize(
    ("create", "max_time", "warned", "n_sub_problems"),
    [
        (create_mixed_problem, 0.0, False, 2),
        (create_mixed_problem, 5.0, True, 1),
        (create_integer_problem, 5.0, False, 1),
    ],
    ids=["time_left", "time_out", "no_real_variable"],
)
def test_reoptimization_and_max_time(
    create, max_time, warned, n_sub_problems, monkeypatch, recorder, caplog
):
    """Check that the re-optimization is skipped when the time ran out.

    The time runs out during the single sub-problem of the continuation,
    after which no criterion is checked
    since it is the last one allowed;
    the criterion on the time is checked before the re-optimization,
    which is then skipped with a warning,
    the run keeping the message of the continuation.
    Without real variable, there is nothing to re-optimize,
    so that no warning is logged.
    The clock moves forward by 10 seconds at each sub-problem.
    """
    clock = [0.0]
    monkeypatch.setattr(base_driver_library, "time", lambda: clock[0])
    execute = optimization_library_factory.execute

    def execute_in_10_seconds(problem, settings):
        clock[0] += 10.0
        return execute(problem, settings)

    monkeypatch.setattr(optimization_library_factory, "execute", execute_in_10_seconds)
    problem = create()
    result = PenaltyOptimizationForTest().execute(
        problem,
        settings=create_mixed_settings(
            reoptimize_continuous_variables=True, max_iter=1, max_time=max_time
        ),
    )
    assert result.message == "The maximum number of outer iterations is reached."
    assert (
        "PenaltyOptimizationForTest does not re-optimize the real variables "
        "since the maximum time of 5.0 seconds is reached." in caplog.messages
    ) is warned
    assert len(recorder.sub_problems) == n_sub_problems
    assert problem.evaluation_counter.current == n_sub_problems
    assert len(problem.database) == n_sub_problems + 1


@pytest.mark.usefixtures("sub_driver_without_solution")
def test_reoptimization_skipped_after_an_early_stop(recorder):
    """Check that the re-optimization is skipped after an early stop.

    Here, the first sub-problem has no solution.
    """
    problem = create_mixed_problem()
    result = PenaltyOptimizationForTest().execute(
        problem, settings=create_mixed_settings(reoptimize_continuous_variables=True)
    )
    assert result.message == "The sub-driver found no solution of the sub-problem 1."
    assert len(recorder.sub_problems) == 1


@pytest.mark.parametrize(
    ("sub_result", "message", "warned", "maximum"),
    [
        (
            OptimizationResult(
                message="Found a NaN in the output data of the function f.",
                x_opt=array([1.5]),
            ),
            "Found a NaN in the output data of the function f.",
            False,
            5,
        ),
        (OptimizationResult(), "Every penalty strategy has converged.", True, 5),
        (
            OptimizationResult(x_opt=array([3.0])),
            (
                "Found a NaN in the output data of the function f "
                "evaluated at the input array [3. 1.].GEMSEO stopped the driver."
            ),
            False,
            6,
        ),
    ],
    ids=["nan_in_sub_driver", "no_solution", "nan_at_solution"],
)
def test_reoptimization_failure(
    sub_result, message, warned, maximum, monkeypatch, caplog
):
    """Check a re-optimization stopped by a NaN, without solution or at a NaN.

    A NaN stops the run, as during the continuation;
    a re-optimization without solution records nothing and logs a warning.
    In every case,
    the iterations are the 5 outer iterates of the continuation,
    which used all the iterations.
    The maximum of the evaluation counter is raised by one
    only when the re-optimized outer iterate is recorded,
    even if it holds a NaN.
    The result of the sub-driver solving the re-optimization is replaced
    by one stopped by a NaN, without solution or at a point where the objective is NaN.
    """
    execute = optimization_library_factory.execute

    def execute_reoptimization(problem, settings):
        result = execute(problem, settings)
        if problem.design_space.variables.keys() == {"x"}:
            return sub_result

        return result

    monkeypatch.setattr(optimization_library_factory, "execute", execute_reoptimization)
    problem = create_mixed_problem()
    result = PenaltyOptimizationForTest().execute(
        problem, settings=create_mixed_settings(reoptimize_continuous_variables=True)
    )
    assert result.message == message
    assert (
        "The sub-driver found no solution of the re-optimization of the real variables."
        in caplog.messages
    ) is warned
    assert problem.evaluation_counter.current == 5
    assert problem.evaluation_counter.maximum == maximum


@pytest.mark.parametrize(
    "normalize_design_space", [True, False], ids=["normalized", "not_normalized"]
)
@pytest.mark.parametrize(
    "differentiation_method",
    [
        OptimizationProblem.DifferentiationMethod.FINITE_DIFFERENCES,
        OptimizationProblem.DifferentiationMethod.COMPLEX_STEP,
    ],
)
def test_reoptimization_with_approximated_jacobian(
    differentiation_method, normalize_design_space, monkeypatch
):
    """Check that the re-optimization differentiates over the real variables only.

    The objective has no Jacobian,
    and the integer variable, fixed at 1 during the re-optimization,
    is not perturbed by the approximation of the Jacobian.
    """
    is_reoptimization = False
    reoptimization_points = []

    def compute_objective(x):
        if is_reoptimization:
            reoptimization_points.append(x.copy())

        return array([x[0] ** 2 + 2.2 * x[1]])

    execute = optimization_library_factory.execute

    def execute_reoptimization(problem, settings):
        nonlocal is_reoptimization
        is_reoptimization = problem.design_space.variables.keys() == {"x"}
        return execute(problem, settings)

    monkeypatch.setattr(optimization_library_factory, "execute", execute_reoptimization)
    problem = create_mixed_problem()
    problem.differentiation_method = differentiation_method
    problem.objective = ArrayFunction(compute_objective, name="f")
    result = PenaltyOptimizationForTest().execute(
        problem,
        settings=create_mixed_settings(
            reoptimize_continuous_variables=True,
            sub_settings={"normalize_design_space": normalize_design_space},
        ),
    )
    assert_allclose(result.x_opt, [1.5, 1.0], atol=1e-6)
    assert result.is_feasible
    assert reoptimization_points
    assert all(point[1] == 1.0 for point in reoptimization_points)


def test_reoptimization_without_database(recorder):
    """Check the re-optimization without database."""
    problem = create_mixed_problem()
    PenaltyOptimizationForTest().execute(
        problem,
        settings=create_mixed_settings(
            reoptimize_continuous_variables=True, use_database=False
        ),
    )
    assert recorder.sub_problems[-1].design_space.variables.keys() == {"x"}
    assert not problem.database


def assert_functions_last_called_at(calls, x) -> None:
    """Check that the objective and the constraint were last called at a point.

    Args:
        calls: The names of the functions and the points of their calls.
        x: The point.
    """
    for name in ("f", "g"):
        assert_allclose([point for n, point in calls if n == name][-1], x)


def evaluate_another_point(
    problem: OptimizationProblem, result: OptimizationResult
) -> OptimizationResult:
    """Evaluate the objective and the constraint at a point other than the solution.

    Args:
        problem: The problem to be solved.
        result: The result of the re-optimization.

    Returns:
        The result of the re-optimization.
    """
    for function in (problem.objective.original, *problem.constraints.get_originals()):
        function.evaluate(array([0.3, 1.0]))

    return result


def remove_solution(
    problem: OptimizationProblem, result: OptimizationResult
) -> OptimizationResult:
    """Return a result without solution.

    Args:
        problem: The problem to be solved.
        result: The result of the re-optimization.

    Returns:
        A result without solution.
    """
    return OptimizationResult()


@pytest.mark.parametrize(
    ("stub_reoptimization", "x_opt"),
    [(evaluate_another_point, [1.5, 1.0]), (remove_solution, [1.49748281, 1.0])],
    ids=["other_point_evaluated_last", "no_solution"],
)
@pytest.mark.parametrize(
    "differentiation_method",
    [
        OptimizationProblem.DifferentiationMethod.USER,
        OptimizationProblem.DifferentiationMethod.FINITE_DIFFERENCES,
    ],
)
def test_reoptimization_and_last_evaluated_point(
    stub_reoptimization, x_opt, differentiation_method, monkeypatch
):
    """Check that the functions are last evaluated at the solution.

    The re-optimization records the objective and the constraints at its solution
    without the penalties,
    so that the disciplines must still be evaluated at this point
    rather than at the point where the sub-driver left them,
    here a point it evaluates last on purpose.
    Without solution of the re-optimization,
    the disciplines hold the data of the last point its sub-driver tried
    and the solution is the last projected outer iterate of the continuation.
    """
    calls = []
    problem = create_mixed_problem(calls)
    problem.differentiation_method = differentiation_method
    execute = optimization_library_factory.execute

    def execute_reoptimization(sub_problem, settings):
        result = execute(sub_problem, settings)
        if sub_problem.design_space.variables.keys() == {"x"}:
            return stub_reoptimization(problem, result)

        return result

    monkeypatch.setattr(optimization_library_factory, "execute", execute_reoptimization)
    result = PenaltyOptimizationForTest().execute(
        problem, settings=create_mixed_settings(reoptimize_continuous_variables=True)
    )
    assert_allclose(result.x_opt, x_opt, atol=1e-6)
    assert_functions_last_called_at(calls, result.x_opt)


def test_recording_of_an_outer_iterate_and_constraint_calls(monkeypatch):
    """Check that a constraint is called once at an outer iterate missing it.

    The sub-driver solves the sub-problem
    but returns an admissible point it did not evaluate,
    so that the database of the driver holds there
    the objective and the penalty computed for the continuation,
    but not the constraint,
    when this outer iterate is recorded.
    """
    x_opt = array([1.5, 1.0])
    execute = optimization_library_factory.execute

    def execute_and_return_another_point(problem, settings):
        execute(problem, settings)
        return OptimizationResult(x_opt=x_opt)

    monkeypatch.setattr(
        optimization_library_factory, "execute", execute_and_return_another_point
    )
    calls = []
    problem = create_mixed_problem(calls)
    PenaltyOptimizationForTest().execute(problem, settings=create_mixed_settings())
    assert [n for n, point in calls if n == "g" and array_equal(point, x_opt)] == ["g"]


@pytest.mark.parametrize(
    ("max_iter", "maximum"), [(5, 6), (10, 10)], ids=["all_iterations", "early_stop"]
)
@pytest.mark.parametrize("enable_progress_bar", [True, False], ids=["bar", "no_bar"])
def test_reoptimization_and_progress_bar(
    enable_progress_bar, max_iter, maximum, caplog
):
    """Check that the progress bar shows the re-optimized outer iterate.

    The continuation solves 5 sub-problems.
    When they are all the `max_iter` ones,
    the re-optimized outer iterate is the iteration `max_iter + 1`,
    which raises the maximum of the evaluation counter by one;
    otherwise,
    this maximum stays `max_iter`.
    """
    problem = create_mixed_problem()
    PenaltyOptimizationForTest().execute(
        problem,
        settings=create_mixed_settings(
            reoptimize_continuous_variables=True,
            enable_progress_bar=enable_progress_bar,
            max_iter=max_iter,
        ),
    )
    assert any(f"| 6/{maximum} [" in message for message in caplog.messages) is (
        enable_progress_bar
    )
    assert problem.evaluation_counter.current == 6
    assert problem.evaluation_counter.maximum == maximum
