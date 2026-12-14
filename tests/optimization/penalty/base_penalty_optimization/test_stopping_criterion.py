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
"""Tests of the stopping criteria and the iterations."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from numpy import array
from numpy.testing import assert_allclose

from gemseo.core.function.array_function import ArrayFunction
from gemseo.optimization import JoinesHouckAdditivePenalty_Settings
from gemseo.optimization import NELDER_MEAD_Settings
from gemseo.optimization import OptimizationProblem
from gemseo.optimization import StaticAdditivePenalty_Settings
from gemseo.space import DesignSpace

from .helper import PenaltyOptimizationForTest
from .helper import add_penalty
from .helper import compute_objective
from .helper import compute_objective_jacobian
from .helper import compute_penalty
from .helper import compute_penalty_jacobian
from .helper import create_design_space
from .helper import create_problem
from .helper import create_settings
from .helper import get_last_outer_iterate
from .helper import max_iter
from .helper import not_converged_message
from .helper import not_converged_unchanged_message

if TYPE_CHECKING:
    from gemseo.optimization.result import OptimizationResult
    from gemseo.util.typing import NumberArray


@pytest.mark.parametrize(
    ("settings", "x_0", "xtol_abs", "n_sub_problems", "message"),
    [
        pytest.param(
            {"strategy_settings": JoinesHouckAdditivePenalty_Settings(tolerance=0.05)},
            1.5,
            0.0,
            3,
            "Every penalty strategy has converged.",
            id="convergence",
        ),
        pytest.param(
            {"strategy_settings": JoinesHouckAdditivePenalty_Settings(tolerance=0.05)},
            1.0,
            0.0,
            3,
            "Every penalty strategy has converged.",
            id="start_at_the_unpenalized_solution",
        ),
        pytest.param(
            {},
            1.5,
            1.0,
            2,
            "The outer iterate no longer changes.",
            id="stagnation_within_xtol_abs",
        ),
        pytest.param(
            {"penalties": ("Z",)},
            1.5,
            0.0,
            2,
            "The outer iterate no longer changes.",
            id="unchanged_outer_iterate",
        ),
        pytest.param(
            {"penalties": ("Z",)},
            1.5,
            None,
            max_iter,
            "The maximum number of outer iterations is reached.",
            id="unchanged_outer_iterate_without_xtol_abs",
        ),
        pytest.param(
            {"penalties": ()},
            1.5,
            0.0,
            1,
            "Every penalty strategy has converged.",
            id="no_penalty",
        ),
        pytest.param(
            {"strategy_settings": StaticAdditivePenalty_Settings()},
            1.5,
            0.0,
            1,
            "Every penalty strategy has converged.",
            id="static",
        ),
        pytest.param(
            {
                "penalties": ("R", "P"),
                "strategy_settings": StaticAdditivePenalty_Settings(),
                "variable_strategy_settings": {
                    "P": JoinesHouckAdditivePenalty_Settings(tolerance=0.05)
                },
            },
            1.5,
            0.0,
            3,
            "Every penalty strategy has converged.",
            id="static_and_dynamic",
        ),
    ],
)
def test_stopping_criteria(
    settings, x_0, xtol_abs, n_sub_problems, message, recorder
) -> None:
    r"""Check the number of sub-problems and the message of each stopping criterion.

    With $\mu_k = (k-1)^2$, the sub-problem $k$ has the solution $1/(1+\mu_k)$,
    so $P = x^2 \le 0.05$ first holds for $k=3$,
    whatever the starting point,
    and the outer iterate moves by $0.5$ from the first sub-problem to the second.
    The penalty $Z$ is zero, so the outer iterate does not move after the first one,
    which stops the run,
    unless `xtol_abs` is `None`.
    The first outer iterate is not compared with the starting point,
    since the first sub-problem is unpenalized.
    The penalty $R = 10^{-3} x^2$ of a static strategy,
    converged from the start,
    shifts the solutions slightly,
    so that the run stops when the dynamic strategy of $P$,
    named in `variable_strategy_settings`,
    has converged too.
    """
    problem = create_problem()
    problem.design_space.set_current_value(array([x_0]))
    add_penalty(problem, "Z", lambda x: 0 * x, lambda x: 0 * x)
    add_penalty(problem, "R", lambda x: 1e-3 * x**2, lambda x: 2e-3 * x)
    result = PenaltyOptimizationForTest().execute(
        problem, settings=create_settings(xtol_abs=xtol_abs, **settings)
    )
    assert len(recorder.sub_problems) == n_sub_problems
    assert result.message == message


def test_stagnation_component_wise(recorder) -> None:
    r"""Check that a large component does not hide the changes of a small one.

    The objective $(x_0 - 10^4)^2 + (x_1 - 0.02)^2$ penalized by $x_1^2$
    leaves $x_0$ at $10^4$ and moves $x_1$ to $0.02/(1+\mu_k)$,
    i.e. by $0.01$ from the first sub-problem to the second,
    less than $2 \cdot 10^{-6}$ times the norm of the outer iterate.
    """
    design_space = DesignSpace()
    design_space.add_variable(
        "x", size=2, lower_bound=[0.0, 0.0], upper_bound=[2e4, 0.1], value=[1e4, 0.05]
    )
    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(
        lambda x: ((x - array([1e4, 0.02])) ** 2).sum(keepdims=True),
        name="f",
        jac=lambda x: 2 * (x - array([1e4, 0.02]))[None, :],
    )
    add_penalty(
        problem,
        "P",
        lambda x: x[1:] ** 2,
        lambda x: array([[0.0, 2 * x[1]]]),
    )
    result = PenaltyOptimizationForTest().execute(
        problem, settings=create_settings(xtol_rel=2e-6)
    )
    assert len(recorder.sub_problems) == max_iter
    assert result.message == "The maximum number of outer iterations is reached."


def test_max_time(monkeypatch, recorder) -> None:
    """Check that max_time is checked between two sub-problems.

    The functions are still evaluated last at the solution.
    The clock is faked, each evaluation of the penalty lasting 0.01 second.
    """
    clock = [0.0]
    monkeypatch.setattr(
        "gemseo.core.algorithm.base_driver_library.time", lambda: clock[0]
    )
    problem = OptimizationProblem(create_design_space())
    inputs = []

    def compute_recorded_objective(x: NumberArray) -> NumberArray:
        inputs.append(x.copy())
        return compute_objective(x)

    def compute_timed_penalty(x: NumberArray) -> NumberArray:
        clock[0] += 0.01
        return compute_penalty(x)

    problem.objective = ArrayFunction(
        compute_recorded_objective, name="f", jac=compute_objective_jacobian
    )
    add_penalty(problem, "S", compute_timed_penalty, compute_penalty_jacobian)
    # The sub-driver stops after few evaluations,
    # so the last point it evaluates is not its solution.
    result = PenaltyOptimizationForTest().execute(
        problem,
        settings=create_settings(
            ("S",),
            sub_algorithm_settings=NELDER_MEAD_Settings(max_iter=9),
            max_time=0.05,
        ),
    )
    assert len(recorder.sub_problems) == 1
    assert result.message.startswith("Maximum time reached")
    assert_allclose(inputs[-1], result.x_opt)


def run_after_previous_iterations(
    n_previous_iterations: int,
) -> OptimizationResult:
    """Run the driver without reset of the iteration counters.

    Args:
        n_previous_iterations: The number of iterations of a previous run.

    Returns:
        The result of the run.
    """
    problem = create_problem()
    problem.evaluation_counter.current = n_previous_iterations
    settings = create_settings(reset_iteration_counters=False, xtol_abs=0.0)
    result = PenaltyOptimizationForTest().execute(problem, settings=settings)
    assert problem.evaluation_counter.current == max_iter
    return result


@pytest.mark.parametrize(
    ("n_previous_iterations", "n_sub_problems"), [(0, max_iter), (2, 3), (5, 0)]
)
def test_iterations_of_a_previous_run(
    n_previous_iterations, n_sub_problems, recorder
) -> None:
    """Check that each outer iterate is counted as an iteration.

    Without reset of the iteration counters,
    the iterations of a previous run count towards max_iter.
    """
    run_after_previous_iterations(n_previous_iterations)
    assert len(recorder.sub_problems) == n_sub_problems


@pytest.mark.parametrize("n_previous_iterations", [0, 2])
def test_progress_bar_after_a_previous_run(n_previous_iterations, caplog) -> None:
    """Check that the progress bar ends at max_iter when a sub-problem is solved."""
    run_after_previous_iterations(n_previous_iterations)
    assert any(f"| {max_iter}/{max_iter} [" in m for m in caplog.messages)


@pytest.mark.parametrize("n_previous_iterations", [2, 5])
def test_message_after_a_previous_run(n_previous_iterations) -> None:
    """Check the message of a run stopped by the iterations of a previous run."""
    result = run_after_previous_iterations(n_previous_iterations)
    assert result.message == (
        "Maximum number of iterations reached. GEMSEO stopped the driver."
    )


def test_criteria_of_the_optimizers_not_checked(recorder) -> None:
    """Check that the criteria on the objective and on the design do not apply.

    They would stop the run at the second outer iterate.
    """
    problem = create_problem()
    settings = create_settings(ftol_abs=1e10, ftol_rel=1e10, xtol_abs=0.0, xtol_rel=0.0)
    PenaltyOptimizationForTest().execute(problem, settings=settings)
    assert len(recorder.sub_problems) == max_iter


def test_evaluation_counter_without_progress_bar(recorder) -> None:
    """Check that the outer iterates are counted without progress bar."""
    problem = create_problem()
    PenaltyOptimizationForTest().execute(
        problem,
        settings=create_settings(enable_progress_bar=False),
    )
    assert problem.evaluation_counter.current == len(recorder.sub_problems)


@pytest.mark.usefixtures("sub_driver_without_solution")
def test_sub_driver_without_solution() -> None:
    """Check that a sub-driver returning no point stops the run."""
    problem = create_problem()
    result = PenaltyOptimizationForTest().execute(problem, settings=create_settings())
    assert result.message == "The sub-driver found no solution of the sub-problem 1."
    assert problem.evaluation_counter.current == 0


def test_solution_without_integer_variable(caplog) -> None:
    """Check that the solution is the best feasible point of the database.

    The database of the problem holds the outer iterates projected onto the domain
    the user declared;
    without integer nor discrete variable,
    the projection is the identity
    and the best feasible point is the unpenalized solution x = 1.
    """
    problem = create_problem()
    result = PenaltyOptimizationForTest().execute(problem, settings=create_settings())
    assert_allclose(result.x_opt, 1.0, atol=1e-6)
    assert_allclose(result.x_opt, problem.optimum.design)
    assert result.optimum_index == 1
    # The dynamic strategy has no tolerance,
    # so it is not expected to converge.
    assert not_converged_message not in caplog.messages


@pytest.mark.parametrize(
    ("penalty", "tolerance", "last_outer_iterate", "warnings"),
    [
        ("P", 1e-12, 1 / 17, {not_converged_message}),
        ("P", 0.05, 0.2, set()),
        ("C", 1e-3, 1.0, {not_converged_unchanged_message}),
    ],
    ids=["not_converged", "converged", "unchanged"],
)
def test_warning_of_strategies_not_converged(
    penalty, tolerance, last_outer_iterate, warnings, caplog
) -> None:
    r"""Check the warning when a penalty misses the tolerance of its strategy.

    The penalty $P = x^2$ at the last outer iterate $1/(1+\mu_k)$,
    with $\mu_k = (k-1)^2$,
    misses the tolerance $10^{-12}$ after the last outer iteration $k=5$
    and meets the tolerance $0.05$ from the outer iteration $k=3$.
    The constant penalty $C = 1$ does not move the solution $x = 1$
    of the sub-problems,
    so that the run stops at the second outer iterate,
    which no longer changes,
    while $C$ misses the tolerance of its strategy,
    which the warning then says.
    """
    problem = create_problem()
    add_penalty(problem, "C", lambda x: 0 * x + 1, lambda x: 0 * x)
    PenaltyOptimizationForTest().execute(
        problem,
        settings=create_settings(
            (penalty,),
            strategy_settings=JoinesHouckAdditivePenalty_Settings(tolerance=tolerance),
        ),
    )
    assert_allclose(get_last_outer_iterate(problem), last_outer_iterate, atol=1e-6)
    assert {
        not_converged_message,
        not_converged_unchanged_message,
    }.intersection(caplog.messages) == warnings
