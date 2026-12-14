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
"""Tests of the continuation, the sub-problems and the databases."""

from __future__ import annotations

import itertools
from collections import Counter

import pytest
from numpy import array
from numpy import array_equal
from numpy.testing import assert_allclose

from gemseo.core.function.array_function import ArrayFunction
from gemseo.optimization import NELDER_MEAD_Settings
from gemseo.optimization import OptimizationProblem
from gemseo.optimization.penalty.strategy.joines_houck_additive import (
    JoinesHouckAdditivePenalty,
)
from gemseo.optimization.penalty.strategy.settings.joines_houck_additive import (
    JoinesHouckAdditivePenalty_Settings,
)
from gemseo.optimization.penalty.strategy.settings.static_additive import (
    StaticAdditivePenalty_Settings,
)
from gemseo.optimization.scipy_local.scipy_local import ScipyOpt
from gemseo.space import DesignSpace

from .helper import PenaltyOptimizationForTest
from .helper import add_constraint
from .helper import add_penalty
from .helper import compute_objective
from .helper import compute_objective_jacobian
from .helper import compute_penalty
from .helper import compute_penalty_jacobian
from .helper import create_design_space
from .helper import create_problem
from .helper import create_settings
from .helper import get_last_outer_iterate
from .helper import get_points
from .helper import max_iter


@pytest.mark.parametrize("minimize", [True, False], ids=["minimize", "maximize"])
def test_continuation(minimize, recorder) -> None:
    r"""Check the solutions of the sub-problems, $1/(1+\mu_k)$, and the coefficients.

    The dynamic strategy has no tolerance, so the run stops on max_iter.
    """
    problem = create_problem(minimize=minimize)
    result = PenaltyOptimizationForTest().execute(problem, settings=create_settings())
    assert result.message == "The maximum number of outer iterations is reached."
    coefficients = [c["P"].item() for c in recorder.coefficient_history]
    assert coefficients == [0.0, 1.0, 4.0, 9.0, 16.0]
    assert_allclose(
        recorder.solutions, [1 / (1 + mu) for mu in coefficients], atol=1e-6
    )


def assert_extra_objective_calls(objective, recorder, result) -> None:
    """Check the extra calls of the objective, and remove them from its counter.

    The objective is called once more at each outer iterate,
    before it is recorded,
    and at the solution, at the end of the run,
    when it is not the last outer iterate,
    for the disciplines to hold their data.

    Args:
        objective: The objective counting its calls.
        recorder: The recorder of the run.
        result: The result of the run.
    """
    extra_calls = Counter(
        tuple(sub_problem.solution.x_opt.real) for sub_problem in recorder.sub_problems
    )
    if not array_equal(result.x_opt, recorder.sub_problems[-1].solution.x_opt.real):
        extra_calls[tuple(result.x_opt)] += 1

    for point, n_extra_calls in extra_calls.items():
        objective.calls[point] -= n_extra_calls

    assert set(objective.calls.values()) <= {1}


@pytest.mark.parametrize(
    "sub_settings",
    [{}, {"normalize_design_space": False}],
    ids=["normalized", "not_normalized"],
)
def test_no_double_call(sub_settings, recorder) -> None:
    """Check that the functions are called once per point over the whole sequence.

    The objective is called once more at each outer iterate and at the solution,
    for the disciplines to hold their data.
    The penalty, an observable of the problem in this test,
    is called by the problem at the starting point
    and once more by the driver,
    which does not take the penalties from the database of the problem.
    """
    problem = create_problem()
    objective = problem.objective
    penalty = problem.observables.get_from_name("P")
    x_0 = tuple(problem.design_space.get_current_value())
    result = PenaltyOptimizationForTest().execute(
        problem, settings=create_settings(sub_settings=sub_settings)
    )
    driver_points = get_points(recorder.database)
    assert_extra_objective_calls(objective, recorder, result)
    assert penalty.calls[x_0] == 2
    penalty.calls[x_0] -= 1
    for function in (objective, penalty):
        assert set(function.calls.values()) == {1}
        assert set(function.calls) == driver_points

    # Some points are visited by several sub-problems,
    # so the check above is not trivially satisfied.
    n_sub_points = sum(len(sub.database) for sub in recorder.sub_problems)
    assert n_sub_points > len(recorder.database)


def test_database_of_the_problem(recorder) -> None:
    """Check that the database of the problem holds the starting point and the outer
    iterates."""
    problem = create_problem()
    PenaltyOptimizationForTest().execute(problem, settings=create_settings())
    outer_iterates = {
        tuple(sub_problem.solution.x_opt) for sub_problem in recorder.sub_problems
    }
    assert get_points(problem.database) == outer_iterates | {(1.5,)}
    for x in problem.database:
        assert {"f", "P"} <= problem.database.get(x).keys()


def test_n_obj_call(enable_function_statistics, recorder) -> None:
    """Check that the number of objective calls sums the ones of the sub-problems."""
    problem = create_problem()
    result = PenaltyOptimizationForTest().execute(problem, settings=create_settings())
    assert result.n_obj_call == sum(
        sub_problem.objective.n_calls for sub_problem in recorder.sub_problems
    )
    assert result.n_obj_call > 0


def test_starting_point_of_sub_problems(recorder) -> None:
    """Check that a sub-problem starts from the previous outer iterate."""
    problem = create_problem()
    PenaltyOptimizationForTest().execute(problem, settings=create_settings())
    sub_problems = recorder.sub_problems
    assert_allclose(sub_problems[0].database.get_x_vect(1), array([1.5]))
    for previous, current in itertools.pairwise(sub_problems):
        assert_allclose(current.database.get_x_vect(1), previous.solution.x_opt)


def test_several_strategies_and_penalties(recorder) -> None:
    r"""Check three strategies, one of them handling two penalties.

    With $P = x^2$ and $Q = 0.5 x^2$ handled by the shared dynamic strategy
    with $\mu_k = (k-1)^2$,
    and the penalties named in `variable_strategy_settings`,
    $S = x^2$ by a dynamic strategy with $\nu_k = 0.5 (k-1)$
    and $R = 10^{-3} x^2$ by a static strategy with the coefficient 2,
    the sub-problem $k$ minimizes
    $(x-1)^2 + (1.5 \mu_k + \nu_k + 2 \cdot 10^{-3}) x^2$,
    so its solution is $1/(1 + 1.5 \mu_k + \nu_k + 2 \cdot 10^{-3})$.
    """
    problem = create_problem()
    add_penalty(problem, "Q", lambda x: 0.5 * x**2, lambda x: x)
    add_penalty(problem, "S", compute_penalty, compute_penalty_jacobian)
    add_penalty(problem, "R", lambda x: 1e-3 * x**2, lambda x: 2e-3 * x)
    PenaltyOptimizationForTest().execute(
        problem,
        settings=create_settings(
            ("P", "Q", "S", "R"),
            variable_strategy_settings={
                "S": JoinesHouckAdditivePenalty_Settings(C=0.5, alpha=1.0),
                "R": StaticAdditivePenalty_Settings(coefficient=2.0),
            },
        ),
    )
    assert len(recorder.sub_problems) == max_iter
    history = recorder.coefficient_history
    mu = [(k - 1) ** 2 for k in range(1, max_iter + 1)]
    nu = [0.5 * (k - 1) for k in range(1, max_iter + 1)]
    for name, expected in (
        ("P", mu),
        ("Q", mu),
        ("S", nu),
        ("R", [2.0] * max_iter),
    ):
        assert [c[name].item() for c in history] == expected
    assert_allclose(
        recorder.solutions,
        [1 / (1 + 1.5 * m + n + 2e-3) for m, n in zip(mu, nu, strict=True)],
        atol=1e-6,
    )
    for x in recorder.database:
        assert {"f", "P", "Q", "S", "R"} <= recorder.database.get(x).keys()


def test_arguments_of_the_strategies(monkeypatch, recorder) -> None:
    """Check the arguments with which a strategy updates its coefficients."""
    calls = []
    original = JoinesHouckAdditivePenalty.compute_coefficients

    def compute_coefficients(self, *args):
        calls.append(args)
        return original(self, *args)

    monkeypatch.setattr(
        JoinesHouckAdditivePenalty, "compute_coefficients", compute_coefficients
    )
    problem = create_problem()
    PenaltyOptimizationForTest().execute(problem, settings=create_settings())
    # The coefficients are updated at the end of each outer iteration but the last.
    assert len(calls) == max_iter - 1
    first_database = calls[0][-1]
    for index, (
        penalty_values,
        objective_value,
        coefficients,
        iteration,
        database,
    ) in enumerate(calls):
        x = recorder.sub_problems[index].solution.x_opt
        assert_allclose(penalty_values["P"], x**2)
        assert_allclose(objective_value, (x - 1) ** 2)
        assert_allclose(coefficients["P"], recorder.coefficient_history[index]["P"])
        assert iteration == index + 1
        assert database is first_database
        # The database holds the objective and the penalty at the solution.
        assert {"f", "P"} <= database.get(x).keys()


def test_without_database(recorder) -> None:
    """Check the reduced mode without database.

    The database of the problem stays empty, as for the other drivers,
    the database of the driver holds the objective and the penalties
    at the outer iterates only,
    and the result is empty.
    """
    problem = create_problem()
    add_constraint(problem, "ineq")
    driver = PenaltyOptimizationForTest()
    settings = create_settings(use_database=False)
    result = driver.execute(problem, settings=settings)
    assert len(problem.database) == 0
    outer_iterates = [sub.solution.x_opt for sub in recorder.sub_problems]
    assert len(recorder.database) == len({tuple(x) for x in outer_iterates})
    for x in outer_iterates:
        assert recorder.database.get(x).keys() == {"f", "P"}
    solutions = [x.item() for x in outer_iterates]
    assert_allclose(solutions, [1.0, 0.5, 0.3, 0.3], atol=1e-6)
    assert result.x_opt is None


def test_outer_iterate_not_evaluated(monkeypatch, recorder) -> None:
    """Check that an outer iterate absent from the database of the driver is evaluated
    once."""
    problem = create_problem()
    objective = problem.objective
    original_sub_execute = ScipyOpt.execute

    def sub_execute(self, sub_problem, **kwargs):
        result = original_sub_execute(self, sub_problem, **kwargs)
        result.x_opt = result.x_opt + 1e-3
        return result

    monkeypatch.setattr(ScipyOpt, "execute", sub_execute)
    result = PenaltyOptimizationForTest().execute(problem, settings=create_settings())
    assert_extra_objective_calls(objective, recorder, result)
    assert set(objective.calls.values()) == {1}
    for sub_problem in recorder.sub_problems:
        assert recorder.database.get(sub_problem.solution.x_opt) is not None


def test_penalty_of_a_previous_run_not_reused() -> None:
    """Check that a re-run does not reuse the penalty a previous run stored at x_0.

    The penalty depends on the run,
    as a penalty that a derived driver builds from a reference point.
    The second run starts from the solution of the first one,
    where the database holds the penalty of the first run.
    """
    design_space = DesignSpace()
    design_space.add_variable("x", lower_bound=-5.0, upper_bound=5.0, value=0.0)
    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(
        compute_objective, name="f", jac=compute_objective_jacobian
    )
    reference = [0.0]
    add_penalty(
        problem,
        "prox",
        lambda x: (x - reference[0]) ** 2,
        lambda x: 2 * (x - reference[0]),
    )
    settings = create_settings(
        ("prox",), strategy_settings=StaticAdditivePenalty_Settings(), max_iter=2
    )
    result = PenaltyOptimizationForTest().execute(problem, settings=settings)
    assert_allclose(result.x_opt, [0.5], atol=1e-6)

    reference[0] = 3.0
    PenaltyOptimizationForTest().execute(problem, settings=settings)
    assert_allclose(get_last_outer_iterate(problem), [2.0], atol=1e-6)


def test_new_iteration_listeners_at_the_outer_iterates() -> None:
    """Check that the new-iteration listeners see the functions at the outer iterate.

    The sub-driver stops after few evaluations,
    so the last point it evaluates is not its solution;
    a listener reading the disciplines, as the ones of a BiLevel formulation,
    must find them evaluated at the outer iterate recorded.
    The functions are also evaluated last at the solution,
    so that the disciplines hold its data.
    """
    problem = OptimizationProblem(create_design_space())
    inputs = []
    problem.objective = ArrayFunction(
        lambda x: (inputs.append(x.copy()), (x - 1) ** 2)[1], name="f"
    )
    add_penalty(problem, "P", compute_penalty, compute_penalty_jacobian)
    last_inputs = []
    problem.database.add_new_iter_listener(
        lambda x: last_inputs.append((x.copy(), inputs[-1].copy()))
    )
    result = PenaltyOptimizationForTest().execute(
        problem,
        settings=create_settings(
            sub_algorithm_settings=NELDER_MEAD_Settings(max_iter=9), max_iter=3
        ),
    )
    assert len(last_inputs) == 4
    for x, last_input in last_inputs:
        assert_allclose(last_input, x)

    assert_allclose(inputs[-1], result.x_opt)


def test_functions_of_the_problem_unchanged() -> None:
    """Check that the run does not change the types of the functions of the problem."""
    problem = create_problem()
    add_constraint(problem, "ineq")
    types = [function.f_type for function in problem.functions]
    original_types = [function.f_type for function in problem.original_functions]
    PenaltyOptimizationForTest().execute(problem, settings=create_settings())
    assert [function.f_type for function in problem.functions] == types
    assert [
        function.f_type for function in problem.original_functions
    ] == original_types


@pytest.mark.parametrize(
    ("use_standardized_objective", "sign"),
    [(True, 1.0), (False, -1.0)],
    ids=["standardized", "not_standardized"],
)
def test_maximization_result(use_standardized_objective, sign) -> None:
    """Check the value of the objective of a problem to maximize."""
    problem = create_problem(minimize=False)
    problem.use_standardized_objective = use_standardized_objective
    result = PenaltyOptimizationForTest().execute(problem, settings=create_settings())
    x_opt = result.x_opt.item()
    assert_allclose(result.f_opt, sign * (x_opt - 1) ** 2)


def test_observable_not_penalized() -> None:
    """Check that an observable which is not a penalty is recorded at each outer
    iterate."""
    problem = create_problem()
    add_penalty(problem, "o", lambda x: 3 * x, lambda x: array([[3.0]]))
    PenaltyOptimizationForTest().execute(problem, settings=create_settings())
    for x in problem.database:
        assert "o" in problem.database.get(x)


def test_same_problem_twice() -> None:
    """Check that a problem can be solved twice."""
    problem = create_problem()
    driver = PenaltyOptimizationForTest()
    first_result = driver.execute(problem, settings=create_settings())
    n_points = len(problem.database)
    second_result = driver.execute(problem, settings=create_settings())
    assert_allclose(second_result.x_opt, first_result.x_opt)
    assert len(problem.database) == n_points
