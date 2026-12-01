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
"""Tests of the constraints and their tolerances."""

from __future__ import annotations

import pytest
from numpy import array
from numpy.testing import assert_allclose

from gemseo.core.function.array_function import ArrayFunction
from gemseo.optimization import L_BFGS_B_Settings
from gemseo.optimization import OptimizationProblem
from gemseo.optimization.penalty.strategy.settings.joines_houck_additive import (
    JoinesHouckAdditivePenalty_Settings,
)
from gemseo.space import DesignSpace

from .helper import PenaltyOptimizationForTest
from .helper import PenaltyOptimizationForTest_Settings
from .helper import add_constraint
from .helper import assert_run_refused
from .helper import create_problem
from .helper import create_settings
from .helper import get_last_outer_iterate


@pytest.mark.parametrize("constraint_type", ["eq", "ineq"])
def test_sub_driver_not_handling_constraints(constraint_type, snapshot) -> None:
    """Check that the sub-driver must handle the constraints of the problem."""
    problem = create_problem()
    objective = problem.objective
    add_constraint(problem, constraint_type)
    settings = PenaltyOptimizationForTest_Settings(
        sub_algorithm_settings=L_BFGS_B_Settings(),
        penalties=[(JoinesHouckAdditivePenalty_Settings(), ("P",))],
    )
    assert_run_refused(PenaltyOptimizationForTest(), problem, settings, snapshot)
    assert not objective.calls


def test_constraints_passed_to_the_sub_driver(recorder) -> None:
    r"""Check that the constraints are passed to the sub-driver.

    The sub-problem $k$ has the solution $\max(1/(1+\mu_k), 0.3)$.
    The problem has no integer variable,
    so the solution, the best feasible point of the database,
    is the unpenalized solution $x = 1$.
    """
    problem = create_problem()
    add_constraint(problem, "ineq")
    result = PenaltyOptimizationForTest().execute(problem, settings=create_settings())
    for sub_problem in recorder.sub_problems:
        assert sub_problem.constraints.get_names() == ["g"]

    assert_allclose(recorder.solutions, [1.0, 0.5, 0.3, 0.3], atol=1e-6)
    assert "g" in recorder.database.get(array([0.5]))
    assert result.is_feasible
    assert_allclose(result.x_opt, 1.0, atol=1e-6)
    assert_allclose(get_last_outer_iterate(problem), 0.3, atol=1e-6)


def test_no_feasible_point(caplog) -> None:
    """Check the result when no outer iterate is feasible."""
    problem = create_problem()
    problem.add_constraint(
        ArrayFunction(lambda x: 3.0 - x, name="g", jac=lambda x: array([[-1.0]])),
        constraint_type="ineq",
    )
    result = PenaltyOptimizationForTest().execute(
        problem, settings=create_settings([], max_iter=1)
    )
    assert not result.is_feasible
    assert (
        "Optimization found no feasible point; the least infeasible point is selected."
    ) in caplog.messages


@pytest.mark.parametrize(
    ("settings", "sub_settings", "tolerances", "n_warnings"),
    [
        pytest.param({}, {}, (1e-6, 1e-4), 0, id="default"),
        pytest.param({"eq_tolerance": 0.5}, {}, (0.5, 1e-4), 0, id="driver"),
        pytest.param({}, {"eq_tolerance": 0.3}, (0.3, 1e-4), 0, id="sub_driver"),
        pytest.param(
            {"eq_tolerance": 0.5},
            {"eq_tolerance": 0.5},
            (0.5, 1e-4),
            0,
            id="same",
        ),
        pytest.param(
            {"eq_tolerance": 0.5},
            {"eq_tolerance": 0.3},
            (0.5, 1e-4),
            1,
            id="different",
        ),
    ],
)
def test_sub_algorithm_tolerances(
    settings, sub_settings, tolerances, n_warnings, caplog, recorder
) -> None:
    """Check the tolerances of the sub-driver and the warning about its own.

    The sub-driver uses the tolerances set on the driver.
    Otherwise,
    it keeps its own,
    by default the ones of SLSQP.
    A warning is logged once about a tolerance of the sub-driver ignored,
    only when the sub-driver sets a tolerance
    other than the one set on the driver.
    """
    PenaltyOptimizationForTest().execute(
        create_problem(),
        settings=create_settings(sub_settings=sub_settings, **settings),
    )
    sub_tolerances = recorder.sub_problems[0].tolerances
    assert (sub_tolerances.equality, sub_tolerances.inequality) == tolerances
    message = (
        "The setting eq_tolerance of the sub-driver is ignored by "
        "PenaltyOptimizationForTest, which passes its own to the sub-problems, "
        "since the constraints of the sub-problems are the ones of the problem."
    )
    messages = [m for m in caplog.messages if "of the sub-driver is ignored" in m]
    assert messages == [message] * n_warnings


def test_default_tolerances_of_the_sub_driver() -> None:
    """Check that the default tolerance of the driver does not loosen the sub-driver.

    The default `eq_tolerance` of the driver is 1e-2
    while the one of SLSQP is 1e-6.
    """
    design_space = DesignSpace()
    design_space.add_variable(
        "x", 2, lower_bound=-2.0, upper_bound=2.0, value=array([-0.1, -0.2])
    )
    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(
        lambda x: x.sum(), name="f", jac=lambda x: array([1.0, 1.0])
    )
    problem.add_constraint(
        ArrayFunction(
            lambda x: array([x @ x - 1.0]), name="h", jac=lambda x: 2 * x[None, :]
        ),
        constraint_type="eq",
    )
    result = PenaltyOptimizationForTest().execute(problem, settings=create_settings([]))
    assert_allclose(result.f_opt, -(2**0.5), atol=1e-6)
    assert abs(result.constraint_values["h"][0]) < 1e-6


def test_tolerance_of_the_driver_passed_to_the_sub_driver() -> None:
    """Check that a tolerance set on the driver reaches the sub-driver.

    The result is judged feasible with the tolerance of the driver,
    tighter than the default one of SLSQP.
    """
    design_space = DesignSpace()
    design_space.add_variable(
        "x", 2, lower_bound=-2.0, upper_bound=2.0, value=array([0.1, -0.3])
    )
    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(
        lambda x: x[0] + 2 * x[1], name="f", jac=lambda x: array([1.0, 2.0])
    )
    problem.add_constraint(
        ArrayFunction(
            lambda x: array([x @ x - 1.0]), name="g", jac=lambda x: 2 * x[None, :]
        ),
        constraint_type="ineq",
    )
    result = PenaltyOptimizationForTest().execute(
        problem, settings=create_settings([], ineq_tolerance=1e-14)
    )
    assert result.is_feasible


def test_positive_constraint_with_value(recorder) -> None:
    """Check a positive inequality constraint with a value, x >= 0.6."""
    problem = create_problem()
    problem.add_constraint(
        ArrayFunction(lambda x: x, name="g", jac=lambda x: array([[1.0]])),
        value=0.6,
        constraint_type="ineq",
        positive=True,
    )
    result = PenaltyOptimizationForTest().execute(problem, settings=create_settings())
    solutions = recorder.solutions
    assert_allclose(solutions[0], 1.0, atol=1e-6)
    assert_allclose(solutions[1:], 0.6, atol=1e-6)
    assert result.is_feasible
