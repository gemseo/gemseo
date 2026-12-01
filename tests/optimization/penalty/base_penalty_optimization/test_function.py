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
"""Tests of the functions, the penalties and their Jacobians."""

from __future__ import annotations

import pytest
from numpy import array
from numpy.testing import assert_allclose
from scipy.sparse import csr_array
from scipy.sparse import csr_matrix

from gemseo.core.function.array_function import ArrayFunction
from gemseo.optimization import OptimizationProblem
from gemseo.optimization.penalty.strategy.settings.joines_houck_additive import (
    JoinesHouckAdditivePenalty_Settings,
)
from gemseo.optimization.penalty.strategy.settings.static_additive import (
    StaticAdditivePenalty_Settings,
)
from gemseo.space import DesignSpace
from gemseo.util.testing.helper import assert_exception

from .helper import CountingFunction
from .helper import PenaltyOptimizationForTest
from .helper import add_constraint
from .helper import add_penalty
from .helper import assert_run_refused
from .helper import compute_objective
from .helper import compute_objective_jacobian
from .helper import compute_penalty
from .helper import compute_penalty_jacobian
from .helper import create_design_space
from .helper import create_problem
from .helper import create_settings
from .helper import get_last_outer_iterate
from .helper import get_points


@pytest.mark.parametrize(
    "with_jacobian", [False, True], ids=["without_jacobian", "with_jacobian"]
)
def test_jacobian_of_a_penalty_of_the_problem(with_jacobian, recorder) -> None:
    """Check that the Jacobian of a penalty of the problem is approximated.

    The problem asks for finite differences,
    and a penalty which is a function of the problem,
    e.g. computed by a discipline without Jacobian,
    is approximated as the problem asks,
    whether it has a Jacobian or not.
    The database of the driver records no perturbed point.
    """
    problem = create_problem(with_jacobian=with_jacobian)
    penalty = problem.observables.get_from_name("P")
    problem.differentiation_method = problem.DifferentiationMethod.FINITE_DIFFERENCES
    PenaltyOptimizationForTest().execute(problem, settings=create_settings())
    sub_points = set().union(*(get_points(s.database) for s in recorder.sub_problems))
    x_0 = (1.5,)
    assert get_points(recorder.database) <= sub_points | {x_0}
    assert len(penalty.calls) > len(recorder.database)


def test_jacobian_of_a_penalty_created_by_the_driver(recorder) -> None:
    """Check that the Jacobian of a penalty created by the driver is not approximated.

    The problem asks for finite differences,
    applied to its objective,
    while a penalty created by the driver with its Jacobian
    is evaluated at the points of the sub-problems only.
    """
    problem = create_problem()
    objective = problem.objective
    problem.differentiation_method = problem.DifferentiationMethod.FINITE_DIFFERENCES
    driver = PenaltyOptimizationForTest()
    penalty = CountingFunction(compute_penalty, "Q", jac=compute_penalty_jacobian)
    driver._create_penalties = lambda problem: [
        (JoinesHouckAdditivePenalty_Settings(), [penalty])
    ]
    driver.execute(problem, settings=create_settings())
    driver_points = get_points(recorder.database)
    assert len(objective.calls) > len(driver_points)
    assert set(penalty.calls) == driver_points


@pytest.mark.parametrize(
    "names",
    [("f", "g"), ("o",)],
    ids=["objective_and_constraint", "observable"],
)
def test_penalty_named_as_a_function(names, snapshot) -> None:
    """Check that a penalty cannot have the name of a function of the problem."""
    problem = create_problem()
    objective = problem.objective
    add_constraint(problem, "ineq")
    add_penalty(problem, "o", lambda x: 3 * x, lambda x: array([[3.0]]))
    driver = PenaltyOptimizationForTest()
    driver._create_penalties = lambda problem: [
        (
            StaticAdditivePenalty_Settings(),
            [ArrayFunction(compute_penalty, name=name) for name in names],
        )
    ]
    assert_run_refused(driver, problem, create_settings([]), snapshot)
    assert not objective.calls


def test_penalty_in_two_strategies(snapshot) -> None:
    """Check that a penalty cannot be handled by two strategies."""
    problem = create_problem()
    objective = problem.objective
    settings = create_settings([
        (JoinesHouckAdditivePenalty_Settings(), ("P",)),
        (StaticAdditivePenalty_Settings(), ("P",)),
    ])
    assert_run_refused(PenaltyOptimizationForTest(), problem, settings, snapshot)
    assert not objective.calls


def test_complex_step_with_force_real() -> None:
    """Check the complex step with a function forcing its output to be real."""
    problem = OptimizationProblem(create_design_space())
    problem.objective = ArrayFunction(compute_objective, name="f", force_real=True)
    add_penalty(problem, "P", compute_penalty, compute_penalty_jacobian)
    problem.differentiation_method = problem.DifferentiationMethod.COMPLEX_STEP
    PenaltyOptimizationForTest().execute(
        problem,
        settings=create_settings([(StaticAdditivePenalty_Settings(), ("P",))]),
    )
    assert_allclose(get_last_outer_iterate(problem), 0.5, atol=1e-6)


def test_store_jacobian_false() -> None:
    """Check that no Jacobian is stored in the database of the problem."""
    problem = create_problem()
    add_constraint(problem, "ineq")
    settings = create_settings(store_jacobian=False)
    PenaltyOptimizationForTest().execute(problem, settings=settings)
    for x in problem.database:
        assert not any(name.startswith("@") for name in problem.database.get(x))


def test_differentiation_step_relative_to_the_range() -> None:
    """Check that the finite differences perturb in normalized coordinates.

    The variable spans $[0, 10^{-6}]$,
    so the default step in the coordinates of the user spans its range.
    """
    design_space = DesignSpace()
    design_space.add_variable("x", lower_bound=0.0, upper_bound=1e-6, value=1e-6)
    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(lambda x: (x / 1e-6 - 0.3) ** 2, name="f")
    problem.differentiation_method = problem.DifferentiationMethod.FINITE_DIFFERENCES
    result = PenaltyOptimizationForTest().execute(problem, settings=create_settings([]))
    assert_allclose(result.x_opt, 0.3e-6, rtol=1e-3)


def test_python_float_functions() -> None:
    """Check that the objective and the penalties may return Python numbers."""
    problem = OptimizationProblem(create_design_space())
    problem.objective = ArrayFunction(
        lambda x: float((x[0] - 1) ** 2), name="f", jac=compute_objective_jacobian
    )
    add_penalty(problem, "P", lambda x: float(x[0] ** 2), compute_penalty_jacobian)
    result = PenaltyOptimizationForTest().execute(problem, settings=create_settings())
    assert_allclose(get_last_outer_iterate(problem), 1 / 17, atol=1e-6)
    assert isinstance(result.f_opt, float)


def test_complex_step() -> None:
    """Check that the outer iterates are real with the complex step."""
    problem = create_problem()
    problem.differentiation_method = problem.DifferentiationMethod.COMPLEX_STEP
    result = PenaltyOptimizationForTest().execute(problem, settings=create_settings())
    assert result.x_opt.dtype.kind == "f"
    assert result.x_opt_projected.dtype.kind == "f"
    assert get_last_outer_iterate(problem).dtype.kind == "f"
    assert_allclose(get_last_outer_iterate(problem), 1 / 17, atol=1e-6)


@pytest.mark.parametrize(
    ("objective", "penalty"),
    [
        pytest.param(
            compute_objective, lambda x: (x**2).sum(keepdims=True), id="objective"
        ),
        pytest.param(
            lambda x: ((x - 1) ** 2).sum(keepdims=True), compute_penalty, id="penalty"
        ),
    ],
)
def test_vector_function(objective, penalty, snapshot) -> None:
    """Check that the objective and the penalties must be scalar."""
    design_space = DesignSpace()
    design_space.add_variable("x", size=2, lower_bound=-2.0, upper_bound=2.0, value=1.5)
    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(objective, name="f")
    add_penalty(problem, "P", penalty, None)
    with assert_exception(ValueError, snapshot):
        PenaltyOptimizationForTest().execute(problem, settings=create_settings())


@pytest.mark.parametrize("sparse_class", [csr_matrix, csr_array])
def test_sparse_jacobian_of_a_penalty(sparse_class) -> None:
    """Check a penalty whose Jacobian is a sparse matrix.

    The evaluation of the penalty densifies a `csr_matrix` as a `numpy.matrix`,
    which must not reach the sub-driver.
    The result is the one with a dense Jacobian.
    """
    results = []
    for create_jacobian in (sparse_class, array):
        problem = create_problem()
        add_penalty(
            problem,
            "S",
            compute_penalty,
            lambda x, create_jacobian=create_jacobian: create_jacobian(2 * x[None, :]),
        )
        settings = create_settings([(JoinesHouckAdditivePenalty_Settings(), ("S",))])
        results.append(PenaltyOptimizationForTest().execute(problem, settings=settings))

    assert_allclose(results[0].x_opt, results[1].x_opt)
