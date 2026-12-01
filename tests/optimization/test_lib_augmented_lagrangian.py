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

import logging
from unittest.mock import Mock

import pytest
from numpy import array
from numpy import nan
from numpy import zeros
from numpy.testing import assert_allclose
from numpy.testing import assert_equal

from gemseo import execute_algo
from gemseo.core.function.array_function import ArrayFunction
from gemseo.optimization.augmented_lagrangian.settings.order_0 import (
    Augmented_Lagrangian_Order_0_Settings,
)
from gemseo.optimization.augmented_lagrangian.settings.order_1 import (
    Augmented_Lagrangian_Order_1_Settings,
)
from gemseo.optimization.factory import optimization_library_factory
from gemseo.optimization.lagrange_multipliers import LagrangeMultipliers
from gemseo.optimization.problem import OptimizationProblem
from gemseo.optimization.scipy_local.settings.lbfgsb import L_BFGS_B_Settings
from gemseo.optimization.scipy_local.settings.slsqp import SLSQP_Settings
from gemseo.optimization.termination_criteria import kkt_residual_norm
from gemseo.problem.optimization.power_2 import Power2
from gemseo.problem.optimization.rosenbrock import Rosenbrock
from gemseo.space.design import DesignSpace
from gemseo.util.pydantic import create_model
from gemseo.util.testing.helper import assert_exception


@pytest.mark.parametrize("problem", [Power2(), Rosenbrock(l_b=0, u_b=1.0)])
def test_kkt_norm_correctly_stored(problem) -> None:
    """Test that kkt norm is stored at each iteration requiring gradient."""
    problem.bind_functions()
    options = {
        "normalize_design_space": True,
        "kkt_tol_abs": 1e-5,
        "kkt_tol_rel": 1e-5,
        "max_iter": 100,
        "sub_algorithm_settings": L_BFGS_B_Settings(),
    }
    problem.reset()
    optimization_library_factory.execute(
        problem, settings=Augmented_Lagrangian_Order_1_Settings(**options)
    )
    kkt_hist = problem.database.get_function_history(kkt_residual_norm)
    obj_grad_hist = problem.database.get_gradient_history(problem.objective.name)
    obj_hist = problem.database.get_function_history(problem.objective.name)
    assert len(kkt_hist) == obj_grad_hist.shape[0]
    assert len(obj_hist) >= len(kkt_hist)
    assert pytest.approx(problem.get_solution()[0], abs=1e-2) == problem.solution.x_opt
    assert pytest.approx(problem.get_solution()[1], abs=1e-2) == problem.solution.f_opt


parametrized_reformulate = pytest.mark.parametrize(
    "reformulate_constraints_with_slack_var", [True, False]
)
parametrized_settings_model = pytest.mark.parametrize(
    "settings_model",
    [
        Augmented_Lagrangian_Order_0_Settings(
            max_iter=50,
            sub_algorithm_settings=SLSQP_Settings(max_iter=50),
        ),
        Augmented_Lagrangian_Order_1_Settings(
            max_iter=50,
            sub_algorithm_settings=SLSQP_Settings(max_iter=50),
            kkt_tol_abs=1e-4,
        ),
    ],
)


@parametrized_settings_model
@parametrized_reformulate
def test_2d_ineq(
    analytical_test_2d_ineq, settings_model, reformulate_constraints_with_slack_var
) -> None:
    """Test for lagrange multiplier inequality almost optimum."""
    problem = analytical_test_2d_ineq.formulation.problem
    if reformulate_constraints_with_slack_var:
        problem = problem.get_reformulated_problem_with_slack_variables()
    execute_algo(problem, settings_model=settings_model)
    lagrange = LagrangeMultipliers(problem)
    epsilon = 1e-3
    if reformulate_constraints_with_slack_var:
        coef1 = array([0.0, 1.0, 0.0])
        coef2 = 10
        lag_kind = "equality"
    else:
        coef1 = array([0.0, 1.0])
        coef2 = 1.1
        lag_kind = "inequality"

    lag = lagrange.compute(
        problem.solution.x_opt - epsilon * coef1,
        ineq_tolerance=2.5 * epsilon,
    )

    assert pytest.approx(lag[lag_kind][1], coef2 * epsilon) == array([1.0])


@parametrized_settings_model
def test_2d_eq(analytical_test_2d_eq, settings_model) -> None:
    """Test for lagrange multiplier inequality almost optimum."""
    analytical_test_2d_eq.execute(settings_model)
    problem = analytical_test_2d_eq.formulation.problem
    lagrange = LagrangeMultipliers(problem)
    epsilon = 1e-3
    lag = lagrange.compute(
        problem.solution.x_opt - epsilon * array([0.0, 1.0]),
        ineq_tolerance=2.5 * epsilon,
    )
    assert pytest.approx(lag["equality"][1], 10 * epsilon) == array([-1.0])


@parametrized_settings_model
def test_2d_multiple_eq(analytical_test_2d__multiple_eq, settings_model) -> None:
    """Test for lagrange multiplier inequality almost optimum."""
    analytical_test_2d__multiple_eq.execute(settings_model)
    problem = analytical_test_2d__multiple_eq.formulation.problem
    lagrange = LagrangeMultipliers(problem)
    epsilon = 1e-3
    lag = lagrange.compute(
        problem.solution.x_opt - epsilon * array([0.0, 1.0, 0.0]),
        ineq_tolerance=2.5 * epsilon,
    )
    assert pytest.approx(lag["equality"][1][1], 10 * epsilon) == array([-8.0])


@pytest.mark.parametrize(
    "subsolver_constraints",
    [
        (),
        ["g"],
        ["h"],
        ["g", "h"],
    ],
)
@parametrized_reformulate
@parametrized_settings_model
def test_2d_mixed(
    analytical_test_2d_mixed_rank_deficient,
    settings_model,
    reformulate_constraints_with_slack_var,
    subsolver_constraints,
) -> None:
    """Test for lagrange multiplier inequality almost optimum."""
    settings_model.ftol_rel = 1e-3
    problem = analytical_test_2d_mixed_rank_deficient.formulation.problem
    if reformulate_constraints_with_slack_var:
        original_names = problem.constraints.get_names()
        problem = problem.get_reformulated_problem_with_slack_variables()
        # The reformulation renames the constraints.
        new_names = dict(
            zip(original_names, problem.constraints.get_names(), strict=True)
        )
        subsolver_constraints = [new_names[name] for name in subsolver_constraints]

    settings_model.sub_problem_constraints = subsolver_constraints
    execute_algo(problem, settings_model=settings_model)
    lagrange = LagrangeMultipliers(problem)
    epsilon = 1e-3
    if reformulate_constraints_with_slack_var:
        lag_approx = lagrange.compute(
            problem.solution.x_opt - epsilon * array([0.0, 1.0, 0.0, 0.0]),
            ineq_tolerance=2.5 * epsilon,
        )
    else:
        lag_approx = lagrange.compute(
            problem.solution.x_opt + epsilon * array([0.0, 1.0, 0.0]),
            ineq_tolerance=2.5 * epsilon,
        )
    if not reformulate_constraints_with_slack_var:
        assert lag_approx["inequality"][1] > 0
    else:
        assert lag_approx["equality"][1][0] > 0


def test_n_obj_func_calls(enable_function_statistics):
    """Test that n_obj_func_calls property returns correct number of function calls."""
    problem = Power2()
    problem.bind_functions()

    options = {
        "normalize_design_space": True,
        "kkt_tol_abs": 1e-5,
        "kkt_tol_rel": 1e-5,
        "max_iter": 100,
        "sub_algorithm_settings": L_BFGS_B_Settings(),
    }

    optimizer = optimization_library_factory.create("Augmented_Lagrangian_Order_1")
    problem.reset()
    optimizer.execute(
        problem, settings=Augmented_Lagrangian_Order_1_Settings(**options)
    )
    n_calls = optimizer.n_obj_func_calls  # Accessing as property, not as a method
    assert n_calls > 0


@pytest.fixture
def rosenbrock_opt_problem():
    # Create the Rosenbrock optimization problem
    problem = Rosenbrock(l_b=0, u_b=1.0)
    problem.bind_functions()

    # Define the equality constraint function (works with multiple variables)
    def eq_constraint(x):
        return array([x[0] - 1.0])  # A constraint on x[0] to make it equal to 1.0

    # Define the Jacobian for the equality constraint (partial derivatives)
    def eq_constraint_jac(x):
        jacobian = zeros((1, x.size))  # Create a Jacobian of the correct size
        jacobian[0, 0] = 1.0  # Derivative of (x[0] - 1.0) w.r.t. x[0] is 1
        return jacobian

    # Create the ArrayFunction with the Jacobian
    eq_constraint_func = ArrayFunction(
        eq_constraint, jac=eq_constraint_jac, name="c_eq"
    )

    # Add the equality constraint to the problem
    problem.add_constraint(
        eq_constraint_func,
        value=0.0,
        constraint_type=ArrayFunction.ConstraintType.EQ,
    )

    return problem


@pytest.fixture
def optimizer():
    # Create an optimizer instance
    return optimization_library_factory.create("Augmented_Lagrangian_Order_1")


@pytest.mark.parametrize(
    "algo_name", ["Augmented_Lagrangian_Order_0", "Augmented_Lagrangian_Order_1"]
)
def test_sub_problem_constraints_not_penalized(
    rosenbrock_opt_problem, algo_name, monkeypatch
):
    """Check that only the constraints out of the sub-problem are penalized."""
    # c_ineq depends only on x[1] while c_eq depends only on x[0].
    rosenbrock_opt_problem.add_constraint(
        ArrayFunction(
            lambda x: array([x[1] - 0.5]),
            name="c_ineq",
            jac=lambda x: array([[0.0, 1.0]]),
        ),
        value=0.0,
        constraint_type=ArrayFunction.ConstraintType.INEQ,
    )
    optimizer = optimization_library_factory.create(algo_name)
    multipliers = []
    update_lagrange_multipliers = optimizer._update_lagrange_multipliers

    def spy(eq_lag, ineq_lag, x_opt):
        update_lagrange_multipliers(eq_lag, ineq_lag, x_opt)
        multipliers.append((dict(eq_lag), dict(ineq_lag)))

    monkeypatch.setattr(optimizer, "_update_lagrange_multipliers", spy)
    settings = optimizer.ALGORITHM_INFOS[algo_name].settings_class(
        sub_algorithm_settings=SLSQP_Settings(),
        sub_problem_constraints=["c_eq"],
        max_iter=3,
    )
    optimizer.execute(rosenbrock_opt_problem, settings=settings)

    # Only c_ineq has a multiplier, which the solution activates.
    assert len(multipliers) > 1
    for eq_lag, ineq_lag in multipliers:
        assert not eq_lag
        assert ineq_lag.keys() == {"c_ineq"}
    assert multipliers[-1][1]["c_ineq"] > 0

    objective = rosenbrock_opt_problem.objective.original

    def compute_penalty(sub_problem, x):
        return sub_problem.objective.original.evaluate(x) - objective.evaluate(x)

    sub_problems = optimizer._sub_problems
    assert len(sub_problems) > 1
    for sub_problem in sub_problems:
        assert [c.name for c in sub_problem.constraints.get_originals()] == ["c_eq"]
        # Changing c_eq alone does not change the penalty.
        assert compute_penalty(sub_problem, array([0.2, 0.9])) == pytest.approx(
            compute_penalty(sub_problem, array([0.9, 0.9]))
        )

    # Violating c_ineq is penalized once its multiplier has been updated.
    assert compute_penalty(sub_problems[-1], array([0.2, 0.9])) > 0


def test_solve_sub_problem_triggers_update_options_callback(
    rosenbrock_opt_problem, optimizer
):
    """Test that sub-problem options are updated during sub-problem solving."""

    def mock_update_options_callback(sub_problems, sub_algorithm_settings):
        sub_algorithm_settings.normalize_design_space = True
        sub_algorithm_settings.max_iter = 50

    alm_options = {
        "normalize_design_space": True,
        "max_iter": 100,
        "ftol_abs": 1e-8,
        "ftol_rel": 1e-8,
        "xtol_abs": 1e-8,
        "xtol_rel": 1e-8,
        "sub_algorithm_settings": SLSQP_Settings(),
        "update_options_callback": mock_update_options_callback,
        "sub_problem_constraints": ["c_eq"],
        "initial_rho": 1.0,
    }

    optimizer.execute(
        rosenbrock_opt_problem,
        settings=Augmented_Lagrangian_Order_1_Settings(**alm_options),
    )

    optimizer._problem = rosenbrock_opt_problem
    optimizer._settings = create_model(
        optimizer.ALGORITHM_INFOS[optimizer.algo_name].settings_class,
        **alm_options,
    )

    _ = optimizer._BaseAugmentedLagrangian__solve_sub_problem(
        lambda0={"c_eq": 0.0},
        mu0={},
        x_init=rosenbrock_opt_problem.input_space.get_current_value(),
    )

    assert optimizer._settings.sub_algorithm_settings.normalize_design_space is True
    assert optimizer._settings.sub_algorithm_settings.max_iter == 50


@pytest.fixture
def problem_over_a_shifted_range() -> OptimizationProblem:
    """A constrained problem whose design space straddles neither 0 nor 1.

    A point of the normalized space is then outside the declared bounds,
    so an evaluation made in the wrong coordinates stands out in the history.
    """
    design_space = DesignSpace()
    design_space.add_real_variable("x", lower_bound=10.0, upper_bound=20.0, value=12.0)
    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(
        lambda x: array([(x[0] - 16.0) ** 2]),
        name="f",
        jac=lambda x: array([[2.0 * (x[0] - 16.0)]]),
    )
    problem.add_constraint(
        ArrayFunction(
            lambda x: array([x[0] - 18.0]), name="g", jac=lambda x: array([[1.0]])
        ),
        constraint_type=ArrayFunction.ConstraintType.INEQ,
    )
    return problem


def test_initial_multipliers_use_the_declared_coordinates(
    problem_over_a_shifted_range,
):
    """Check the point the initial Lagrange multipliers are computed at.

    This library builds no working problem,
    so its functions take a point in the coordinates the user declared;
    asking for a normalized current value evaluated the constraints
    at a point of the wrong coordinates
    and recorded an extra point in the history.
    """
    execute_algo(
        problem_over_a_shifted_range,
        settings_model=Augmented_Lagrangian_Order_0_Settings(
            max_iter=10, sub_algorithm_settings=SLSQP_Settings(max_iter=5)
        ),
    )

    for x_vect in problem_over_a_shifted_range.database.get_x_vect_history():
        assert 10.0 <= x_vect[0] <= 20.0


def test_stop_if_nan(problem_over_a_shifted_range):
    """Check that a NaN stops a library building no working problem.

    The NaN check belongs to the evaluation half,
    which is the one every driver goes through;
    a driver building no working problem had lost the stop entirely
    and the run died with a `ValueError` instead.
    """
    problem_over_a_shifted_range.objective = ArrayFunction(
        lambda x: array([nan]), name="f", jac=lambda x: array([[0.0]])
    )

    result = execute_algo(
        problem_over_a_shifted_range,
        settings_model=Augmented_Lagrangian_Order_0_Settings(
            max_iter=10, sub_algorithm_settings=SLSQP_Settings(max_iter=5)
        ),
    )

    assert "Found a NaN in the output data of the function f" in result.message
    # The value is recorded before the check,
    # so the point the evaluation stopped at is visible in the history.
    assert_equal(problem_over_a_shifted_range.database.get_x_vect(1), array([12.0]))


def test_preconditioner_logging_direct(optimizer, caplog):
    """Test that logger.info is called when 'precond' is in sub_algorithm_settings."""

    # Define sub_algorithm_settings with "precond" present

    sub_algorithm_settings = Mock()
    sub_algorithm_settings.model_fields_set = ("precond",)

    with caplog.at_level(logging.INFO, logger="gemseo"):
        optimizer._check_for_preconditioner(sub_algorithm_settings)

    assert "Preconditioner Detected" in caplog.text


def test_relaxed_integer_variable():
    """Check a run whose sub-algorithm relaxes an integer variable.

    Each sub-optimization returns a relaxed, non-integral, point, which the
    augmented Lagrangian evaluates, and starts the next one from, without
    writing it into a space accepting integral values only.
    """
    design_space = DesignSpace()
    design_space.add_integer_variable("x", lower_bound=0, upper_bound=10)
    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(
        lambda x: array([(x[0] - 3.4) ** 2]),
        name="f",
        jac=lambda x: array([[2.0 * (x[0] - 3.4)]]),
    )
    problem.add_constraint(
        ArrayFunction(
            lambda x: array([x[0] - 3.2]), name="g", jac=lambda x: array([[1.0]])
        ),
        constraint_type="ineq",
    )
    execute_algo(
        problem,
        settings_model=Augmented_Lagrangian_Order_0_Settings(
            max_iter=20,
            relax_integer_variables=True,
            sub_algorithm_settings=SLSQP_Settings(
                relax_integer_variables=True, max_iter=10
            ),
        ),
    )
    assert design_space.get_current_value() == array([3])
    assert "x" in problem.database.relaxed_variable_names
    dataset = problem.to_dataset()
    assert dataset.get_view(variable_names="x").to_numpy().dtype == float


def test_relaxed_discrete_variable():
    """Check a run whose sub-algorithm relaxes a discrete variable.

    Each sub-optimization returns a relaxed point that is not one of the
    declared choices (e.g. 2.7 for choices {1, 5}); the augmented Lagrangian
    must evaluate the top-level problem at that point without running the
    domain membership check, which would otherwise reject it.
    """
    design_space = DesignSpace()
    design_space.add_discrete_variable("x", [1, 5])
    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(
        lambda x: array([(x[0] - 3.4) ** 2]),
        name="f",
        jac=lambda x: array([[2.0 * (x[0] - 3.4)]]),
    )
    problem.add_constraint(
        ArrayFunction(
            lambda x: array([x[0] - 3.2]), name="g", jac=lambda x: array([[1.0]])
        ),
        constraint_type="ineq",
    )
    result = execute_algo(
        problem,
        settings_model=Augmented_Lagrangian_Order_0_Settings(
            max_iter=20,
            relax_discrete_variables=True,
            sub_algorithm_settings=SLSQP_Settings(
                relax_discrete_variables=True, max_iter=10
            ),
        ),
    )
    assert result.x_opt is not None
    assert design_space.get_current_value()[0] in {1, 5}
    assert "x" in problem.database.relaxed_variable_names


def test_relaxed_discrete_variable_order_1():
    """Check an order-1 run whose sub-algorithm relaxes a discrete variable.

    Unlike the order-0 update, `_update_lagrange_multipliers` of the order-1
    augmented Lagrangian computes the multipliers through
    `LagrangeMultipliers`, whose feasibility check must accept the relaxed,
    non-candidate point (e.g. 2.7 for choices {1, 5, 10}) a sub-optimization
    stops at.
    """
    design_space = DesignSpace()
    design_space.add_discrete_variable("x", [1, 5, 10], value=10)
    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(
        lambda x: array([(x[0] - 2.7) ** 2]),
        name="f",
        jac=lambda x: array([[2.0 * (x[0] - 2.7)]]),
    )
    problem.add_constraint(
        ArrayFunction(
            lambda x: array([2.0 - x[0]]), name="g", jac=lambda x: array([[-1.0]])
        ),
        constraint_type="ineq",
    )
    result = execute_algo(
        problem,
        settings_model=Augmented_Lagrangian_Order_1_Settings(
            max_iter=20,
            relax_discrete_variables=True,
            sub_algorithm_settings=SLSQP_Settings(
                relax_discrete_variables=True, max_iter=10
            ),
        ),
    )
    assert result.x_opt is not None
    assert design_space.get_current_value()[0] in {1, 5, 10}


def test_lagrange_multiplier_calculator_reset_before_execution(optimizer):
    """Check that a calculator left by a failed execution is not reused."""
    other_problem = Rosenbrock()
    stale_calculator = LagrangeMultipliers(other_problem)
    optimizer._AugmentedLagrangianOrder1__lagrange_multiplier_calculator = (
        stale_calculator
    )
    problem = Power2()
    optimizer.execute(
        problem,
        settings=Augmented_Lagrangian_Order_1_Settings(
            sub_algorithm_settings=SLSQP_Settings(), max_iter=50
        ),
    )
    assert_allclose(problem.solution.x_opt, problem.get_solution()[0], atol=1e-2)


@pytest.mark.parametrize(
    ("constrained", "two_constraints", "names"),
    [
        (True, False, ["b", "c_eq", "a"]),
        (True, False, ["a", "c_eq"]),
        (True, True, ["a"]),
        (False, False, ["a"]),
    ],
    ids=["several", "one", "several-available", "no-constraint"],
)
def test_unknown_sub_problem_constraints(
    rosenbrock_opt_problem, optimizer, snapshot, constrained, two_constraints, names
):
    """Check that an unknown sub-problem constraint name raises an error."""
    problem = rosenbrock_opt_problem if constrained else Rosenbrock()
    if two_constraints:
        problem.add_constraint(
            ArrayFunction(
                lambda x: array([x[1]]), name="d", jac=lambda x: array([[0.0, 1.0]])
            ),
            constraint_type=ArrayFunction.ConstraintType.INEQ,
        )

    settings = Augmented_Lagrangian_Order_1_Settings(
        sub_algorithm_settings=SLSQP_Settings(),
        sub_problem_constraints=names,
    )
    with assert_exception(ValueError, snapshot):
        optimizer.execute(problem, settings=settings)

    # The names are checked before the problem is evaluated.
    assert len(problem.database) == 0


@pytest.mark.parametrize(
    ("add_constraint_c", "name", "expected"),
    [
        (False, "c", ["-[c-0.5]"]),
        (False, "-[c-0.5]", ["-[c-0.5]"]),
        (True, "c", ["c"]),
    ],
    ids=["original", "current", "current-before-original"],
)
def test_sub_problem_constraint_with_offset(
    optimizer, add_constraint_c, name, expected
):
    """Check that a constraint built with a value can be named as the user did."""
    problem = Rosenbrock(l_b=0, u_b=1.0)
    if add_constraint_c:
        problem.add_constraint(
            ArrayFunction(
                lambda x: array([x[1] - 0.9]),
                name="c",
                jac=lambda x: array([[0.0, 1.0]]),
            ),
            constraint_type=ArrayFunction.ConstraintType.INEQ,
        )

    problem.add_constraint(
        ArrayFunction(
            lambda x: array([x[0]]), name="c", jac=lambda x: array([[1.0, 0.0]])
        ),
        value=0.5,
        constraint_type=ArrayFunction.ConstraintType.INEQ,
        positive=True,
    )
    settings = Augmented_Lagrangian_Order_1_Settings(
        sub_algorithm_settings=SLSQP_Settings(),
        sub_problem_constraints=[name],
        max_iter=3,
    )
    optimizer.execute(problem, settings=settings)
    for sub_problem in optimizer._sub_problems:
        assert sub_problem.constraints.get_names() == expected


def test_executions_are_independent(optimizer, enable_function_statistics):
    """Check that an execution does not keep the state of the previous one."""
    settings = Augmented_Lagrangian_Order_1_Settings(
        sub_algorithm_settings=SLSQP_Settings(), max_iter=50
    )
    first_problem = Power2()
    optimizer.execute(first_problem, settings=settings)
    first_n_calls = optimizer.n_obj_func_calls
    assert first_n_calls > 0
    first_n_sub_problems = len(optimizer._sub_problems)

    second_problem = Power2()
    result = optimizer.execute(second_problem, settings=settings)
    assert optimizer.n_obj_func_calls == result.n_obj_call == first_n_calls
    assert len(optimizer._sub_problems) == first_n_sub_problems


def test_no_multiplier_computation_without_penalized_constraint(
    rosenbrock_opt_problem, optimizer, monkeypatch
):
    """Check that no multiplier is computed when the sub-problem keeps them all."""
    compute = Mock(wraps=LagrangeMultipliers.compute)
    monkeypatch.setattr(
        LagrangeMultipliers,
        "compute",
        lambda self, *args, **kwargs: compute(self, *args, **kwargs),
    )
    settings = Augmented_Lagrangian_Order_1_Settings(
        sub_algorithm_settings=SLSQP_Settings(),
        sub_problem_constraints=["c_eq"],
        max_iter=3,
    )
    optimizer.execute(rosenbrock_opt_problem, settings=settings)
    compute.assert_not_called()
