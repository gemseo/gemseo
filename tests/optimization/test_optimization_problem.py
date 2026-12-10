# Copyright 2022 Airbus SAS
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
# Contributors:
#    INITIAL AUTHORS - API and implementation and/or documentation
#        :author: Francois Gallard, Gabriel Max De Mendonça Abrantes
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
from __future__ import annotations

import operator
from copy import deepcopy
from functools import partial
from math import sqrt
from pathlib import Path
from typing import TYPE_CHECKING
from unittest import mock

import numpy as np
import pytest
from numpy import allclose
from numpy import array
from numpy import array_equal
from numpy import cos
from numpy import inf
from numpy import ndarray
from numpy import ones
from numpy import sin
from numpy import zeros
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal
from numpy.testing import assert_equal
from pandas import MultiIndex
from pandas.testing import assert_frame_equal
from scipy.linalg import norm
from scipy.optimize import rosen
from scipy.optimize import rosen_der

from gemseo import create_design_space
from gemseo import create_scenario
from gemseo import execute_algo
from gemseo.core.function.array_function import ArrayFunction
from gemseo.core.function.linear_function import LinearFunction
from gemseo.core.problem.database import Database
from gemseo.core.problem.evaluation import EvaluationProblem
from gemseo.dataset.dataset import Dataset
from gemseo.dataset.io_dataset import IODataset
from gemseo.dataset.optimization_dataset import OptimizationDataset
from gemseo.doe.custom_doe.custom_doe import CustomDOE
from gemseo.doe.custom_doe.settings.custom_doe_settings import CustomDOE_Settings
from gemseo.doe.diagonal_doe.settings.diagonal_doe_settings import DiagonalDOE_Settings
from gemseo.doe.factory import doe_library_factory
from gemseo.doe.pydoe.pydoe import PyDOELibrary
from gemseo.doe.pydoe.settings.pydoe_fullfact import PYDOE_FULLFACT_Settings
from gemseo.optimization.factory import optimization_library_factory
from gemseo.optimization.problem import OptimizationProblem
from gemseo.optimization.scipy_global.settings.differential_evolution import (
    DIFFERENTIAL_EVOLUTION_Settings,
)
from gemseo.optimization.scipy_local.settings.lbfgsb import L_BFGS_B_Settings
from gemseo.optimization.scipy_local.settings.slsqp import SLSQP_Settings
from gemseo.optimization.scipy_milp import MILP_Settings
from gemseo.optimization.termination_criteria import DesvarIsNan
from gemseo.optimization.termination_criteria import FunctionIsNan
from gemseo.problem.mdo.sobieski.discipline import SobieskiStructure
from gemseo.problem.mdo.sobieski.standalone.design_space import SobieskiDesignSpace
from gemseo.problem.multiobjective_optimization.binh_korn import BinhKorn
from gemseo.problem.optimization.power_2 import Power2
from gemseo.problem.optimization.rosenbrock import Rosenbrock
from gemseo.scenario.mdo import MDOScenario
from gemseo.space.design import DesignSpace
from gemseo.space.random import RandomSpace
from gemseo.space.transformation.composition import SpaceComposition
from gemseo.uncertainty.distribution.openturns.normal_settings import (
    OTNormalDistribution_Settings,
)
from gemseo.uncertainty.distribution.openturns.uniform_settings import (
    OTUniformDistribution_Settings,
)
from gemseo.util.comparison import compare_dict_of_arrays
from gemseo.util.repr_html import repr_html_wrapper
from gemseo.util.testing.helper import assert_exception
from tests.space.transformation._helpers import create_default_transformation

if TYPE_CHECKING:
    from collections.abc import Generator

dirname = Path(__file__).parent
fail_hdf = dirname / "fail2.hdf5"


@pytest.fixture(autouse=True)
def _enable_function_statistics(
    enable_function_statistics,
) -> Generator[None, None, None]:
    yield  # noqa: PT022


@pytest.fixture(scope="module")
def problem_executed_twice() -> OptimizationProblem:
    """A problem executed twice."""
    design_space = DesignSpace()
    design_space.add_real_variable("x", lower_bound=0.0, upper_bound=1.0, value=0.5)

    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(lambda x: x, name="obj")
    problem.add_observable(ArrayFunction(lambda x: x, name="obs"))
    problem.add_constraint(
        ArrayFunction(
            lambda x: x, name="cstr", f_type=ArrayFunction.ConstraintType.INEQ
        )
    )

    execute_algo(
        problem, algo_name="CustomDOE", algo_type="doe", samples=array([[0.0]])
    )
    problem.evaluation_counter.current = 0
    execute_algo(
        problem, algo_name="CustomDOE", algo_type="doe", samples=array([[0.5]])
    )
    return problem


@pytest.fixture
def pow2_problem() -> OptimizationProblem:
    design_space = DesignSpace()
    design_space.add_real_variable("x", 3, lower_bound=-1.0, upper_bound=1.0)
    x_0 = np.ones(3)
    design_space.set_current_value(x_0)

    problem = OptimizationProblem(design_space)
    power2 = Power2()
    problem.objective = ArrayFunction(
        power2.pow2,
        name="pow2",
        f_type="obj",
        jac=power2.pow2_jac,
        expr="x[0]**2+x[1]**2+x[2]**2",
        input_names=["x"],
    )
    return problem


def test_init() -> None:
    design_space = DesignSpace()
    OptimizationProblem(design_space)


def test_init_with_a_random_space(snapshot) -> None:
    """Check that an optimization problem requires a design space."""
    random_space = RandomSpace()
    random_space.add_variable("x", OTNormalDistribution_Settings())
    with assert_exception(TypeError, snapshot):
        OptimizationProblem(random_space)


def test_checks() -> None:
    n = 3
    design_space = DesignSpace()
    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(rosen, name="rosen", f_type="obj", jac=rosen_der)

    with pytest.raises(ValueError):
        problem.input_space.set_current_value(np.zeros(n))
    with pytest.raises(KeyError):
        problem.input_space.set_upper_bound("x", np.ones(n))
    with pytest.raises(KeyError):
        problem.input_space.set_lower_bound("x", -np.ones(n))

    with pytest.raises(ValueError):
        problem.check()

    design_space.add_real_variable("x")
    problem.check()


def test_listener() -> None:
    """Test the execution of a listener."""
    n = 3
    design_space = DesignSpace()
    design_space.add_real_variable("x", n, lower_bound=-1.0, upper_bound=1.0)
    design_space.set_current_value(np.zeros(n))
    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(rosen, name="rosen", f_type="obj", jac=rosen_der)
    problem.check()

    call_me = mock.Mock()
    problem.add_listener(call_me)
    problem.bind_functions()
    problem.check()

    problem.objective.evaluate(problem.input_space.get_current_value())
    call_me.assert_called_once()


def test_add_constraints(pow2_problem: OptimizationProblem, snapshot) -> None:
    """Test to add constraints."""

    def generate_function(name: str) -> ArrayFunction:
        """Generate an ArrayFunction with a given name.

        Args:
            name: The function name.

        Returns:
            The function.
        """
        return ArrayFunction(
            Power2.ineq_constraint1,
            name=name,
            f_type=ArrayFunction.ConstraintType.INEQ,
            jac=Power2.ineq_constraint1_jac,
            expr="0.5 -x[0] ** 3",
            input_names=["x"],
        )

    problem = pow2_problem
    problem.add_constraint(generate_function("ineq1"), value=-1)
    assert len(tuple(problem.constraints.get_inequality_constraints())) == 1
    assert len(tuple(problem.constraints.get_equality_constraints())) == 0

    problem.add_constraint(generate_function("ineq1_bis"), value=-1)
    problem.add_constraint(generate_function("ineq1_ter"), value=-1)

    assert len(problem.constraints) == 3
    assert problem.constraints

    ineq2 = ArrayFunction(Power2.ineq_constraint1, name="ineq2")
    with assert_exception(ValueError, snapshot):
        problem.add_constraint(ineq2)

    problem.add_constraint(generate_function("ineq1_positive"), positive=True)

    with assert_exception(ValueError, snapshot):
        problem.constraints.append(problem.objective)


def test_linear_problem_type_switch() -> None:
    n = 3
    design_space = DesignSpace()
    design_space.add_real_variable("x", n, lower_bound=-1.0, upper_bound=1.0)
    design_space.set_current_value(np.zeros(n))
    problem = OptimizationProblem(design_space)
    f = ArrayFunction(Power2.ineq_constraint1, name="f")
    problem_c = deepcopy(problem)
    problem.objective = f
    assert not problem.is_linear
    problem_c.add_constraint(f, constraint_type=ArrayFunction.ConstraintType.INEQ)
    assert not problem_c.is_linear


def test_is_linear_through_a_reused_bound_function() -> None:
    """Check that `is_linear` sees a linear function through another problem's wrapper.

    A sub-problem may reuse the bound functions of the problem it comes
    from directly instead of their `.original`, e.g. an mNBI per-objective
    sub-problem reusing the constraints of the problem it was built from.
    Such a function's own `original` is then that other problem's wrapper,
    not the raw linear function underneath it, and `is_linear` must still
    see through it.
    """
    design_space = DesignSpace()
    design_space.add_real_variable("x", lower_bound=-1.0, upper_bound=1.0, value=0.0)

    parent = OptimizationProblem(design_space)
    parent.objective = LinearFunction(
        array([1.0]), "f", ArrayFunction.FunctionType.OBJ, ["x"]
    )
    parent.bind_functions()

    child = OptimizationProblem(deepcopy(design_space))
    # Reused directly, as a sub-problem built from a parent's bound
    # functions would, not through `.original`.
    child.objective = parent.objective
    child.bind_functions()

    # `original` alone does not reach the raw linear function.
    assert not isinstance(child.objective.original, LinearFunction)
    assert child.is_linear


def test_getmsg_ineq_constraints(pow2_problem) -> None:
    expected = []
    problem = pow2_problem

    ineq_std = ArrayFunction(
        Power2.ineq_constraint1,
        name="ineq_std",
        expr="cstr + cst",
        input_names=["x"],
    )
    problem.add_constraint(ineq_std, constraint_type=ArrayFunction.ConstraintType.INEQ)
    expected.append("ineq_std(x): cstr + cst <= 0.0")

    ineq_lo_posval = ArrayFunction(
        Power2.ineq_constraint1,
        name="ineq_lo_posval",
        expr="cstr + cst",
        input_names=["x"],
    )
    problem.add_constraint(
        ineq_lo_posval, value=1.0, constraint_type=ArrayFunction.ConstraintType.INEQ
    )
    expected.append("ineq_lo_posval(x): cstr + cst <= 1.0")

    ineq_lo_negval = ArrayFunction(
        Power2.ineq_constraint1,
        name="ineq_lo_negval",
        expr="cstr + cst",
        input_names=["x"],
    )
    problem.add_constraint(
        ineq_lo_negval, value=-1.0, constraint_type=ArrayFunction.ConstraintType.INEQ
    )
    expected.append("ineq_lo_negval(x): cstr + cst <= -1.0")

    ineq_up_negval = ArrayFunction(
        Power2.ineq_constraint1,
        name="ineq_up_negval",
        expr="cstr + cst",
        input_names=["x"],
    )
    problem.add_constraint(
        ineq_up_negval,
        value=-1.0,
        positive=True,
        constraint_type=ArrayFunction.ConstraintType.INEQ,
    )
    expected.append("ineq_up_negval(x): cstr + cst >= -1.0")

    ineq_up_posval = ArrayFunction(
        Power2.ineq_constraint1,
        name="ineq_up_posval",
        expr="cstr + cst",
        input_names=["x"],
    )
    problem.add_constraint(
        ineq_up_posval,
        value=1.0,
        positive=True,
        constraint_type=ArrayFunction.ConstraintType.INEQ,
    )
    expected.append("ineq_up_posval(x): cstr + cst >= 1.0")

    linear_constraint = LinearFunction(array([1, 2]), "lin1")
    problem.add_constraint(
        linear_constraint, constraint_type=LinearFunction.ConstraintType.INEQ
    )
    expected.append("lin1(x[0], x[1]): x[0] + 2.00e+00*x[1] <= 0.0")

    linear_constraint = LinearFunction(array([1, 2]), "lin2")
    problem.add_constraint(
        linear_constraint,
        positive=True,
        value=-1.0,
        constraint_type=LinearFunction.ConstraintType.INEQ,
    )
    expected.append("lin2(x[0], x[1]): x[0] + 2.00e+00*x[1] >= -1.0")

    msg = str(problem)
    for elem in expected:
        assert elem in msg


def test_getmsg_eq_constraints(pow2_problem) -> None:
    expected = []
    problem = pow2_problem

    eq_std = ArrayFunction(
        Power2.ineq_constraint1,
        name="eq_std",
        expr="cstr + cst",
        input_names=["x"],
    )
    problem.add_constraint(eq_std, constraint_type=ArrayFunction.ConstraintType.EQ)
    expected.append("eq_std(x): cstr + cst = 0.0")

    eq_posval = ArrayFunction(
        Power2.ineq_constraint1,
        name="eq_posval",
        expr="cstr + cst",
        input_names=["x"],
    )
    problem.add_constraint(
        eq_posval, value=1.0, constraint_type=ArrayFunction.ConstraintType.EQ
    )
    expected.append("eq_posval(x): cstr + cst = 1.0")
    eq_negval = ArrayFunction(
        Power2.ineq_constraint1,
        name="eq_negval",
        expr="cstr + cst",
        input_names=["x"],
    )
    problem.add_constraint(
        eq_negval, value=-1.0, constraint_type=ArrayFunction.ConstraintType.EQ
    )
    expected.append("eq_negval(x): cstr + cst = -1.0")

    msg = str(problem)
    for elem in expected:
        assert elem in msg


def test_get_dimension(pow2_problem) -> None:
    problem = pow2_problem
    problem.u_bounds = None
    problem.l_bounds = None
    dim = 3
    assert problem.input_space.dimension == dim
    problem.u_bounds = np.ones(3)
    assert problem.input_space.dimension == dim
    problem.l_bounds = -np.ones(3)
    assert problem.input_space.dimension == dim


def test_constraints_dim(pow2_problem, snapshot) -> None:
    problem = pow2_problem
    ineq1 = ArrayFunction(
        Power2.ineq_constraint1,
        name="ineq1",
        jac=Power2.ineq_constraint1_jac,
        expr="0.5 -x[0] ** 3",
        input_names=["x"],
    )
    problem.add_constraint(
        ineq1, value=-1, constraint_type=ArrayFunction.ConstraintType.INEQ
    )
    with assert_exception(ValueError, snapshot):
        problem.constraints.get_dimension(
            problem.constraints.get_inequality_constraints()
        )
    assert len(tuple(problem.constraints.get_equality_constraints())) == 0
    original_constraint = next(problem.constraints.get_originals())
    assert id(next(problem.constraints.get_inequality_constraints())) == id(
        original_constraint
    )
    problem.bind_functions()
    assert id(next(problem.constraints.get_inequality_constraints())) != id(
        original_constraint
    )


def test_check() -> None:
    # Objective is missing!
    design_space = DesignSpace()
    design_space.add_real_variable("x", 3, lower_bound=-1.0, upper_bound=1.0)
    design_space.set_current_value(np.array([1.0, 1.0, 1.0]))
    problem = OptimizationProblem(design_space)
    with pytest.raises(ValueError):
        problem.check()


def test_missing_constjac(pow2_problem, snapshot) -> None:
    problem = pow2_problem
    ineq1 = ArrayFunction(
        sum,
        name="sum",
        expr="sum(x)",
        input_names=["x"],
    )
    problem.add_constraint(
        ineq1, value=-1, constraint_type=ArrayFunction.ConstraintType.INEQ
    )
    problem.bind_functions()
    output_functions, jacobian_functions = problem.get_functions(jacobian_names=())
    with assert_exception(NotImplementedError, snapshot):
        problem.evaluate_functions(
            ones(3),
            output_functions=output_functions,
            jacobian_functions=jacobian_functions,
        )


def _test_check_bounds(pow2_problem) -> None:
    dim = 3
    problem = pow2_problem
    problem.x_0 = np.ones(dim)

    problem.input_space.set_upper_bound("x", np.ones(dim))
    problem.input_space.set_lower_bound("x", np.array(dim * [-1]))
    with pytest.raises(TypeError):
        problem.check()

    problem.input_space.set_lower_bound("x", np.ones(dim))
    problem.input_space.set_upper_bound("x", np.array(dim * [-1]))
    with pytest.raises(TypeError):
        problem.check()

    problem.input_space.set_lower_bound("x", -np.ones(dim + 1))
    problem.input_space.set_upper_bound("x", np.ones(dim))
    with pytest.raises(ValueError):
        problem.check()

    problem.input_space.set_lower_bound("x", -np.ones(dim))
    problem.input_space.set_upper_bound("x", np.ones(dim))
    x_0 = np.ones(dim + 1)
    problem.input_space.set_current_value(x_0)
    with pytest.raises(ValueError):
        problem.check()

    problem.input_space.set_lower_bound("x", np.ones(dim) * 2)
    problem.input_space.set_upper_bound("x", np.ones(dim))
    x_0 = np.ones(dim)
    problem.input_space.set_current_value(x_0)
    with pytest.raises(ValueError):
        problem.check()


def test_invalid_differentiation_method(pow2_problem, snapshot) -> None:
    """Check the error raised when using an invalid differentiation method."""
    pow2_problem.differentiation_method = "foo"
    with assert_exception(ImportError, snapshot):
        pow2_problem.bind_functions()


def test_get_dv_names() -> None:
    problem = Power2()
    optimization_library_factory.execute(problem, settings=SLSQP_Settings())
    assert tuple(problem.input_space.variables) == ("x",)


def test_get_best_infeasible_point() -> None:
    problem = Power2()
    problem.bind_functions()
    x_solution, _ = Power2.get_solution()
    outputs, _ = problem.evaluate_functions(x_solution, input_value_is_normalized=False)
    f_val = outputs["pow2"]
    x_opt, f_opt, is_opt_feasible, opt_fd = (
        problem.history._OptimizationHistory__get_best_infeasible_point()
    )
    assert is_opt_feasible
    assert_allclose(x_opt, x_solution)
    assert f_opt == f_val
    assert "pow2" in opt_fd

    problem = Power2()
    problem.bind_functions()
    x_1 = array([-1.0, 0.0, 0.0])
    problem.evaluate_functions(x_1, input_value_is_normalized=False)
    x_2 = array([0.0, -1.0, 0.0])
    problem.evaluate_functions(x_2, input_value_is_normalized=False)
    x_opt, f_opt, is_opt_feasible, opt_fd = (
        problem.history._OptimizationHistory__get_best_infeasible_point()
    )
    assert not is_opt_feasible
    assert x_opt is not None
    assert f_opt is not None
    assert len(opt_fd) > 0
    f_last, x_last, is_feas, _, _ = problem.history.last_point
    assert allclose(x_last, array([0.0, -1.0, 0.0]))
    assert f_last == problem.objective.evaluate(x_2)
    assert is_feas == problem.constraints.is_point_feasible(
        problem.evaluate_functions(x_2, input_value_is_normalized=False)[0]
    )


def test_get_best_infeasible_point_ignores_incomplete_point() -> None:
    """Check that an incomplete point is never the least infeasible optimum.

    A design point missing a constraint value must not be reported as the
    least infeasible optimum,
    even though its partial violation measure would otherwise be smaller
    than that of a complete infeasible point.
    """
    design_space = DesignSpace()
    design_space.add_variable("x", lower_bound=-1.0, upper_bound=1.0, value=0.0)

    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(lambda x: x, name="obj")
    problem.add_constraint(
        ArrayFunction(lambda x: x, name="cstr1"),
        constraint_type=ArrayFunction.ConstraintType.INEQ,
    )
    problem.add_constraint(
        ArrayFunction(lambda x: x, name="cstr2"),
        constraint_type=ArrayFunction.ConstraintType.INEQ,
    )

    # A complete infeasible point, with a large but finite violation.
    x_complete = array([1.0])
    problem.database.store(
        x_complete,
        {"obj": array([1.0]), "cstr1": array([10.0]), "cstr2": array([10.0])},
    )
    # An incomplete point that would otherwise look less infeasible.
    x_incomplete = array([0.5])
    problem.database.store(x_incomplete, {"obj": array([0.5]), "cstr1": array([0.1])})

    x_opt, _, is_opt_feasible, _ = (
        problem.history._OptimizationHistory__get_best_infeasible_point()
    )
    assert not is_opt_feasible
    assert_array_equal(x_opt, x_complete)


def test_no_points_in_database(snapshot):
    """Test the exception if the problem is empty while accessing the optimum,"""
    problem = Power2()
    with assert_exception(ValueError, snapshot):
        problem.optimum  # noqa:B018
    with assert_exception(ValueError, snapshot):
        problem.history.last_point  # noqa: B018


def test_feasible_optimum_points() -> None:
    problem = Power2()

    optimization_library_factory.execute(
        problem, settings=SLSQP_Settings(eq_tolerance=1e-6, ineq_tolerance=1e-6)
    )
    feasible_x = problem.history.feasible_points[0]
    assert len(feasible_x) >= 2
    min_value, solution, is_feasible, _, _ = problem.optimum
    assert_allclose(solution, feasible_x[-1], 1e-7)
    assert_allclose(min_value, 2.192090802, 1e-7)
    assert_allclose(solution[0], 0.79370053, 1e-7)
    assert_allclose(solution[1], 0.79370053, 1e-7)
    assert_allclose(solution[2], 0.96548938, 1e-7)
    assert is_feasible


def test_nan() -> None:
    problem = Power2()
    composition = SpaceComposition(problem.design_space)
    problem.bind_functions()
    # Stopping on a NaN belongs to the half that adapts a point,
    # so the checks are on the working problem
    # rather than on the recording one.
    working_problem = problem.create_working_problem(composition)

    with pytest.raises(DesvarIsNan):
        working_problem.objective.evaluate(array([1.0, float("nan")]))

    with pytest.raises(DesvarIsNan):
        working_problem.objective.jac(array([1.0, float("nan")]))

    problem = Power2()
    problem.objective.jac = lambda x: array([float("nan")] * 3)
    composition = SpaceComposition(problem.design_space)
    problem.bind_functions()
    working_problem = problem.create_working_problem(composition)
    with pytest.raises(FunctionIsNan):
        working_problem.objective.jac(array([0.1, 0.2, 0.3]))


def test_bind_functions() -> None:
    """Test the binding of the functions of a problem to its database."""
    problem = Power2()
    obs1 = ArrayFunction(norm, name="design Euclidean norm")
    problem.add_observable(obs1)
    obs2 = ArrayFunction(partial(norm, inf), name="design infinity norm")
    problem.add_observable(obs2)

    # Store the initial functions identities
    obj_id = id(problem.objective)
    cstr_id = {id(cstr) for cstr in problem.constraints}
    obs_id = {id(obs) for obs in problem.observables}

    problem.bind_functions()

    # Check that the recorded functions wrap the original ones
    assert id(problem.objective.original) == obj_id
    assert {id(cstr) for cstr in problem.constraints.get_originals()} == cstr_id
    assert {id(obs) for obs in problem.observables.get_originals()} == obs_id

    # Check that the current problem functions are NOT the original ones
    assert id(problem.objective) != obj_id
    assert {id(cstr) for cstr in problem.constraints}.isdisjoint(cstr_id)
    assert {id(obs) for obs in problem.observables}.isdisjoint(obs_id)

    original_constraints = {repr(cstr) for cstr in problem.constraints.get_originals()}
    constraints = {repr(cstr) for cstr in problem.constraints}
    assert original_constraints == constraints


def test_normalize_linear_function() -> None:
    """Test the normalization of linear functions."""
    design_space = DesignSpace()
    lower_bounds = array([-5.0, -7.0])
    upper_bounds = array([11.0, 13.0])
    x_0 = 0.2 * lower_bounds + 0.8 * upper_bounds
    design_space.add_real_variable(
        "x", 2, lower_bound=lower_bounds, upper_bound=upper_bounds, value=x_0
    )
    objective = LinearFunction(
        array([[2.0, 0.0], [0.0, 3.0]]), "affine", "obj", "x", array([5.0, 7.0])
    )
    low_bnd_value = objective.evaluate(lower_bounds)
    upp_bnd_value = objective.evaluate(upper_bounds)
    initial_value = objective.evaluate(x_0)
    problem = OptimizationProblem(design_space)
    problem.objective = objective
    composition = create_default_transformation(design_space, normalize=True)
    problem.bind_functions(use_database=False)
    working_problem = problem.create_working_problem(composition)
    assert allclose(working_problem.objective.evaluate(zeros(2)), low_bnd_value)
    assert allclose(working_problem.objective.evaluate(ones(2)), upp_bnd_value)
    assert allclose(working_problem.objective.evaluate(0.8 * ones(2)), initial_value)


def test_export_hdf(tmp_wd) -> None:
    file_path = Path("power2.h5")
    problem = Power2()
    optimization_library_factory.execute(problem, settings=SLSQP_Settings())
    problem.to_hdf(file_path, append=True)  # Shall still work now

    def check_pb(imp_pb) -> None:
        assert file_path.exists()
        assert str(imp_pb) == str(problem)
        assert str(imp_pb.solution) == str(problem.solution)
        get_dimension = imp_pb.constraints.get_dimension
        assert get_dimension(imp_pb.constraints.get_equality_constraints()) == 1
        assert get_dimension(imp_pb.constraints.get_inequality_constraints()) == 2
        assert not imp_pb.is_linear
        assert imp_pb.differentiation_method == "user"

    problem.to_hdf(file_path)

    new_pbm = OptimizationProblem(problem.input_space, database=problem.database)
    assert new_pbm.database == problem.database

    imp_pb = OptimizationProblem.from_hdf(file_path)
    check_pb(imp_pb)

    problem.to_hdf(file_path, append=True)
    imp_pb = OptimizationProblem.from_hdf(file_path)
    check_pb(imp_pb)
    val = imp_pb.objective.evaluate(imp_pb.database.get_x_vect(2))
    assert isinstance(val, float)
    jac = imp_pb.objective.jac(imp_pb.database.get_x_vect(1))
    assert isinstance(jac, ndarray)
    with pytest.raises(ValueError):
        imp_pb.objective.evaluate(array([1.1254]))


def test_evaluate_functions() -> None:
    """Evaluate the functions of the Power2 problem."""
    problem = Power2()
    output_functions, jacobian_functions = problem.get_functions(
        jacobian_names=(),
        evaluate_objective=False,
    )
    func, grad = problem.evaluate_functions(
        input_value=array([1.0, 0.5, 0.2]),
        input_value_is_normalized=False,
        output_functions=output_functions,
        jacobian_functions=jacobian_functions,
    )
    assert "pow2" not in func
    assert "pow2" not in grad
    assert func["ineq1"] == pytest.approx(array([-0.5]))
    assert func["ineq2"] == pytest.approx(array([0.375]))
    assert func["eq"] == pytest.approx(array([0.892]))
    assert grad["ineq1"] == pytest.approx(array([-3.0, 0.0, 0.0]))
    assert grad["ineq2"] == pytest.approx(array([0.0, -0.75, 0.0]))
    assert grad["eq"] == pytest.approx(array([0.0, 0.0, -0.12]))


def test_evaluate_functions_no_gradient() -> None:
    """Evaluate the functions of the Power2 problem without computing the gradients."""
    problem = Power2()
    output_functions, jacobian_functions = problem.get_functions(
        no_db_no_norm=True, evaluate_objective=False
    )
    func, grad = problem.evaluate_functions(
        input_value_is_normalized=False,
        jacobian_functions=jacobian_functions or None,
        output_functions=output_functions or None,
    )
    assert "pow2" not in func
    assert "pow2" not in grad
    assert func["ineq1"] == pytest.approx(array([-0.5]))
    assert func["ineq2"] == pytest.approx(array([-0.5]))
    assert func["eq"] == pytest.approx(array([-0.1]))


def test_evaluate_functions_only_gradients() -> None:
    """Evaluate the gradients of the Power2 problem without evaluating the functions."""
    problem = Power2()
    output_functions, jacobian_functions = problem.get_functions(
        no_db_no_norm=True,
        evaluate_objective=False,
        constraint_names=None,
        jacobian_names=["ineq1", "ineq2", "eq"],
    )
    func, grad = problem.evaluate_functions(
        input_value_is_normalized=False,
        output_functions=output_functions or None,
        jacobian_functions=jacobian_functions or None,
    )
    assert not func
    assert grad.keys() == {"ineq1", "ineq2", "eq"}
    assert grad["ineq1"] == pytest.approx(array([-3, 0, 0]))
    assert grad["ineq2"] == pytest.approx(array([0, -3, 0]))
    assert grad["eq"] == pytest.approx(array([0, 0, -3]))


@pytest.mark.parametrize("no_db_no_norm", [True, False])
def test_evaluate_functions_w_observables(pow2_problem, no_db_no_norm) -> None:
    """Test the evaluation of the functions of a problem with observables."""
    problem = pow2_problem
    design_norm = "design norm"
    observable = ArrayFunction(norm, name=design_norm)
    problem.add_observable(observable)
    problem.bind_functions()
    output_functions, jacobian_functions = problem.get_functions(
        no_db_no_norm=no_db_no_norm
    )
    out = problem.evaluate_functions(
        input_value=array([1.0, 1.0, 1.0]),
        input_value_is_normalized=False,
        output_functions=output_functions or None,
        jacobian_functions=jacobian_functions or None,
    )
    assert out[0]["pow2"] == pytest.approx(3.0)
    assert out[0]["design norm"] == pytest.approx(sqrt(3.0))


def test_evaluate_functions_not_recorded(constrained_problem) -> None:
    """Check the evaluation of functions bound to no database."""
    output_functions, jacobian_functions = constrained_problem.get_functions(
        no_db_no_norm=True, observable_names=None
    )
    values, jacobians = constrained_problem.evaluate_functions(
        input_value_is_normalized=False,
        output_functions=output_functions or None,
        jacobian_functions=jacobian_functions or None,
    )
    assert set(values.keys()) == {"f", "g", "h"}
    assert values["f"] == pytest.approx(2.0)
    assert values["g"] == pytest.approx(array([1.0]))
    assert values["h"] == pytest.approx(array([1.0, 1.0]))
    assert jacobians == {}


@pytest.mark.parametrize(
    ("eval_normalize", "x_vect"),
    [(False, array([0.1, 0.2, 0.3])), (True, array([0.55, 0.6, 0.65]))],
)
def test_evaluate_functions_recorded(eval_normalize, x_vect) -> None:
    """Check the evaluation of recorded functions."""
    constrained_problem = Power2()
    constrained_problem.bind_functions()
    values, _ = constrained_problem.evaluate_functions(
        input_value=x_vect, input_value_is_normalized=eval_normalize
    )
    assert set(values.keys()) == {"pow2", "ineq1", "ineq2", "eq"}
    assert values["pow2"] == pytest.approx(0.14)
    assert values["ineq1"] == pytest.approx(array([0.499]))
    assert values["ineq2"] == pytest.approx(array([0.492]))
    assert values["eq"] == pytest.approx(array([0.873]))


@pytest.mark.parametrize("bind_functions", [False, True])
@pytest.mark.parametrize("no_db_no_norm", [False, True])
@pytest.mark.parametrize(
    ("constraint_names", "keys"), [((), ("g", "h")), (None, ()), (["h"], ("h",))]
)
def test_evaluate_constraints_subset(
    constrained_problem, bind_functions, no_db_no_norm, constraint_names, keys
) -> None:
    """Check the evaluation of a subset of constraints."""
    if bind_functions:
        constrained_problem.bind_functions()

    output_functions, jacobian_functions = constrained_problem.get_functions(
        evaluate_objective=False,
        no_db_no_norm=no_db_no_norm,
        observable_names=None,
        constraint_names=constraint_names,
    )
    values, _ = constrained_problem.evaluate_functions(
        array([0, 0]),
        output_functions=output_functions or None,
        jacobian_functions=jacobian_functions or None,
    )
    assert tuple(values.keys()) == keys


@pytest.mark.parametrize(
    ("observable_names", "keys"),
    [
        (None, {"f", "g", "h"}),
        ((), {"f", "g", "h", "a", "b"}),
        (["a"], {"f", "g", "h", "a"}),
    ],
)
def test_evaluate_observables_subset(
    constrained_problem, observable_names, keys
) -> None:
    """Check the evaluation of a subset of observables."""
    output_functions, jacobian_functions = constrained_problem.get_functions(
        observable_names=observable_names,
    )
    values, _ = constrained_problem.evaluate_functions(
        array([0, 0]),
        output_functions=output_functions,
        jacobian_functions=jacobian_functions,
    )
    assert values.keys() == keys


@pytest.mark.parametrize(
    ("jacobian_names", "keys"),
    [
        (None, set()),
        ((), {"f", "g", "h"}),
        (["h", "b"], {"h", "b"}),
    ],
)
def test_evaluate_jacobians_subset(constrained_problem, jacobian_names, keys) -> None:
    """Check the evaluation of the Jacobian matrices for a subset of the functions."""
    output_functions, jacobian_functions = constrained_problem.get_functions(
        observable_names=None,
        jacobian_names=jacobian_names,
    )
    _, jacobians = constrained_problem.evaluate_functions(
        input_value=array([0, 0]),
        output_functions=output_functions or None,
        jacobian_functions=jacobian_functions or None,
    )
    assert jacobians.keys() == keys


@pytest.mark.parametrize(
    ("jacobian_names", "message"),
    [(["unknown"], "This name is"), (["other unknown", "unknown"], "These names are")],
)
def test_evaluate_unknown_jacobians(
    constrained_problem,
    jacobian_names,
    message,
    snapshot,
) -> None:
    """Check the evaluation of the Jacobian matrices of unknown functions."""
    with assert_exception(ValueError, snapshot):
        constrained_problem.get_functions(jacobian_names=jacobian_names)


@pytest.mark.parametrize(
    ("jacobian_names", "keys"), [(("h"), {"h"}), ([], set()), (None, set())]
)
def test_evaluate_jacobians_alone(constrained_problem, jacobian_names, keys) -> None:
    """Check the evaluation of Jacobian matrices alone."""
    output_functions, jacobian_functions = constrained_problem.get_functions(
        evaluate_objective=False,
        observable_names=None,
        constraint_names=None,
        jacobian_names=jacobian_names,
    )
    values, jacobians = constrained_problem.evaluate_functions(
        input_value=array([0, 0]),
        output_functions=output_functions or None,
        jacobian_functions=jacobian_functions or None,
    )
    assert not values
    assert jacobians.keys() == keys


def test_no_normalization() -> None:
    problem = Power2()
    optimization_library_factory.execute(
        problem, settings=SLSQP_Settings(normalize_design_space=False)
    )
    f_opt, _, is_feas, _, _ = problem.optimum
    assert is_feas
    assert abs(f_opt - 2.192) < 0.01


def test_nan_func() -> None:
    problem = Power2()

    def nan_func(_):
        return float("nan")

    problem.objective.func = nan_func
    composition = SpaceComposition(problem.design_space)
    problem.bind_functions()
    working_problem = problem.create_working_problem(composition)
    with pytest.raises(FunctionIsNan):
        working_problem.objective.evaluate(zeros(3))


def test_fail_import() -> None:
    with pytest.raises(KeyError):
        OptimizationProblem.from_hdf(fail_hdf)


def test_append_export(tmp_wd) -> None:
    """Test the export of an HDF5 file with append mode.

    Args:
        tmp_wd: Fixture to move into a temporary directory.
    """
    problem = Rosenbrock()
    problem.bind_functions()
    func = problem.objective
    file_path_db = "test_pb_append.hdf5"
    # Export empty file
    problem.to_hdf(file_path_db)

    n_calls = 200
    for i in range(n_calls):
        func.evaluate(array([0.1, 1.0 / (i + 1.0)]))

    # Export again with append mode
    problem.to_hdf(file_path_db, append=True)

    read_db = Database.from_hdf(file_path_db)
    assert len(read_db) == n_calls

    i += 1
    func.evaluate(array([0.1, 1.0 / (i + 1.0)]))

    # Export again with identical elements plus a new one.
    problem.to_hdf(file_path_db, append=True)
    read_db = Database.from_hdf(file_path_db)
    assert len(read_db) == n_calls + 1


def test_grad_normalization(pow2_problem) -> None:
    problem = pow2_problem
    x_vec = ones(3)
    grad = problem.objective.jac(x_vec)
    composition = create_default_transformation(problem.design_space, normalize=True)
    problem.bind_functions()
    working_problem = problem.create_working_problem(composition)
    norm_grad = working_problem.objective.jac(x_vec)

    assert pytest.approx(norm(norm_grad - 2 * grad)) == 0.0

    unnorm_grad = problem.input_space.normalize_vect(norm_grad, minus_lb=False)
    assert pytest.approx(norm(unnorm_grad - grad)) == 0.0


def test_2d_objective() -> None:
    disc = SobieskiStructure()
    design_space = SobieskiDesignSpace()
    inputs = disc.io.input_grammar
    design_space.filter([name for name in inputs if not name.startswith("c_")])
    mdo_scenario = MDOScenario([disc], design_space)
    mdo_scenario.add_objective("y_12")
    mdo_scenario.execute(DiagonalDOE_Settings(n_samples=10))


def test_observable(pow2_problem) -> None:
    """Test the handling of observables.

    Args:
        pow2_problem: The Power2 problem.
    """
    problem = pow2_problem
    design_norm = "design norm"
    observable = ArrayFunction(norm, name=design_norm)
    problem.add_observable(observable)

    # Check that the observable can be found
    assert problem.observables.get_from_name(design_norm) is observable
    with pytest.raises(ValueError):
        problem.observables.get_from_name("toto")

    # Check that the observable is stored in the database
    optimization_library_factory.execute(problem, settings=SLSQP_Settings())
    database = problem.database
    iter_norms = [norm(key.unwrap()) for key in database]
    iter_obs = [value[design_norm] for value in database.values()]
    assert iter_obs == iter_norms

    # Check that the observable is exported
    dataset = problem.to_dataset("dataset")
    obs_group = dataset.observable_group
    obs_data = dataset.get_view(group_names=obs_group).to_dict()
    design_norm_levels = (obs_group, design_norm, 0)
    assert obs_data.get(design_norm_levels) is not None
    assert (
        iter_norms
        == dataset
        .get_view(group_names=obs_group, variable_names=design_norm)
        .to_numpy()
        .T
    ).all()
    assert dataset.gradient_group not in dataset.group_names
    dataset = problem.to_dataset("dataset", export_gradients=True)
    assert dataset.gradient_group in dataset.group_names
    name = Database.get_gradient_name("pow2")
    n_iter = len(database)
    n_var = problem.input_space.dimension
    assert dataset.get_view(variable_names=name).shape == (n_iter, n_var)


@pytest.mark.parametrize(
    ("filter_non_feasible", "as_dict", "expected"),
    [
        (
            True,
            True,
            {
                "x": array([
                    [1.0, 1.0, np.power(0.9, 1 / 3)],
                    [0.9, 0.9, np.power(0.9, 1 / 3)],
                ])
            },
        ),
        (
            True,
            False,
            np.array([
                [1.0, 1.0, np.power(0.9, 1 / 3)],
                [0.9, 0.9, np.power(0.9, 1 / 3)],
            ]),
        ),
        (
            False,
            True,
            {
                "x": array([
                    [1.0, 1.0, np.power(0.9, 1 / 3)],
                    [0.9, 0.9, np.power(0.9, 1 / 3)],
                    [0.0, 0.0, 0.0],
                    [0.5, 0.5, 0.5],
                ])
            },
        ),
        (
            False,
            False,
            np.array([
                [1.0, 1.0, np.power(0.9, 1 / 3)],
                [0.9, 0.9, np.power(0.9, 1 / 3)],
                [0.0, 0.0, 0.0],
                [0.5, 0.5, 0.5],
            ]),
        ),
    ],
)
def test_get_data_by_names(filter_non_feasible, as_dict, expected) -> None:
    """Test if the data is filtered correctly.

    Args:
        filter_non_feasible: If True, remove the non-feasible points from
                the data.
        as_dict: If True, the data is returned as a dictionary.
        expected: The reference data for the test.
    """
    # Create a Power2 instance
    problem = Power2()
    # Add two feasible points
    problem.database.store(
        np.array([1.0, 1.0, np.power(0.9, 1 / 3)]),
        {"pow2": 2.9, "ineq1": -0.5, "ineq2": -0.5, "eq": 0.0},
    )
    problem.database.store(
        np.array([0.9, 0.9, np.power(0.9, 1 / 3)]),
        {"pow2": 2.55, "ineq1": -0.229, "ineq2": -0.229, "eq": 0.0},
    )
    # Add two non-feasible points
    problem.database.store(
        np.array([0.0, 0.0, 0.0]), {"pow2": 0.0, "ineq1": 0.5, "ineq2": 0.5, "eq": 0.9}
    )
    problem.database.store(
        np.array([0.5, 0.5, 0.5]),
        {"pow2": 0.75, "ineq1": 0.375, "ineq2": 0.375, "eq": 0.775},
    )
    # Get the data back
    data = problem.history.get_data_by_names(
        names=["x"], as_dict=as_dict, filter_non_feasible=filter_non_feasible
    )
    # Check output is filtered when needed
    if as_dict:
        assert np.array_equal(array(list(data.values())).T, expected["x"])
    else:
        assert np.array_equal(data, expected)


def test_gradient_with_random_variables() -> None:
    """Check that the Jacobian is correctly computed with random variable."""
    parameter_space = RandomSpace()
    parameter_space.add_variable("x", OTUniformDistribution_Settings())

    problem = EvaluationProblem(parameter_space)
    problem.add_observable(
        ArrayFunction(lambda x: 3 * x**2, name="func", jac=lambda x: 6 * x)
    )
    PyDOELibrary("PYDOE_FULLFACT").execute(
        problem, settings=PYDOE_FULLFACT_Settings(n_samples=3, eval_jac=True)
    )

    data = problem.database.get_gradient_history("func")

    assert_array_equal(data, array([0.0, 3.0, 6.0]))


def test_is_mono_objective() -> None:
    """Check the boolean OptimizationProblem.is_mono_objective."""
    design_space = DesignSpace()
    design_space.add_real_variable("")
    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(
        lambda x: array([1.0, 2.0]),
        name="func",
        f_type="obj",
        output_names=["y1", "y2"],
    )

    assert not problem.is_mono_objective

    problem.objective = ArrayFunction(
        lambda x: x, name="func", f_type="obj", output_names=["y1"]
    )

    assert problem.is_mono_objective


@pytest.fixture
def problem() -> OptimizationProblem:
    """A simple optimization problem :math:`max_x x`."""
    design_space = DesignSpace()
    design_space.add_real_variable("x", lower_bound=0.0, upper_bound=1.0, value=0.5)
    opt_problem = OptimizationProblem(design_space)
    opt_problem.objective = ArrayFunction(lambda x: x, name="func", f_type="obj")
    return opt_problem


def test_parallel_differentiation(problem) -> None:
    """Check that parallel_differentiation is taken into account."""
    assert not problem.parallel_differentiation
    problem.parallel_differentiation = True
    assert problem.parallel_differentiation


def test_parallel_differentiation_options(problem) -> None:
    """Check that parallel_differentiation_options is taken into account."""
    assert not problem.parallel_differentiation_options
    problem.parallel_differentiation_options = {"step": 1e-10}
    assert problem.parallel_differentiation_options == {"step": 1e-10}


def test_parallel_differentiation_setting_after_recording(problem) -> None:
    """Check that parallel differentiation can be changed after recording.

    The recording is rebuilt at each run,
    so a setting changed after one run is honoured by the next.
    """
    problem.bind_functions()

    problem.parallel_differentiation = "user"
    problem.parallel_differentiation_options = {}

    assert problem.parallel_differentiation == "user"
    assert problem.parallel_differentiation_options == {}


def test_database_name(problem) -> None:
    """Check the name of the database."""
    doe_library_factory.execute(problem, settings=PYDOE_FULLFACT_Settings(n_samples=1))
    problem.database.name = "my_database"
    dataset = problem.to_dataset()
    assert dataset.name == problem.database.name
    dataset = problem.to_dataset("dataset")
    assert dataset.name == "dataset"


@pytest.mark.parametrize(
    ("relax_integer_variables", "expected_message"),
    [
        (
            True,
            (
                "Running an algorithm that does not handle "
                "integer variables; they are relaxed to float ones."
            ),
        ),
        (
            False,
            (
                "Algorithm L_BFGS_B is not adapted to the problem, "
                "it does not handle "
                "integer variables.\n"
                "Set 'relax_integer_variables' to 'True' to relax them "
                "to float ones, or use an algorithm handling them."
            ),
        ),
    ],
)
def test_int_opt_problem(
    relax_integer_variables, expected_message, caplog, snapshot
) -> None:
    """Test the execution of an optimization problem with integer variables.

    Args:
        relax_integer_variables: Whether to relax the integer variables.
        expected_message: The expected message to be recovered from the logger or
            the ValueError message.
        caplog: Fixture to access and control log capturing.
    """
    f_1 = ArrayFunction(sin, name="f_1", jac=cos, expr="sin(x)")
    design_space = DesignSpace()
    design_space.add_integer_variable("x", lower_bound=1, upper_bound=3, value=1)
    problem = OptimizationProblem(design_space)
    problem.objective = -f_1

    if relax_integer_variables:
        # The integer variable is relaxed,
        # so the algorithm explores it continuously
        # and the design space receives the rounded optimum.
        optimization_library_factory.execute(
            problem,
            settings=L_BFGS_B_Settings(
                normalize_design_space=True,
                relax_integer_variables=relax_integer_variables,
            ),
        )
        assert expected_message in caplog.text
        assert design_space.get_current_value() == array([2])
    else:
        with assert_exception(ValueError, snapshot):
            optimization_library_factory.execute(
                problem,
                settings=L_BFGS_B_Settings(
                    normalize_design_space=True,
                    relax_integer_variables=relax_integer_variables,
                ),
            )


def test_categorical_opt_problem(snapshot) -> None:
    """Check that an optimization algorithm refuses a categorical variable.

    A categorical variable cannot be relaxed,
    so no setting lets an optimization algorithm handle it.
    """
    f_1 = ArrayFunction(sin, name="f_1", jac=cos, expr="sin(x)")
    design_space = DesignSpace()
    design_space.add_categorical_variable("x", ["a", "b"], "a")
    problem = OptimizationProblem(design_space)
    problem.objective = -f_1
    with assert_exception(ValueError, snapshot):
        optimization_library_factory.execute(
            problem,
            settings=L_BFGS_B_Settings(
                relax_integer_variables=True, relax_discrete_variables=True
            ),
        )


def test_int_opt_problem_discrete_check_independent(snapshot) -> None:
    """Check that relaxing the discrete variables does not relax the integer ones.

    The two settings are independent: an integer-only space still raises when
    only `relax_discrete_variables` is set to `True`.

    Args:
        snapshot: A fixture to write reference data.
    """
    f_1 = ArrayFunction(sin, name="f_1", jac=cos, expr="sin(x)")
    design_space = DesignSpace()
    design_space.add_integer_variable("x", lower_bound=1, upper_bound=3, value=1)
    problem = OptimizationProblem(design_space)
    problem.objective = -f_1

    with assert_exception(ValueError, snapshot):
        optimization_library_factory.execute(
            problem,
            settings=L_BFGS_B_Settings(
                normalize_design_space=True,
                relax_discrete_variables=True,
            ),
        )


@pytest.mark.parametrize(
    ("relax_discrete_variables", "expected_message"),
    [
        (
            True,
            (
                "Running an algorithm that does not handle "
                "discrete variables; they are relaxed to float ones."
            ),
        ),
        (
            False,
            (
                "Algorithm SLSQP is not adapted to the problem, "
                "it does not handle "
                "discrete variables.\n"
                "Set 'relax_discrete_variables' to 'True' to relax them "
                "to float ones, or use an algorithm handling them."
            ),
        ),
    ],
)
def test_discrete_opt_problem(
    relax_discrete_variables, expected_message, caplog, snapshot
) -> None:
    """Test the execution of an optimization problem with a discrete variable.

    A discrete, non-integer, variable must be caught by the same check as an
    integer one: an algorithm that handles neither, such as SLSQP, must raise
    unless the discrete variables are relaxed.

    Args:
        relax_discrete_variables: Whether to relax the discrete variables.
        expected_message: The expected message to be recovered from the logger or
            the ValueError message.
        caplog: Fixture to access and control log capturing.
    """
    f_1 = ArrayFunction(sin, name="f_1", jac=cos, expr="sin(x)")
    design_space = DesignSpace()
    design_space.add_discrete_variable("x", [1, 2, 3], value=1)
    problem = OptimizationProblem(design_space)
    problem.objective = -f_1

    if relax_discrete_variables:
        # The discrete variable is relaxed,
        # so the algorithm explores it continuously.
        optimization_library_factory.execute(
            problem,
            settings=SLSQP_Settings(
                normalize_design_space=True,
                relax_discrete_variables=relax_discrete_variables,
            ),
        )
        assert expected_message in caplog.text
    else:
        with assert_exception(ValueError, snapshot):
            optimization_library_factory.execute(
                problem,
                settings=SLSQP_Settings(
                    normalize_design_space=True,
                    relax_discrete_variables=relax_discrete_variables,
                ),
            )


def test_relax_integer_and_discrete_variables() -> None:
    """Check that a run relaxes both kinds of variables when asked to."""
    problem = _create_integer_and_discrete_problem()
    optimization_library_factory.execute(
        problem,
        settings=SLSQP_Settings(
            max_iter=5, relax_integer_variables=True, relax_discrete_variables=True
        ),
    )

    assert problem.database.relaxed_variable_names == {"x", "y"}


def _create_integer_and_discrete_problem() -> OptimizationProblem:
    """Create a problem with an integer and a discrete variable.

    Returns:
        The problem.
    """
    design_space = DesignSpace()
    design_space.add_integer_variable("x", lower_bound=0, upper_bound=10, value=5)
    design_space.add_discrete_variable("y", [1, 2, 5], value=2)
    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(
        lambda x: array([(x[0] - 3.4) ** 2 + (x[1] - 2.2) ** 2]),
        name="f",
        jac=lambda x: array([[2 * (x[0] - 3.4), 2 * (x[1] - 2.2)]]),
    )
    return problem


def test_scipy_milp_rejects_discrete_variables(snapshot) -> None:
    """Check that SciPy MILP raises on a discrete variable.

    SciPy MILP encodes integer variables through ``integrality``, but passes a
    discrete variable as a plain continuous one: it does not handle discrete
    variables and must raise by default.

    Args:
        snapshot: A fixture to write reference data.
    """
    design_space = DesignSpace()
    design_space.add_discrete_variable("x", [1, 2, 3], value=1)
    problem = OptimizationProblem(design_space)
    problem.objective = LinearFunction(array([[1.0]]), "obj", value_at_zero=0.0)

    with assert_exception(ValueError, snapshot):
        optimization_library_factory.execute(problem, settings=MILP_Settings())


def test_scipy_milp_does_not_relax_discrete_variables(caplog) -> None:
    """Check that SciPy MILP warns that it relaxes nothing itself.

    It solves the problem it is handed as it is,
    so asking it to relax the discrete variables lets it run,
    passing them on as declared.
    """
    design_space = DesignSpace()
    design_space.add_discrete_variable("x", [1, 2, 3], value=1)
    problem = OptimizationProblem(design_space)
    problem.objective = LinearFunction(array([[1.0]]), "obj", value_at_zero=0.0)

    optimization_library_factory.execute(
        problem, settings=MILP_Settings(relax_discrete_variables=True)
    )

    assert (
        "MILP does not relax the problem it is handed; "
        "the discrete variables are passed on as declared."
    ) in caplog.text
    assert not problem.database.relaxed_variable_names


def test_relaxed_run_records_the_relaxed_variable_names() -> None:
    """Check that a relaxed run tells the database which variables it relaxed.

    `to_dataset()` then exports the relaxed integer variable as a float
    column, decided from that flag and not from the values recorded,
    which happen to stay integral here even though the algorithm explored
    the variable continuously.
    """
    f_1 = ArrayFunction(sin, name="f_1", jac=cos, expr="sin(x)")
    design_space = DesignSpace()
    design_space.add_integer_variable("x", lower_bound=1, upper_bound=3, value=1)
    problem = OptimizationProblem(design_space)
    problem.objective = -f_1

    optimization_library_factory.execute(
        problem,
        settings=L_BFGS_B_Settings(
            normalize_design_space=True,
            relax_integer_variables=True,
        ),
    )

    assert problem.database.relaxed_variable_names == {"x"}
    dataset = problem.to_dataset()
    assert dataset["designs", "x", 0].dtype.kind == "f"


def test_relaxed_variable_names_reflects_only_the_current_run() -> None:
    """Check that `relaxed_variable_names` does not accumulate across runs.

    A database may outlive the run that built it, e.g. a second run of an
    algorithm handling integer variables natively, on the same problem;
    that later, non-relaxed, run must not keep exporting the column the
    first, relaxed, run left as a float one.
    """
    design_space = DesignSpace()
    design_space.add_integer_variable("x", lower_bound=0, upper_bound=3, value=1)
    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(
        lambda x: array([(x[0] - 2.0) ** 2]),
        name="f",
        jac=lambda x: array([[2.0 * (x[0] - 2.0)]]),
    )

    optimization_library_factory.execute(
        problem,
        settings=L_BFGS_B_Settings(
            normalize_design_space=True,
            relax_integer_variables=True,
        ),
    )
    assert problem.database.relaxed_variable_names == {"x"}

    optimization_library_factory.execute(
        problem,
        settings=DIFFERENTIAL_EVOLUTION_Settings(max_iter=3, popsize=2, seed=1),
    )

    assert problem.database.relaxed_variable_names == set()


@pytest.fixture
def constrained_problem() -> OptimizationProblem:
    """A constrained optimisation problem with multidimensional constraints."""
    design_space = DesignSpace()
    design_space.add_real_variable("x", 2, value=1.0)
    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(lambda x: x.sum(), name="f", jac=lambda x: [1, 1])
    problem.add_constraint(
        ArrayFunction(operator.itemgetter(0), name="g", jac=lambda _: [1, 0], dim=1),
        constraint_type=problem.ConstraintType.INEQ,
    )
    problem.add_constraint(
        ArrayFunction(lambda x: x, name="h", jac=lambda _: np.eye(2)),
        constraint_type=ArrayFunction.ConstraintType.EQ,
    )
    problem.add_observable(
        ArrayFunction(operator.itemgetter(1), name="a", jac=lambda x: [0, 1])
    )
    problem.add_observable(
        ArrayFunction(operator.neg, name="b", jac=lambda x: -np.eye(2))
    )
    return problem


@pytest.mark.parametrize(
    ("names", "dimensions"),
    [(None, {"f": 1, "g": 1, "h": 2}), (["g", "h"], {"g": 1, "h": 2})],
)
def test_get_functions_dimensions(constrained_problem, names, dimensions) -> None:
    """Check the computation of the functions dimensions."""
    assert constrained_problem.get_functions_dimensions(names) == dimensions


parametrize_unsatisfied_constraints = pytest.mark.parametrize(
    ("design", "n_unsatisfied"),
    [
        (array([0.0, 0.0]), 0),
        (array([-1.0, 0.0]), 1),
        (array([-1.0, -1.0]), 2),
        (array([1.0, 1.0]), 3),
    ],
)


@parametrize_unsatisfied_constraints
def test_get_number_of_unsatisfied_constraints_from_passed_values(
    constrained_problem, design, n_unsatisfied
) -> None:
    """Check the computation of the number of unsatisfied constraints from values."""
    constrained_problem.evaluate_functions = mock.Mock()
    assert (
        constrained_problem.constraints.get_number_of_unsatisfied_constraints({
            "g": design[0],
            "h": design,
        })
        == n_unsatisfied
    )
    constrained_problem.evaluate_functions.assert_not_called()


def test_scalar_constraint_names(constrained_problem) -> None:
    """Check the computation of the scalar constraints names."""
    scalar_names = constrained_problem.scalar_constraint_names
    assert set(scalar_names) == {
        "g",
        "h[0]",
        "h[1]",
    }


def test_observables_evaluation() -> None:
    """Test that the observables are evaluated properly."""
    problem = Power2()
    obs1 = ArrayFunction(norm, name="design_norm")
    problem.add_observable(obs1)
    problem.database.store(
        array([0.79499653, 0.20792012, 0.96630481]),
        {"pow2": 1.61, "ineq1": -0.0024533, "ineq2": -0.0024533, "eq": -0.00228228},
    )

    problem.bind_functions()
    problem.observables.evaluate(array([0.79499653, 0.20792012, 0.96630481]))

    assert problem.observables[0].n_calls == 1


def test_approximated_jacobian_wrt_uncertain_variables() -> None:
    """Check that the approximated Jacobian wrt uncertain variables is correct."""
    uspace = RandomSpace()
    uspace.add_variable("u", OTNormalDistribution_Settings())
    problem = EvaluationProblem(uspace)
    problem.differentiation_method = problem.ApproximationMode.FINITE_DIFFERENCES
    problem.add_observable(ArrayFunction(lambda u: u, name="func"))
    CustomDOE().execute(
        problem, settings=CustomDOE_Settings(samples=array([[0.0]]), eval_jac=True)
    )
    grad = problem.database.get_gradient_history("func")
    assert grad[0, 0] == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("name", ["input_space", "design_space"])
def test_space_is_read_only(name) -> None:
    """Check that the space of an optimization problem cannot be replaced."""
    problem = Rosenbrock()
    with pytest.raises(AttributeError):
        setattr(problem, name, DesignSpace())


@pytest.fixture
def rosenbrock_lhs() -> tuple[Rosenbrock, dict[str, ndarray]]:
    """The Rosenbrock problem after evaluation and its start point."""
    problem = Rosenbrock()
    problem.add_observable(ArrayFunction(sum, name="obs"))
    problem.add_constraint(
        ArrayFunction(sum, name="cstr"), constraint_type=problem.ConstraintType.INEQ
    )
    start_point = problem.input_space.get_current_value(as_dict=True)
    execute_algo(problem, algo_name="LHS", n_samples=3, algo_type="doe")
    return problem, start_point


def test_reset(rosenbrock_lhs) -> None:
    """Check the default behavior of OptimizationProblem.reset."""
    problem, start_point = rosenbrock_lhs
    original_functions = [
        problem.objective.original,
        *problem.constraints.get_originals(),
        *problem.observables.get_originals(),
        *problem.new_iter_observables.get_originals(),
    ]
    problem.reset()
    assert len(problem.database) == 0
    # The recording stays in place:
    # `bind_functions` rebuilds from the original functions,
    # so the next run installs its own wrappers anyway.
    assert id(problem.objective.original) != id(problem.objective)
    for key, val in problem.input_space.get_current_value(as_dict=True).items():
        assert (start_point[key] == val).all()

    functions = [
        problem.objective,
        *problem.constraints,
        *problem.observables,
        *problem.new_iter_observables,
    ]
    for func, original_func in zip(functions, original_functions, strict=False):
        assert id(func) != id(original_func)
        assert func.n_calls == 0
        assert original_func.n_calls == 0


def test_reset_database(rosenbrock_lhs) -> None:
    """Check OptimizationProblem.reset without database reset."""
    problem, _ = rosenbrock_lhs
    problem.reset(database=False)
    assert len(problem.database) == 3


def test_reset_current_iter(rosenbrock_lhs) -> None:
    """Check OptimizationProblem.reset without current_iter reset."""
    problem, _ = rosenbrock_lhs
    problem.reset(current_iter=False)
    assert len(problem.database) == 0


def test_reset_design_space(rosenbrock_lhs) -> None:
    """Check OptimizationProblem.reset without design_space reset."""
    problem, start_point = rosenbrock_lhs
    problem.reset(input_space=False)
    for key, val in problem.input_space.get_current_value(as_dict=True).items():
        assert (start_point[key] != val).any()


def test_reset_functions(rosenbrock_lhs) -> None:
    """Check OptimizationProblem.reset without reset the number of function calls."""
    problem, _ = rosenbrock_lhs
    problem.reset(function_calls=False)
    assert problem.objective.n_calls == 3


def test_reset_wo_current_value() -> None:
    """Check OptimizationProblem.reset when the default design value is missing."""
    design_space = DesignSpace()
    design_space.add_real_variable("x")
    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(lambda x: x, name="obj")
    problem.input_space.set_current_value({"x": array([0.0])})
    problem.reset()
    assert problem.input_space.get_current_value(as_dict=True) == {}


def test_reset_keeps_the_wrappers(rosenbrock_lhs) -> None:
    """Check that OptimizationProblem.reset leaves the recording in place.

    `bind_functions` rebuilds from the original functions,
    so a run after a reset installs its own wrappers anyway.
    """
    problem, _ = rosenbrock_lhs
    problem.reset()
    assert id(problem.objective) != id(problem.objective.original)
    functions = [
        problem.objective,
        *problem.constraints,
        *problem.observables,
        *problem.new_iter_observables,
    ]
    nonproc_functions = [
        problem.objective.original,
        *problem.constraints.get_originals(),
        *problem.observables.get_originals(),
        *problem.new_iter_observables.get_originals(),
    ]
    for func, nonproc_func in zip(functions, nonproc_functions, strict=False):
        assert id(func) != id(nonproc_func)

    assert problem.objective.original is not None
    assert len(tuple(problem.constraints.get_originals())) == len(problem.constraints)
    assert len(tuple(problem.observables.get_originals())) == len(problem.observables)
    assert len(tuple(problem.new_iter_observables.get_originals())) == len(
        problem.new_iter_observables
    )


def test_function_string_representation_from_hdf() -> None:
    """Check the string representation of a function when importing a HDF5 file.

    The commented code is the one used for creating the HDF5 file.
    """
    # design_space = DesignSpace()
    # design_space.add_real_variable("x0", lower_bound=0.0, upper_bound=1.0, value=0.5)
    # design_space.add_real_variable("x1", lower_bound=0.0, upper_bound=1.0, value=0.5)
    # problem = OptimizationProblem(design_space)
    # problem.objective = ArrayFunction(
    #     lambda x: x[0] + x[1], name="f", input_names=["x0", "x1"]
    # )
    # problem.constraints.append(
    #     ArrayFunction(
    #         lambda x: x[0] + x[1],
    #         name="g",
    #         input_names=["x0", "x1"],
    #         f_type=ArrayFunction.ConstraintType.INEQ,
    #     )
    # )
    # problem.to_hdf("opt_problem_to_check_string_representation.hdf5")
    new_problem = OptimizationProblem.from_hdf(
        dirname / "opt_problem_to_check_string_representation.hdf5"
    )
    assert str(new_problem.objective) == "f(x0, x1)"
    assert str(new_problem.constraints[0]) == "g(x0, x1) <= 0.0"


@pytest.mark.parametrize(("name", "dimension"), [("f", 1), ("g", 1), ("h", 2)])
def test_get_function_dimension(constrained_problem, name, dimension) -> None:
    """Check the output dimension of a problem function."""
    assert constrained_problem.get_function_dimension(name) == dimension


def test_get_function_dimension_unknown(constrained_problem, snapshot) -> None:
    """Check the output dimension of an unknown problem function."""
    with assert_exception(ValueError, snapshot):
        constrained_problem.get_function_dimension("unknown")


@pytest.fixture
def design_space() -> mock.Mock:
    """A design space."""
    # The mock is specced so that it passes for a design space,
    # which an OptimizationProblem requires.
    design_space = mock.Mock(spec=DesignSpace)
    design_space.get_current_x = mock.Mock()
    return design_space


@pytest.fixture
def function() -> mock.Mock:
    """A function."""
    function = mock.Mock()
    function.evaluate = mock.MagicMock(return_value=1.0)
    function.name = "f"
    return function


@pytest.mark.parametrize("expects_normalized", [(True,), (False,)])
def test_get_function_dimension_no_dim(
    function, design_space, expects_normalized
) -> None:
    """Check the implicitly defined output dimension of a problem function."""
    function.dim = 0
    function.expects_normalized_inputs = expects_normalized
    design_space.has_current_value = mock.Mock(return_value=True)
    problem = OptimizationProblem(design_space)
    problem.objective = function
    design_space.get_current_value = mock.Mock()
    assert problem.get_function_dimension(function.name) == 1
    if expects_normalized:
        design_space.get_current_value.assert_called_once()
    else:
        design_space.get_current_value.assert_not_called()
        assert design_space.get_current_value.call_count == 2


def test_get_function_dimension_unavailable(function, design_space, snapshot) -> None:
    """Check the unavailable output dimension of a problem function."""
    function.dim = 0
    design_space.has_current_value = False
    problem = OptimizationProblem(design_space)
    problem.objective = function
    with assert_exception(RuntimeError, snapshot):
        problem.get_function_dimension(function.name)


@pytest.mark.parametrize("categorize", [True, False])
@pytest.mark.parametrize("export_gradients", [True, False])
def test_dataset_missing_values(categorize, export_gradients) -> None:
    """Test the export of a database with missing values to a dataset.

    Args:
        categorize: If True, remove the non-feasible points from
                the data.
        export_gradients: If True, export the gradient to the dataset.
    """
    problem = Power2()
    # Add a complete evaluation.
    problem.database.store(
        np.array([1.0, 1.0, 1.0]),
        {
            "pow2": 3.0,
            "design norm": 1.7320508075688772,
            "@pow2": array([2.0, 2.0, 2.0]),
        },
    )
    # Add a point with missing values.
    problem.database.store(np.array([-1.0, -1.0, -1.0]), {})
    # Add a complete evaluation.
    problem.database.store(
        np.array([-1.77635684e-15, 1.33226763e-15, 4.44089210e-16]),
        {
            "pow2": 5.127595883936577e-30,
            "design norm": 2.2644195468014703e-15,
            "@pow2": array([-3.55271368e-15, 2.66453526e-15, 8.88178420e-16]),
        },
    )
    # Add one evaluation with complete function data but missing gradient.
    problem.database.store(np.array([0.0, 0.0, 0.0]), {"pow2": 0.0, "design norm": 0.0})
    # Another point with missing values.
    problem.database.store(np.array([0.5, 0.5, 0.5]), {})
    # Export to a dataset.
    dataset = problem.to_dataset(
        categorize=categorize, export_gradients=export_gradients
    )
    # Check that the missing values are exported as NaN.
    if categorize:
        if export_gradients:
            assert (
                dataset.get_view(
                    group_names=dataset.objective_group, indices=4
                ).to_numpy()
                == np.array([[0.0]])
            ).all()
            assert (
                dataset
                .get_view(group_names="gradients", indices=4)
                .isnull()
                .to_numpy()
                .all()
            )

        else:
            assert (
                dataset
                .get_view(group_names=dataset.objective_group, indices=2)
                .isnull()
                .to_numpy()
                .all()
            )

    elif export_gradients:
        assert array_equal(
            dataset.get_view(group_names="parameters", indices=3).to_numpy()[0, :],
            np.array([0.0, 0.0, 0.0, 0.0, 0.0, np.nan, np.nan, np.nan]),
            equal_nan=True,
        )

    else:
        assert array_equal(
            dataset.get_view(group_names="parameters", indices=4).to_numpy()[0, :],
            np.array([0.5, 0.5, 0.5, np.nan, np.nan]),
            equal_nan=True,
        )


@pytest.fixture
def problem_for_evaluate_observable_jacobian() -> OptimizationProblem:
    """An optimization problem to check the setting evaluate_observable_jacobian."""
    design_space = DesignSpace()
    design_space.add_real_variable("x", lower_bound=0.0, upper_bound=1.0, value=0.0)

    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(
        lambda x: 1 - x, name="f", jac=lambda x: array([[-1.0]])
    )
    problem.add_constraint(
        ArrayFunction(
            lambda x: x - 0.5,
            name="c",
            f_type=ArrayFunction.ConstraintType.INEQ,
            jac=lambda x: array([[1.0]]),
        )
    )
    problem.add_observable(
        ArrayFunction(lambda x: x, name="o", jac=lambda x: array([[1.0]]))
    )
    return problem


@pytest.mark.parametrize(
    "options",
    [
        {"algo_name": "SLSQP", "algo_type": "opt", "max_iter": 1},
        {"algo_name": "PYDOE_FULLFACT", "algo_type": "doe", "n_samples": 1},
    ],
)
@pytest.mark.parametrize("evaluate_observable_jacobian", [True, False])
@pytest.mark.parametrize("store_jacobian", [True, False])
def test_jabobian_in_database(
    problem_for_evaluate_observable_jacobian,
    options,
    evaluate_observable_jacobian,
    store_jacobian,
) -> None:
    """Check the Jacobian matrices in the database.

    They depend on the settings evaluate_observable_jacobian and store_jacobian.
    """
    problem_for_evaluate_observable_jacobian.reset()
    execute_algo(
        problem_for_evaluate_observable_jacobian,
        evaluate_observable_jacobian=evaluate_observable_jacobian,
        store_jacobian=store_jacobian,
        **options,
    )
    database = problem_for_evaluate_observable_jacobian.database
    function_names = database.get_function_names(False)
    assert ("@o" in function_names) is (evaluate_observable_jacobian and store_jacobian)
    store_f_and_c = store_jacobian and options["algo_name"] == "SLSQP"
    assert ("@f" in function_names) is store_f_and_c
    assert ("@c" in function_names) is store_f_and_c


def test_presence_observables_hdf_file(pow2_problem, tmp_wd) -> None:
    """Check if the observables can be retrieved in an HDF file after export and
    import.
    """
    # Add observables to the optimization problem.
    obs1 = ArrayFunction(norm, name="design norm")
    pow2_problem.add_observable(obs1)
    obs2 = ArrayFunction(sum, name="sum")
    pow2_problem.add_observable(obs2)

    optimization_library_factory.execute(pow2_problem, settings=SLSQP_Settings())

    # Export and import the optimization problem.
    file_path = "power2.h5"
    pow2_problem.to_hdf(file_path)
    imp_pb = OptimizationProblem.from_hdf(file_path)

    # Check the set of observables.
    # Assuming that two functions are equal if they have the same name.
    exp_obs_names = {obs.name for obs in pow2_problem.observables}
    imp_obs_names = {obs.name for obs in imp_pb.observables}
    assert exp_obs_names == imp_obs_names


@pytest.mark.parametrize(
    ("input_values", "expected"),
    [
        ((), array([[1.0], [2.0]])),
        (array([[1.0], [2.0], [1.0]]), array([[1.0], [2.0], [1.0]])),
    ],
)
def test_export_to_dataset(input_values, expected) -> None:
    """Check the export of the database."""
    design_space = DesignSpace()
    design_space.add_real_variable("dv")

    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(lambda x: x * 2, name="obj")
    problem.add_constraint(
        ArrayFunction(
            lambda x: x * 3, name="cstr", f_type=ArrayFunction.ConstraintType.INEQ
        )
    )

    algo = CustomDOE()
    algo.execute(
        problem, settings=CustomDOE_Settings(samples=array([[1.0], [2.0], [1.0]]))
    )

    dataset = problem.to_dataset(input_values=input_values)

    assert dataset.misc["input_space"] == design_space
    assert id(dataset.misc["input_space"]) != id(design_space)

    assert_equal(dataset.get_view(variable_names="dv").to_numpy(), expected)
    assert_equal(dataset.get_view(variable_names="obj").to_numpy(), expected * 2)
    assert_equal(dataset.get_view(variable_names="cstr").to_numpy(), expected * 3)


def test_export_to_dataset_with_grouped_functions():
    """Check that functions are properly grouped."""
    problem = Power2()
    optimization_library_factory.execute(problem, settings=SLSQP_Settings())
    dataset = problem.to_dataset()

    groups = [
        OptimizationDataset.equality_constraint_group,
        OptimizationDataset.inequality_constraint_group,
        OptimizationDataset.objective_group,
        OptimizationDataset.design_group,
    ]

    assert groups.sort() == dataset.group_names.sort()

    assert "ineq1" in dataset.get_variable_names(
        group_name=OptimizationDataset.inequality_constraint_group
    )
    assert "ineq2" in dataset.get_variable_names(
        group_name=OptimizationDataset.inequality_constraint_group
    )
    assert "eq" in dataset.get_variable_names(
        group_name=OptimizationDataset.equality_constraint_group
    )
    assert "pow2" in dataset.get_variable_names(
        group_name=OptimizationDataset.objective_group
    )


@pytest.mark.skip("Input names are sorted.")
@pytest.mark.parametrize("name", ["a", "c"])
def test_export_to_dataset_input_names_order(name) -> None:
    """Check that the order of the input names is not changed in the dataset."""
    design_space = DesignSpace()
    design_space.add_real_variable("b")
    design_space.add_real_variable(name)

    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(lambda x: x[0] + x[1], name="obj")

    algo = CustomDOE()
    algo.execute(problem, samples=array([[1.0, 1.0], [2.0, 2.0]]))

    dataset = problem.to_dataset()
    assert dataset.get_variable_names("design_parameters") == ["b", name]


@pytest.fixture(scope="module")
def problem_with_complex_value() -> OptimizationProblem:
    """A problem using a design space with a real variable whose value is complex."""
    design_space = DesignSpace()
    design_space.add_real_variable("x")
    design_space.set_current_value({"x": array([1.0 + 0j])})
    return OptimizationProblem(design_space)


@pytest.mark.parametrize(
    ("cast_to_real", "as_dict", "x0"),
    [
        (False, False, [1.0 + 0j]),
        (False, True, {"x": 1.0 + 0j}),
        (True, False, [1.0]),
        (True, True, {"x": [1.0]}),
    ],
)
def test_get_x0_normalized_complex(
    problem_with_complex_value, cast_to_real, as_dict, x0
) -> None:
    """Check the getting of a normalized complex initial value."""
    assert_equal(
        problem_with_complex_value.design_space.get_current_value(
            complex_to_real=cast_to_real, as_dict=as_dict, normalize=True
        ),
        x0,
    )


def test_objective_name() -> None:
    """Check the name of the objective."""
    problem = OptimizationProblem(DesignSpace())
    problem.objective = ArrayFunction(lambda x: x, name="f")
    assert problem.standardized_objective_name == "f"
    assert problem.objective_name == "f"
    problem.minimize_objective = False
    assert problem.standardized_objective_name == "-f"
    assert problem.objective_name == "f"


@pytest.mark.parametrize(
    "cstr_type", [ArrayFunction.ConstraintType.EQ, ArrayFunction.FunctionType.INEQ]
)
@pytest.mark.parametrize("has_default_name", [False, True])
@pytest.mark.parametrize(
    ("value", "positive", "name"),
    [
        (0.0, False, "c"),
        (0.0, True, "-c"),
        (1.0, True, "-[c-1.0]"),
        (-1.0, True, "-[c+1.0]"),
        (1.0, False, "[c-1.0]"),
        (-1.0, False, "[c+1.0]"),
    ],
)
def test_original_to_current_names(
    has_default_name, value, positive, cstr_type, name
) -> None:
    """Check the name of a constraint."""
    problem = OptimizationProblem(DesignSpace())
    original_name = "c"
    constraint_function = ArrayFunction(lambda x: x, name=original_name)
    constraint_function.has_default_name = has_default_name
    problem.add_constraint(
        constraint_function,
        value=value,
        positive=positive,
        constraint_type=cstr_type,
    )
    cstr_name = problem.constraints[0].name

    assert problem.constraints.original_to_current_names[original_name] == [cstr_name]

    if has_default_name:
        assert cstr_name == name
    else:
        assert cstr_name == "c"


def test_original_to_current_names_with_aggregation() -> None:
    """Check the name of the constraints when some are aggregated."""
    problem = OptimizationProblem(DesignSpace())
    nb_constr = 5
    for i in range(nb_constr):
        original_name = f"c{i}"
        problem.add_constraint(
            ArrayFunction(lambda x: x, name=original_name),
            constraint_type=ArrayFunction.FunctionType.INEQ,
        )

    idx_aggr = [0, 3]
    for i in idx_aggr:
        problem.constraints.aggregate(
            i, method=OptimizationProblem.AggregationFunction.MAX
        )

    for i in range(nb_constr):
        name = f"c{i}"
        if i in idx_aggr:
            assert problem.constraints.original_to_current_names[name] == [f"max_c{i}"]
        else:
            assert problem.constraints.original_to_current_names[name] == [name]


def test_observables_normalization(sellar_with_2d_array, sellar_disciplines) -> None:
    """Test that the observables are called at each iteration."""
    design_space = DesignSpace()
    design_space.add_real_variable("x_1", lower_bound=0.0, upper_bound=10.0, value=1.0)
    design_space.add_real_variable(
        "x_shared",
        2,
        lower_bound=(-10.0, 0.0),
        upper_bound=(10.0, 10.0),
        value=(4.0, 3.0),
    )
    scenario = create_scenario(
        sellar_disciplines,
        "obj",
        design_space,
        formulation_name="MDF",
    )
    scenario.add_constraint("c_1", constraint_type=scenario.ConstraintType.INEQ)
    scenario.add_constraint("c_2", constraint_type=scenario.ConstraintType.INEQ)
    scenario.add_observable("y_1")
    scenario.execute(SLSQP_Settings(max_iter=3))
    total_iter = len(scenario.formulation.problem.database)
    n_obj_eval = scenario.formulation.problem.database.get_function_history("y_1").size
    n_obs_eval = scenario.formulation.problem.database.get_function_history("obj").size
    assert total_iter == n_obj_eval == n_obs_eval


def test_observable_cannot_be_added_twice(caplog) -> None:
    """Check that an observable cannot be added twice."""
    problem = OptimizationProblem(DesignSpace())
    problem.add_observable(ArrayFunction(lambda x: x, name="obs"))
    problem.add_observable(ArrayFunction(lambda x: x, name="obs"))
    assert "WARNING" in caplog.text
    assert 'The optimization problem already observes "obs".' in caplog.text
    assert len(problem.observables) == 1


def test_repr_constraint_linear_lower_ineq() -> None:
    """Check the representation of a linear lower inequality-constraint."""
    design_space = DesignSpace()
    design_space.add_real_variable("x", 2)
    problem = OptimizationProblem(design_space)
    problem.objective = LinearFunction(array([1, 2]), "f")
    problem.add_constraint(
        LinearFunction(
            array([[0, 1], [2, 3], [4, 5]]),
            "g",
            value_at_zero=array([6, 7, 8]),
        ),
        positive=True,
        constraint_type=LinearFunction.ConstraintType.INEQ,
    )
    assert str(problem) == (
        """Optimization problem:
   minimize f(x[0], x[1]) = x[0] + 2.00e+00*x[1]
   with respect to x
   under the inequality constraints
      g(x[0], x[1]): [ 0.00e+00  1.00e+00][x[0]] + [ 6.00e+00] >= 0.0
                     [ 2.00e+00  3.00e+00][x[1]]   [ 7.00e+00]
                     [ 4.00e+00  5.00e+00]         [ 8.00e+00]"""
    )


def test_get_original_observable(pow2_problem) -> None:
    """Check the accessor to an original observable."""
    function = ArrayFunction(None, name="f")
    pow2_problem.add_observable(function)
    assert pow2_problem.observables.get_from_name(function.name) is function


def test_get_recorded_observable(pow2_problem) -> None:
    """Check the accessor to a recorded observable."""
    function = ArrayFunction(None, name="f")
    pow2_problem.add_observable(function)
    pow2_problem.bind_functions()
    assert (
        pow2_problem.observables.get_from_name(function.name)
        is pow2_problem.observables[-1]
    )


def test_get_missing_observable(constrained_problem, snapshot) -> None:
    """Check the accessor to a missing observable."""
    with assert_exception(ValueError, snapshot):
        constrained_problem.observables.get_from_name("missing_observable_name")


@pytest.mark.parametrize("name", ["obj", "cstr"])
def test_execute_twice(problem_executed_twice, name) -> None:
    """Check that the second evaluations of an OptimizationProblem works."""
    assert len(problem_executed_twice.database.get_function_history(name)) == 2


def test_avoid_complex_in_dataset() -> None:
    """Check that exporting database to dataset casts complex numbers to real."""
    design_space = DesignSpace()
    design_space.add_real_variable("x", lower_bound=0.0, upper_bound=1.0)

    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(
        lambda x: array([0j]), name="f", jac=lambda x: array([[0j]])
    )
    problem.bind_functions()
    output_functions, jacobian_functions = problem.get_functions(jacobian_names=())
    problem.evaluate_functions(
        array([0.25 + 0j]),
        output_functions=output_functions,
        jacobian_functions=jacobian_functions,
    )
    dataset = problem.to_dataset(export_gradients=True)
    for name in ["@f", "f", "x"]:
        assert dataset.get_view(variable_names=name).to_numpy().dtype.kind == "f"


@pytest.mark.parametrize(
    "cstr_type", [ArrayFunction.ConstraintType.EQ, ArrayFunction.ConstraintType.INEQ]
)
@pytest.mark.parametrize(
    ("is_feasible", "violation", "cstr"),
    [
        (False, float("inf"), [float("NaN")]),
        (True, 0.0, [0.0, 0.0]),
        (True, 0.0, [1.0, 1.0]),
        (False, 0.01, [1.0, 1.1]),
        (False, 4.0, [3.0, 0.0]),
        (False, 13.0, [3.0, 4.0]),
    ],
)
def test_check_design_point_is_feasible(
    cstr_type, is_feasible, violation, cstr
) -> None:
    """Test check_design_point_is_feasible."""
    design_space = DesignSpace()
    design_space.add_real_variable("x", lower_bound=0.0, upper_bound=1.0, value=0.5)

    problem = OptimizationProblem(design_space)
    problem.tolerances.inequality = 1
    problem.tolerances.equality = 1
    problem.objective = ArrayFunction(lambda x: x, name="obj")
    problem.add_constraint(
        ArrayFunction(lambda x: x, name="cstr"), constraint_type=cstr_type
    )

    x_vect = array([1.0])
    problem.database.store(x_vect, {"obj": array([1]), "cstr": array(cstr)})
    assert problem.history.check_design_point_is_feasible(x_vect) == pytest.approx((
        is_feasible,
        violation,
    ))


def test_is_mono_objective_without_objective(snapshot) -> None:
    """Check that the dimension of a missing objective cannot be determined.

    Args:
        snapshot: Fixture to compare the error message with a snapshot.
    """
    design_space = create_design_space()
    design_space.add_real_variable("x")
    with assert_exception(ValueError, snapshot):
        OptimizationProblem(design_space).is_mono_objective  # noqa: B018


@pytest.mark.parametrize("reverse_constraints", [False, True])
def test_check_design_point_is_feasible_missing_constraint(
    reverse_constraints,
) -> None:
    """Check that a design point missing a constraint value is infeasible.

    A design point missing the value of a constraint used to be considered
    feasible with a violation measure computed only from the constraints
    evaluated before the missing one, so the result depended on the order in
    which the constraints were added to the problem: this must not happen
    whatever that order.
    """
    design_space = DesignSpace()
    design_space.add_variable("x", lower_bound=0.0, upper_bound=1.0, value=0.5)

    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(lambda x: x, name="obj")
    names = ["cstr1", "cstr2"]
    if reverse_constraints:
        names.reverse()
    for name in names:
        problem.add_constraint(
            ArrayFunction(lambda x: x, name=name),
            constraint_type=ArrayFunction.ConstraintType.INEQ,
        )

    x_vect = array([1.0])
    # cstr1 would be satisfied on its own, but cstr2 is missing altogether.
    problem.database.store(x_vect, {"obj": array([1]), "cstr1": array([-1.0])})
    assert problem.history.check_design_point_is_feasible(x_vect) == (False, inf)


def test_is_multi_objective(snapshot) -> None:
    assert not BinhKorn().is_mono_objective

    design_space = create_design_space()
    design_space.add_real_variable("x")
    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(lambda x: array([x, x]), name="two")
    with assert_exception(ValueError, snapshot):
        problem.is_mono_objective  # noqa: B018

    problem.objective.evaluate(1.0)
    assert not problem.is_mono_objective

    problem.objective.dim = 0
    with assert_exception(ValueError, snapshot):
        problem.is_mono_objective  # noqa: B018

    problem.objective.output_names = ["x", "x"]
    assert not problem.is_mono_objective


def test_optimization_result_save_nested_dict(tmp_wd) -> None:
    """Check that the nested dictionaries of OptimizationResult are correctly saved."""
    problem = Power2()
    execute_algo(problem, algo_name="SLSQP")
    problem.to_hdf("problem.hdf5")
    x_0_as_dict = problem.solution.x_0_as_dict
    x_opt_as_dict = problem.solution.x_opt_as_dict
    problem = OptimizationProblem.from_hdf("problem.hdf5")
    assert compare_dict_of_arrays(x_0_as_dict, problem.solution.x_0_as_dict)
    assert compare_dict_of_arrays(x_opt_as_dict, problem.solution.x_opt_as_dict)


def test_projected_optimum_save_and_read(tmp_wd) -> None:
    """Check that `x_opt_projected_as_dict` survives a round trip through HDF.

    A relaxed integer run projects its optimum onto the declared domain,
    so `x_opt` and `x_opt_projected` differ;
    `from_hdf` must restore the latter too.
    """
    design_space = DesignSpace()
    design_space.add_integer_variable("x", lower_bound=0, upper_bound=10, value=1)
    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(
        lambda x: array([(x[0] - 3.4) ** 2]),
        name="f",
        jac=lambda x: array([[2.0 * (x[0] - 3.4)]]),
    )
    execute_algo(problem, algo_name="SLSQP", relax_integer_variables=True, max_iter=10)
    x_opt_projected_as_dict = problem.solution.x_opt_projected_as_dict
    assert not compare_dict_of_arrays(
        x_opt_projected_as_dict, problem.solution.x_opt_as_dict
    )

    problem.to_hdf("problem.hdf5")
    problem = OptimizationProblem.from_hdf("problem.hdf5")
    assert compare_dict_of_arrays(
        x_opt_projected_as_dict, problem.solution.x_opt_projected_as_dict
    )


def test_projected_optimum_does_not_overwrite_x_opt(tmp_wd) -> None:
    """Check that projecting the optimum does not modify `x_opt` in place.

    A space with a discrete variable and no integer one takes `round_vect`
    down the branch that returns its input untouched, so the projection used
    to snap the discrete component into `x_opt` itself; `x_opt` must keep its
    relaxed value, and only `x_opt_projected` holds a choice.
    """
    design_space = DesignSpace()
    design_space.add_real_variable("x", lower_bound=-10.0, upper_bound=10.0, value=1.0)
    design_space.add_discrete_variable("d", [1, 3, 8], value=3)
    problem = OptimizationProblem(design_space)
    # `6.5` sits closer to the choice `8` than to `3`, and is not a choice itself.
    problem.objective = ArrayFunction(
        lambda xd: array([(xd[1] - 6.5) ** 2 + xd[0] ** 2]),
        name="f",
        jac=lambda xd: array([[2.0 * xd[0], 2.0 * (xd[1] - 6.5)]]),
    )
    result = execute_algo(
        problem, algo_name="SLSQP", relax_discrete_variables=True, max_iter=10
    )

    # The relaxed optimum is not a choice: it is not overwritten by the projection.
    assert result.x_opt[1] not in design_space.variables["d"].choices
    assert_allclose(result.x_opt[1], 6.5, atol=1e-2)
    # The projected optimum holds a choice, the nearest one, `8`.
    assert result.x_opt_projected[1] == 8
    assert_allclose(result.f_opt_projected, array([2.25]))
    assert result.is_feasible_projected
    # Evaluating the projection is not recorded in the database,
    # so it stays aligned with `result.x_opt`, the point the algorithm
    # actually stopped at.
    assert result.x_opt_projected not in problem.database


@pytest.mark.parametrize(
    ("hdf_node_path", "expected"), [("", ""), ("node_name", " at node node_name")]
)
def test_to_from_hdf_log(pow2_problem, caplog, tmp_wd, hdf_node_path, expected):
    """Check log when using to_hdf and from_hdf."""
    file_path = "problem.hdf5"
    caplog.set_level("DEBUG", logger="gemseo.core.problem.evaluation")
    pow2_problem.to_hdf(file_path, hdf_node_path=hdf_node_path)
    pow2_problem.from_hdf(file_path, hdf_node_path=hdf_node_path)
    assert caplog.record_tuples[0] == (
        "gemseo.core.problem.evaluation",
        10,
        "Exporting the evaluation problem to the file problem.hdf5" + expected,
    )
    assert caplog.record_tuples[1] == (
        "gemseo.optimization.problem",
        20,
        "Importing the optimization problem from the file problem.hdf5" + expected,
    )


def test_hdf_node_path(pow2_problem, tmp_wd):
    """Check the importation/exportation in a specific node."""
    file_name = "test_hdf_node.hdf5"
    node = "problem_node"
    problem = pow2_problem
    function_names = problem.function_names
    desvar_names = tuple(problem.input_space.variables)
    problem.to_hdf(file_name, hdf_node_path=node)

    # Should fail : no opt_problem saved at the root
    with pytest.raises(KeyError):
        OptimizationProblem.from_hdf(file_name)

    # Should fail: node doesn't exist
    with pytest.raises(KeyError):
        OptimizationProblem.from_hdf(file_name, hdf_node_path="wrong_node")

    # Should succeed : check if functions and design variables are correct
    imp_prob = OptimizationProblem.from_hdf(file_name, hdf_node_path=node)
    assert_equal(imp_prob.function_names, function_names)
    assert_equal(tuple(imp_prob.design_space.variables), desvar_names)

    # Test saving options in nested dict form
    execute_algo(
        problem,
        algo_name="Augmented_Lagrangian_Order_0",
        sub_algorithm_settings=SLSQP_Settings(eq_tolerance=1e-1),
    )
    problem.to_hdf(file_name, hdf_node_path=node)

    # Test import
    # Should succeed : check if functions and design variables are correct
    imp_prob = OptimizationProblem.from_hdf(file_name, hdf_node_path=node)
    assert_equal(imp_prob.function_names, function_names)
    assert_equal(tuple(imp_prob.design_space.variables), desvar_names)


def test_repr_html():
    """Check the string and HTML representation of an optimization problem."""
    problem = Power2()
    assert (
        repr(problem)
        == str(problem)
        == """Optimization problem:
   minimize pow2(x) = x[0]**2 + x[1]**2 + x[2]**2
   with respect to x
   under the equality constraints
      eq(x): 0.9 - x[2]**3 = 0.0
   under the inequality constraints
      ineq1(x): 0.5 - x[0]**3 <= 0.0
      ineq2(x): 0.5 - x[1]**3 <= 0.0"""
    )
    assert problem._repr_html_() == repr_html_wrapper.format(
        "Optimization problem:<br/>"
        "<ul>"
        "<li>minimize pow2(x) = x[0]**2 + x[1]**2 + x[2]**2</li>"
        "<li>with respect to x</li>"
        "<li>under the equality constraints"
        "<ul>"
        "<li>eq(x): 0.9 - x[2]**3 = 0.0</li>"
        "</ul>"
        "</li>"
        "<li>under the inequality constraints"
        "<ul>"
        "<li>ineq1(x): 0.5 - x[0]**3 &lt;= 0.0</li>"
        "<li>ineq2(x): 0.5 - x[1]**3 &lt;= 0.0</li>"
        "</ul>"
        "</li>"
        "</ul>"
    )


@pytest.mark.parametrize("minimize", [True, False])
def test_minimize_objective(pow2_problem, minimize) -> None:
    """Test the minimize objective setter."""
    initial_minimize = pow2_problem.minimize_objective
    x_0 = np.ones(3)
    f_0 = pow2_problem.objective.evaluate(x_0)

    pow2_problem.minimize_objective = minimize
    f_1 = pow2_problem.objective.evaluate(x_0)

    assert pow2_problem.minimize_objective == minimize

    if initial_minimize == minimize:
        assert f_0 == f_1
    else:
        assert f_0 == -f_1


def test_reformulate_with_slack_variables(constrained_problem) -> None:
    """Test the reformulation of the optimization problem with slack variables."""
    reformulated_problem = (
        constrained_problem.get_reformulated_problem_with_slack_variables()
    )
    assert (
        len(tuple(reformulated_problem.constraints.get_inequality_constraints())) == 0
    )
    assert (
        reformulated_problem.input_space.dimension
        == constrained_problem.input_space.dimension
        + next(constrained_problem.constraints.get_inequality_constraints()).dim
    )
    assert len(
        tuple(reformulated_problem.constraints.get_equality_constraints())
    ) == len(tuple(constrained_problem.constraints.get_equality_constraints())) + len(
        tuple(constrained_problem.constraints.get_inequality_constraints())
    )


def test_reformulate_with_slack_variables_substring_design_variable_name() -> None:
    """Check the slack variable of a constraint is not confused with a design variable.

    The slack variable of the inequality constraint "g" is named
    "slack_variable_g", and the design variable "s" is a substring of that name.
    Before the fix, the design variable "s" was wrongly treated as part of the
    slack variable when building the correction term, so the reformulated
    equality constraint g(x) - slack_variable_g spuriously varied with "s".
    """
    design_space = DesignSpace()
    design_space.add_real_variable("s", value=0.0)
    design_space.add_real_variable("x", value=1.0)
    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(lambda v: v.sum(), name="f", jac=lambda v: [1, 1])
    problem.add_constraint(
        ArrayFunction(operator.itemgetter(1), name="g", jac=lambda _: [0, 1], dim=1),
        constraint_type=problem.ConstraintType.INEQ,
    )

    reformulated_problem = problem.get_reformulated_problem_with_slack_variables()
    equality_constraint = next(
        iter(reformulated_problem.constraints.get_equality_constraints())
    )

    # The design variable "s", the design variable "x" and the slack variable
    # "slack_variable_g" are at indices 0, 1 and 2 respectively.
    value_1 = np.array([0.0, 1.0, 0.0])
    value_2 = np.array([5.0, 1.0, 0.0])
    assert equality_constraint.evaluate(value_1) == equality_constraint.evaluate(
        value_2
    )
    assert_array_equal(equality_constraint.jac(value_1), [0.0, 1.0, -1.0])


@pytest.fixture
def problem_with_slack_variables() -> OptimizationProblem:
    """A problem with a vector and a scalar inequality constraint, with slack variables.

    Its design vector is the concatenation of
    `x`, `slack_variable_g` and `slack_variable_h`.
    """
    design_space = DesignSpace()
    design_space.add_real_variable("x", size=2, value=0.5)
    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(lambda x: x @ x, "f", jac=lambda x: 2 * x)
    problem.add_constraint(
        ArrayFunction(lambda x: x - 0.2, "g", jac=lambda x: np.eye(2)),
        constraint_type=problem.ConstraintType.INEQ,
    )
    problem.add_constraint(
        ArrayFunction(lambda x: x.sum(), "h", jac=lambda x: ones(2)),
        constraint_type=problem.ConstraintType.INEQ,
    )
    return problem.get_reformulated_problem_with_slack_variables()


@pytest.mark.parametrize(
    ("index", "expected"), [(0, [0.4, 0.8]), (1, 1.6)], ids=["vector", "scalar"]
)
def test_reformulate_with_slack_variables_constraint_value(
    problem_with_slack_variables, index, expected
) -> None:
    """Check the value of a reformulated inequality constraint.

    Each component of the constraint is offset
    by the matching component of its slack variable.
    """
    constraint = problem_with_slack_variables.constraints[index]

    value = constraint.evaluate(array([0.5, 0.7, -0.1, -0.3, -0.4]))

    assert_allclose(value, expected)


@pytest.mark.parametrize(
    ("index", "expected"),
    [
        (0, [[1.0, 0.0, -1.0, 0.0, 0.0], [0.0, 1.0, 0.0, -1.0, 0.0]]),
        (1, [1.0, 1.0, 0.0, 0.0, -1.0]),
    ],
    ids=["vector", "scalar"],
)
def test_reformulate_with_slack_variables_constraint_jacobian(
    problem_with_slack_variables, index, expected
) -> None:
    """Check the Jacobian of a reformulated inequality constraint."""
    constraint = problem_with_slack_variables.constraints[index]

    jacobian = constraint.jac(array([0.5, 0.7, -0.1, -0.3, -0.4]))

    assert_array_equal(jacobian, expected)


def test_reformulate_with_slack_variables_objective_jacobian(
    problem_with_slack_variables,
) -> None:
    """Check that the Jacobian of the objective is zero for the slack variables."""
    objective = problem_with_slack_variables.objective

    jacobian = objective.jac(array([0.5, 0.7, -0.1, -0.3, -0.4]))

    assert_array_equal(jacobian, [1.0, 1.4, 0.0, 0.0, 0.0])


@pytest.fixture
def finite_difference_problem() -> OptimizationProblem:
    """A problem approximating its derivatives by finite differences.

    Its differentiation step and its constraint tolerances
    differ from the default ones.
    """
    design_space = DesignSpace()
    design_space.add_real_variable("x", lower_bound=-2.0, upper_bound=2.0, value=0.0)
    problem = OptimizationProblem(
        design_space,
        differentiation_method=OptimizationProblem.DifferentiationMethod.FINITE_DIFFERENCES,
        differentiation_step=1e-6,
    )
    problem.tolerances.equality = 1e-6
    problem.tolerances.inequality = 1e-7
    problem.objective = ArrayFunction(lambda x: (x[0] - 1.0) ** 2, "f")
    problem.add_constraint(
        ArrayFunction(lambda x: x - 0.5, "g"),
        constraint_type=problem.ConstraintType.INEQ,
    )
    return problem


def test_reformulate_with_slack_variables_settings(finite_difference_problem) -> None:
    """Check that the reformulated problem keeps the settings of the original one."""
    finite_difference_problem.parallel_differentiation = True
    finite_difference_problem.parallel_differentiation_options = {"n_processes": 2}

    problem = finite_difference_problem.get_reformulated_problem_with_slack_variables()

    assert (
        problem.differentiation_method
        == OptimizationProblem.DifferentiationMethod.FINITE_DIFFERENCES
    )
    assert problem.differentiation_step == 1e-6
    assert problem.parallel_differentiation
    assert problem.parallel_differentiation_options == {"n_processes": 2}
    assert problem.tolerances.equality == 1e-6
    assert problem.tolerances.inequality == 1e-7


def test_reformulate_with_slack_variables_finite_differences(
    finite_difference_problem,
) -> None:
    """Check that a gradient-based algorithm solves a reformulated problem.

    The original problem approximates its derivatives by finite differences.
    """
    problem = finite_difference_problem.get_reformulated_problem_with_slack_variables()

    result = execute_algo(problem, algo_name="SLSQP", max_iter=50)

    assert result.x_opt[0] == pytest.approx(0.5, abs=1e-6)


def test_reformulate_with_slack_variables_without_current_value(snapshot) -> None:
    """Check the error raised when the design space has no current value."""
    design_space = DesignSpace()
    design_space.add_real_variable("x")
    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(lambda x: x, "f")

    with assert_exception(ValueError, snapshot):
        problem.get_reformulated_problem_with_slack_variables()


@pytest.mark.parametrize("value", [0.5, None])
@pytest.mark.parametrize(
    "differentiation_method",
    [
        OptimizationProblem.DifferentiationMethod.FINITE_DIFFERENCES,
        OptimizationProblem.DifferentiationMethod.COMPLEX_STEP,
    ],
)
def test_no_initial_value_with_approximated_gradient(value, differentiation_method):
    """Check that gradient approximation works with and without current value."""
    design_space = DesignSpace()
    design_space.add_real_variable("x", lower_bound=0.0, upper_bound=1.0, value=value)
    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(lambda x: x**2, name="f")
    problem.differentiation_method = differentiation_method
    optimization_result = execute_algo(problem, algo_name="SLSQP", max_iter=100)
    assert_allclose(optimization_result.x_opt, 0, rtol=0, atol=1e-9)


@pytest.mark.parametrize("recording", [False, True])
def test_get_all_functions(recording):
    """Check get_all_functions."""
    problem = Rosenbrock()
    if recording:
        problem.bind_functions()

    functions = problem.functions
    assert functions == [
        problem.objective,
        *problem.constraints,
        *problem.observables,
    ]

    functions = problem.original_functions
    if recording:
        assert functions == [
            problem.objective.original,
            *problem.constraints.get_originals(),
            *problem.observables.get_originals(),
        ]
    else:
        assert functions == [
            problem.objective,
            *problem.constraints,
            *problem.observables,
        ]


def test_observables_setters():
    """Check that the observables setters work properly."""
    problem = EvaluationProblem(DesignSpace())
    f_type = ArrayFunction.FunctionType.OBS
    functions = [ArrayFunction(lambda x: x, name=name, f_type=f_type) for name in "fg"]
    problem.observables = functions
    problem.new_iter_observables = functions

    # Keep the previous lines
    # to check that observables and new_iter_observables are cleared.
    functions = [ArrayFunction(lambda x: x, name=name, f_type=f_type) for name in "hi"]
    problem.observables = functions
    problem.new_iter_observables = functions
    assert problem.observables._functions == functions
    assert problem.new_iter_observables._functions == functions


@pytest.mark.parametrize("output_name", ["x", "f"])
def test_evaluation_problem_to_dataset(output_name):
    """Check EvaluationProblem.to_dataset."""
    design_space = DesignSpace()
    design_space.add_real_variable("x", lower_bound=0.0, upper_bound=2.0)
    problem = EvaluationProblem(design_space)
    problem.add_observable(ArrayFunction(lambda x: 2 * x, name=output_name))
    problem.bind_functions()
    output_functions = problem.get_functions(observable_names=())[0]
    problem.evaluate_functions(
        array([1.0]),
        input_value_is_normalized=False,
        output_functions=output_functions or None,
    )
    problem.evaluate_functions(
        array([2.0]),
        input_value_is_normalized=False,
        output_functions=output_functions or None,
    )

    dataset = IODataset()
    dataset.add_input_variable("x", array([[1.0], [2.0]]))
    dataset.add_output_variable(output_name, array([[2.0], [4.0]]))
    assert_frame_equal(problem.to_dataset(), dataset)

    dataset = Dataset()
    if output_name == "f":
        dataset.add_variable("x", array([[1.0], [2.0]]))
        dataset.add_variable(output_name, array([[2.0], [4.0]]))
    else:
        dataset.add_variable("x", array([[1.0, 2.0], [2.0, 4.0]]))
        dataset.columns = MultiIndex.from_tuples(
            [("parameters", "x", 0), ("parameters", "x", 0)],
            names=["GROUP", "VARIABLE", "COMPONENT"],
        )
    assert_frame_equal(problem.to_dataset(categorize=False), dataset)


@pytest.fixture
def evaluation_problem() -> EvaluationProblem:
    """An evaluation problem."""
    design_space = DesignSpace()
    design_space.add_real_variable("x", lower_bound=0.0, upper_bound=1.0)
    problem = EvaluationProblem(design_space)
    problem.add_observable(
        ArrayFunction(lambda x: 2 * x, name="f", jac=lambda x: array([2.0]))
    )
    return problem


@pytest.mark.parametrize("input_value_is_normalized", [False, True])
@pytest.mark.parametrize(
    ("eval_jac", "eval_func"), [(False, True), (True, True), (True, False)]
)
def test_max_iter_reached_exception(
    evaluation_problem, input_value_is_normalized, eval_jac, eval_func
):
    """Check MaxIterReachedException."""
    CustomDOE().execute(
        evaluation_problem,
        settings=CustomDOE_Settings(
            samples=array([[0.1], [0.2], [0.3]]),
            normalize_design_space=input_value_is_normalized,
            eval_func=eval_func,
            eval_jac=eval_jac,
        ),
    )
    assert len(evaluation_problem.database) == 3


def test_stop_if_nan(evaluation_problem):
    """Check stop_if_nan when the functions carry no such check."""
    evaluation_problem.foo = ArrayFunction(lambda x: x, name="foo")
    evaluation_problem._function_names.append("foo")
    evaluation_problem.stop_if_nan = False
    assert not evaluation_problem.stop_if_nan
    assert not evaluation_problem._stop_if_nan


@pytest.mark.parametrize(
    ("jacobian_functions", "expected"),
    [
        ((Rosenbrock().objective,), {"rosen": array([-2.0, 0.0])}),
        ((), {"rosen": array([-2.0, 0.0])}),
        (None, {}),
    ],
)
def test_evaluate_jacobian_functions(jacobian_functions, expected):
    """Check the jacobian_functions argument of evaluate_functions."""
    data = Rosenbrock().evaluate_functions(jacobian_functions=jacobian_functions)[1]
    assert_equal(data, expected)


def test_database_setter_syncs_history(problem):
    """The OptimizationProblem setter keeps history.database in sync."""
    new_database = Database(input_space=problem.input_space)
    problem.database = new_database
    assert problem.history.database is new_database
