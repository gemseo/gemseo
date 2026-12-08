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
"""Tests for the mixed-integer maximization of a bivariate quadratic."""

from __future__ import annotations

import pytest
from numpy import array
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal

from gemseo.enum import VariableType
from gemseo.problem.optimization.analytic_bivariate_quadratic import (
    AnalyticBivariateQuadratic,
)
from gemseo.util.derivative.check.function import FunctionJacobianChecker


@pytest.fixture(scope="module")
def problem() -> AnalyticBivariateQuadratic:
    """The mixed-integer maximization of a bivariate quadratic."""
    return AnalyticBivariateQuadratic()


def test_design_space(problem) -> None:
    """Check the design space."""
    design_space = problem.design_space
    assert design_space.variables["x1"].type == VariableType.INTEGER
    assert design_space.variables["x2"].type == VariableType.REAL
    assert_array_equal(design_space.get_lower_bounds(), array([-5, -5]))
    assert_array_equal(design_space.get_upper_bounds(), array([5, 4]))
    assert_array_equal(design_space.get_current_value(), array([0, 0]))


def test_maximize_objective(problem) -> None:
    """Check that the objective is maximized."""
    assert not problem.minimize_objective


def test_solution(problem) -> None:
    """Check that the solution is the maximum of the objective."""
    x_opt, f_opt = problem.get_solution()
    assert_allclose(problem.objective.evaluate(x_opt), array([-f_opt]))


def test_jacobian(problem) -> None:
    """Check the analytical Jacobian of the objective."""
    assert FunctionJacobianChecker(problem.objective).check(
        array([1.0, 2.0]), atol=1e-6, rtol=1e-6, step=1e-7
    )
