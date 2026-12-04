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
"""Fixtures for the tests of the penalty drivers."""

from __future__ import annotations

import pytest
from numpy import array

from gemseo.core.function.array_function import ArrayFunction
from gemseo.optimization import OptimizationProblem
from gemseo.space import DesignSpace

from .helper import PenaltyDriver
from .helper import choices
from .helper import penalty_drivers


@pytest.fixture(params=penalty_drivers, ids=lambda driver: driver.name)
def penalty_driver(request) -> PenaltyDriver:
    """A penalty driver, so that the drivers are tested on the same problems."""
    return request.param


@pytest.fixture
def mixed_problem(request) -> OptimizationProblem:
    r"""A problem with integer, discrete and float variables.

    The objective is
    $(n - 3.4)^2 + (m_0 - 1.4)^2 + (m_1 - 6.7)^2 + (d - 3.6)^2 + (x - 0.3)^2$,
    minimized over the integers at $n = 3$ and $m = (1, 7)$,
    over the choices $\{1, 2, 5, 10\}$ at $d = 5$
    and over the reals at $x = 0.3$.

    Its differentiation method is the one passed by indirect parametrization,
    by default the Jacobian of the objective.
    """
    differentiation_method = getattr(
        request, "param", OptimizationProblem.DifferentiationMethod.USER
    )
    design_space = DesignSpace()
    design_space.add_integer_variable("n", lower_bound=0, upper_bound=10, value=1)
    design_space.add_integer_variable(
        "m", size=2, lower_bound=0, upper_bound=10, value=1
    )
    design_space.add_discrete_variable("d", choices=choices, value=1.0)
    design_space.add_real_variable("x", lower_bound=-2.0, upper_bound=2.0, value=0.0)
    problem = OptimizationProblem(
        design_space, differentiation_method=differentiation_method
    )
    target = array([3.4, 1.4, 6.7, 3.6, 0.3])
    jacobian = (
        (lambda x: 2 * (x - target)[None, :])
        if differentiation_method == OptimizationProblem.DifferentiationMethod.USER
        else None
    )
    problem.objective = ArrayFunction(
        lambda x: ((x - target) ** 2).sum(keepdims=True), name="f", jac=jacobian
    )
    return problem


@pytest.fixture
def constrained_mixed_problem() -> OptimizationProblem:
    r"""A problem with constraint and an integer, a discrete and a float variable.

    The cost $x^2 + n + 2d$ is minimized under the constraint $nd + x \geq 5$,
    with $x \in [0, 3]$ real, $n \in \{0, \dots, 5\}$ integer
    and $d \in \{0.5, 1, 1.5, 2.5, 4\}$ discrete.
    """
    design_space = DesignSpace()
    design_space.add_real_variable("x", lower_bound=0.0, upper_bound=3.0, value=0.0)
    design_space.add_integer_variable("n", lower_bound=0, upper_bound=5, value=0)
    design_space.add_discrete_variable(
        "d", choices=[0.5, 1.0, 1.5, 2.5, 4.0], value=0.5
    )
    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(
        lambda x: array([x[0] ** 2 + x[1] + 2 * x[2]]),
        name="f",
        jac=lambda x: array([[2 * x[0], 1.0, 2.0]]),
    )
    problem.add_constraint(
        ArrayFunction(
            lambda x: array([5.0 - x[1] * x[2] - x[0]]),
            name="c",
            jac=lambda x: array([[-1.0, -x[2], -x[1]]]),
        ),
        constraint_type=ArrayFunction.ConstraintType.INEQ,
    )
    return problem


@pytest.fixture
def vector_and_scalar_problem() -> OptimizationProblem:
    """A problem with a vector variable `m` and a scalar variable `m_0`.

    The component 0 of `m` and `m_0` would share a penalty name
    without the indices of the components in brackets.
    """
    design_space = DesignSpace()
    design_space.add_integer_variable(
        "m", size=2, lower_bound=0, upper_bound=10, value=1
    )
    design_space.add_integer_variable("m_0", lower_bound=0, upper_bound=10, value=1)
    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(
        lambda x: ((x - 3.4) ** 2).sum(keepdims=True),
        name="f",
        jac=lambda x: 2 * (x - 3.4)[None, :],
    )
    return problem
