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
"""Tests for the Chankong and Haimes problem."""

from __future__ import annotations

import pytest
from numpy import array
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal

from gemseo.problem.multiobjective_optimization.chankong_haimes import ChankongHaimes
from gemseo.util.derivative.check.function import FunctionJacobianChecker


@pytest.fixture(scope="module")
def problem() -> ChankongHaimes:
    """The Chankong and Haimes problem."""
    return ChankongHaimes()


def test_design_space() -> None:
    """Check the design space built from the arguments."""
    design_space = ChankongHaimes(
        lower_bound=-1.0, upper_bound=2.0, initial_guess=(0.5, 1.5)
    ).design_space
    assert tuple(design_space) == ("x", "y")
    assert_array_equal(design_space.get_lower_bounds(), array([-1.0, -1.0]))
    assert_array_equal(design_space.get_upper_bounds(), array([2.0, 2.0]))
    assert_array_equal(design_space.get_current_value(), array([0.5, 1.5]))


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        pytest.param({}, array([0.0, 0.0]), id="default_bounds"),
        pytest.param(
            {"lower_bound": 1.0}, array([10.5, 10.5]), id="bounds_excluding_0"
        ),
    ],
)
def test_default_initial_guess(kwargs, expected) -> None:
    """Check that the default initial guess is the centre of the bounds."""
    design_space = ChankongHaimes(**kwargs).design_space
    assert_array_equal(design_space.get_current_value(), expected)


@pytest.mark.parametrize(
    ("index", "expected"),
    [
        pytest.param(None, array([7.0, 5.0]), id="objective"),
        pytest.param(0, array([-215.0]), id="ineq1"),
        pytest.param(1, array([2.0]), id="ineq2"),
    ],
)
def test_function_value(problem, index, expected) -> None:
    """Check the values of the objective and constraints at (1, 3)."""
    function = problem.objective if index is None else problem.constraints[index]
    assert_allclose(function.evaluate(array([1.0, 3.0])), expected)


@pytest.mark.parametrize("index", [None, 0, 1], ids=["objective", "ineq1", "ineq2"])
def test_jacobian(problem, index) -> None:
    """Check the analytical Jacobians of the objective and constraints."""
    function = problem.objective if index is None else problem.constraints[index]
    checker = FunctionJacobianChecker(function)
    assert checker.check(array([1.0, 3.0]), atol=1e-6, rtol=1e-6, step=1e-7)
