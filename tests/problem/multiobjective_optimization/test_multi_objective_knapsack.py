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
"""Tests for the multi-objective knapsack problem."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Final

import pytest
from numpy import array
from numpy.testing import assert_allclose

from gemseo.problem.multiobjective_optimization.multi_objective_knapsack import (
    MultiObjectiveKnapsack,
)
from gemseo.util.derivative.check.function import FunctionJacobianChecker

if TYPE_CHECKING:
    from gemseo.util.typing import RealArray


_x: Final[RealArray] = array([1.0, 0.0, 2.0])
"""The numbers of copies of the items at which to evaluate the objective."""


@pytest.fixture(scope="module")
def problem() -> MultiObjectiveKnapsack:
    """A multi-objective knapsack problem limited in weight."""
    return MultiObjectiveKnapsack(
        (1.0, 2.0, 3.0), (4.0, 5.0, 6.0), capacity_weight=10.0
    )


def test_minimize_objective(problem) -> None:
    """Check that the objective is minimized."""
    assert problem.minimize_objective


def test_objective_value(problem) -> None:
    """Check the values of the objective."""
    assert_allclose(problem.objective.evaluate(_x), array([-7.0, 3.0]))


def test_objective_jacobian(problem) -> None:
    """Check the analytical Jacobian of the objective."""
    assert FunctionJacobianChecker(problem.objective).check(_x, step=1e-7)


def test_create_random() -> None:
    """Check that a random problem is a multi-objective knapsack problem."""
    assert isinstance(MultiObjectiveKnapsack.create_random(3), MultiObjectiveKnapsack)
