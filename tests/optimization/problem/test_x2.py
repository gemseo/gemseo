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

"""Tests for the analytical problem `X2`."""

from __future__ import annotations

from numpy import array
from numpy.testing import assert_equal

from .x2 import X2


def test_get_solution_returns_the_analytical_solution() -> None:
    """Check that the solution of the problem is the analytical one."""
    x_opt, f_opt = X2().get_solution()

    assert_equal(x_opt, array([0.0]))
    assert_equal(f_opt, array([0.0]))
