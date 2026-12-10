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
"""Helpers for the tests of the uncertainty package."""

from __future__ import annotations

from typing import TYPE_CHECKING

from numpy import array
from openturns import Uniform

if TYPE_CHECKING:
    from gemseo.util.typing import RealArray


def draw_uniform_samples() -> RealArray:
    """Draw samples from the uniform distribution over [0, 1].

    Returns:
        The samples.
    """
    return array(Uniform(0.0, 1.0).getSample(1000)).ravel()
