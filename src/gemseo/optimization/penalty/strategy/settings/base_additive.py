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
"""The base settings of the additive penalty strategies."""

from __future__ import annotations

from pydantic import Field
from pydantic import NonNegativeFloat

from gemseo.util.pydantic import BaseSettings


class BaseAdditivePenaltySettings(BaseSettings):
    """The base settings of the additive penalty strategies."""

    tolerance: NonNegativeFloat | None = Field(
        default=None,
        description="""The tolerance on the penalties to stop the outer iterations.

The strategy has converged when every penalty is lower than or equal to it.
If `None`, the convergence depends on the strategy.""",
    )
