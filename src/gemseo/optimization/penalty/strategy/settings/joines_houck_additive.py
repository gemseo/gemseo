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
"""The settings of the additive penalty strategy of Joines and Houck."""

from __future__ import annotations

from pydantic import Field
from pydantic import PositiveFloat

from gemseo.optimization.penalty.strategy.settings.base_additive import (
    BaseAdditivePenaltySettings,
)


class JoinesHouckAdditivePenalty_Settings(BaseAdditivePenaltySettings):  # noqa: N801
    r"""The settings of the additive penalty strategy of Joines and Houck.

    The coefficient of every penalty for the sub-problem $t+1$,
    $t$ starting at $0$,
    is $\mu_t = (C t)^\alpha$.
    """

    C: PositiveFloat = Field(  # noqa: N815
        default=1.0,
        description=r"The scale factor $C$ of the schedule $\mu_t = (C t)^\alpha$.",
    )

    alpha: PositiveFloat = Field(
        default=2.0,
        description=r"The exponent $\alpha$ of the schedule $\mu_t = (C t)^\alpha$.",
    )
