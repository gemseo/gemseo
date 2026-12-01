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
"""The settings of the static additive penalty strategy."""

from __future__ import annotations

from pydantic import Field
from pydantic import NonNegativeFloat

from gemseo.optimization.penalty.strategy.settings.base_additive import (
    BaseAdditivePenaltySettings,
)


class StaticAdditivePenalty_Settings(BaseAdditivePenaltySettings):  # noqa: N801
    """The settings of the static additive penalty strategy."""

    coefficient: NonNegativeFloat = Field(
        default=1.0,
        description="The coefficient of every penalty, constant over the iterations.",
    )
