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
"""The settings of the sine penalty optimization driver."""

from __future__ import annotations

from pydantic import Field

from gemseo.optimization.penalty.settings.base_penalty_optimization import (
    BasePenaltyOptimizationSettings,
)
from gemseo.optimization.penalty.strategy.settings.base_additive import (
    BaseAdditivePenaltySettings,
)
from gemseo.optimization.penalty.strategy.settings.joines_houck_additive import (
    JoinesHouckAdditivePenalty_Settings,
)


class SinePenaltyOptimization_Settings(BasePenaltyOptimizationSettings):  # noqa: N801
    """The settings of the sine penalty optimization driver."""

    strategy_settings: BaseAdditivePenaltySettings = Field(
        default_factory=JoinesHouckAdditivePenalty_Settings,
        description="""The settings of the penalty strategy of the variables
that `variable_strategy_settings` does not name.

Without tolerance, the default,
the strategy never converges
and the driver solves up to `max_iter` sub-problems.""",
    )

    variable_strategy_settings: dict[str, BaseAdditivePenaltySettings] = Field(
        default_factory=dict,
        description="""The settings of the penalty strategies of some variables,
bound to their names,
so that their coefficients can increase at different rates.""",
    )
