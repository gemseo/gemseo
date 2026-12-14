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
"""The settings of the incremental penalty optimization driver."""

from __future__ import annotations

from pydantic import Field

from gemseo.optimization.penalty.settings.base_penalty_optimization import (
    BasePenaltyOptimizationSettings,
)


class IncrementalPenaltyOptimization_Settings(BasePenaltyOptimizationSettings):  # noqa: N801
    """The settings of the incremental penalty optimization driver."""

    use_value_distances: bool = Field(
        default=True,
        description="""Whether the penalty measures the distances
between admissible values
by their values rather than by their ranks.

This makes no difference for an integer variable.""",
    )
