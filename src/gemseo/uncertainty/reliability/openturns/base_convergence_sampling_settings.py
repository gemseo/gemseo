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
"""The base settings of the sampling algorithms with stopping criteria."""

from __future__ import annotations

from pydantic import Field
from pydantic import NonNegativeFloat

from gemseo.uncertainty.reliability.openturns.base_sampling_settings import (
    BaseOTSamplingSettings,
)


class BaseOTConvergenceSamplingSettings(BaseOTSamplingSettings):
    """The base class for the settings of the stopping-criteria sampling algorithms."""

    maximum_coefficient_of_variation: NonNegativeFloat = Field(
        default=0.1,
        description="The coefficient of variation of the probability estimate "
        "below which the algorithm stops.",
    )

    maximum_standard_deviation: NonNegativeFloat = Field(
        default=0.0,
        description="The standard deviation of the probability estimate "
        "below which the algorithm stops; 0 disables this criterion.",
    )
