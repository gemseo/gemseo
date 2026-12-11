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
"""Base class for the settings of the adaptive importance sampling algorithms."""

from __future__ import annotations

from typing import ClassVar

from pydantic import Field
from pydantic import PositiveFloat
from pydantic import PositiveInt

from gemseo.uncertainty.reliability.openturns.base_sampling_settings import (
    BaseOTSamplingSettings,
)


class BaseOTISSettings(BaseOTSamplingSettings):  # noqa: N801
    """The base class for the settings of adaptive importance sampling algorithms."""

    instantiation_arguments: ClassVar[tuple[str, ...]] = ("quantile_level",)
    """The arguments used to instantiate the algorithm."""

    maximum_outer_sampling: PositiveInt = Field(
        default=1000, description="The number of samples per level."
    )

    quantile_level: PositiveFloat = Field(
        default=0.5, description="The intermediate quantile level.", lt=1.0
    )
