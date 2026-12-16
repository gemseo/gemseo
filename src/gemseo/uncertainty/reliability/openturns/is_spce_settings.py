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
"""The settings for the standard space cross-entropy importance sampling (SPCEIS) algorithm."""  # noqa: E501

from __future__ import annotations

from functools import partial

from openturns import ResourceMap
from pydantic import Field

from gemseo.uncertainty.reliability.openturns.base_is_settings import BaseOTISSettings
from gemseo.uncertainty.reliability.openturns.base_is_settings import QuantileLevel


class OT_IS_SPCE_Settings(BaseOTISSettings):  # noqa: N801
    """The settings of the standard space cross-entropy importance sampling (SPCEIS) algorithm."""  # noqa: E501

    quantile_level: QuantileLevel = Field(
        default_factory=partial(
            ResourceMap.GetAsScalar,
            "CrossEntropyImportanceSampling-DefaultQuantileLevel",
        )
    )
