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
"""Base class for the settings of an importance-sampling sampler."""

from __future__ import annotations

from pydantic import Field
from pydantic import InstanceOf

from gemseo.doe.core.base_doe_settings import BaseDOESettings
from gemseo.util.pydantic import BasePydanticModel


class BaseISSamplerSettings(BasePydanticModel):
    """The base class for the settings of an importance-sampling sampler.

    Such a sampler draws samples from an auxiliary density.
    """

    doe_settings: InstanceOf[BaseDOESettings] | None = Field(
        default=None,
        description="The settings of the DOE algorithm "
        "sampling the unit hypercube, "
        "whose samples are mapped to the auxiliary density; "
        "an instance of the settings of a DOE algorithm is required, "
        "e.g. `OT_SOBOL_INDICES_Settings`, not a dictionary. "
        "If `None`, use the default of the analysis using the sampler.",
    )
