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
"""The settings of the FORM-based importance-sampling sampler."""

from __future__ import annotations

from pydantic import Field
from pydantic import InstanceOf

from gemseo.doe.core.base_doe_settings import BaseDOESettings
from gemseo.uncertainty.reliability.openturns.form_settings import OT_FORM_Settings
from gemseo.uncertainty.sensitivity.base_is_sampler_settings import (
    BaseISSamplerSettings,
)


class ISFORMSampler_Settings(BaseISSamplerSettings):  # noqa: N801
    """The settings of the FORM-based importance-sampling sampler.

    The auxiliary density of an event is the unit-variance normal distribution
    centered on the design point of this event in the standard space.

    Use them to configure the importance sampler
    that
    [ROSobolAnalysis.compute_samples][gemseo.uncertainty.sensitivity.ro_sobol.ROSobolAnalysis.compute_samples]
    uses to draw the samples of the reliability-oriented Sobol' indices:
    a FORM stage locates the design points of the events,
    then a DOE algorithm samples the auxiliary density.

    Do not confuse them with
    [OT_IS_FORM_Settings][gemseo.uncertainty.reliability.openturns.is_form_settings.OT_IS_FORM_Settings],
    the settings of a reliability algorithm
    that estimates the probability of an event
    by FORM-based importance sampling.
    """

    doe_settings: InstanceOf[BaseDOESettings] | None = Field(
        default=None,
        description="""The settings of the DOE algorithm
sampling the unit hypercube,
whose samples are mapped to the auxiliary density;
an instance of the settings of a DOE algorithm is required,
e.g. `OT_SOBOL_INDICES_Settings`, not a dictionary.
If `None`, `ROSobolAnalysis` uses `OT_SOBOL_INDICES`
with its default seed, which is fixed.
Whatever the settings,
their `n_samples` is replaced by the per-event sampling budget
deduced from the `n_samples` of `ROSobolAnalysis.compute_samples`.""",
    )

    form_settings: OT_FORM_Settings = Field(
        default_factory=OT_FORM_Settings,
        description="""The settings of the FORM or SORM algorithm
locating the design point of each event, e.g.
[OT_FORM_Settings][gemseo.uncertainty.reliability.openturns.form_settings.OT_FORM_Settings]
or
[OT_SORM_Settings][gemseo.uncertainty.reliability.openturns.sorm_settings.OT_SORM_Settings].""",
    )
