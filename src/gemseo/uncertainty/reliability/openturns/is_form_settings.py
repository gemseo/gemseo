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
"""The settings for the FORM-based importance sampling algorithm."""

from __future__ import annotations

from pydantic import Field
from pydantic import field_validator

from gemseo.uncertainty.reliability.openturns.base_convergence_sampling_settings import (  # noqa: E501
    BaseOTConvergenceSamplingSettings,
)
from gemseo.uncertainty.reliability.openturns.form_settings import OT_FORM_Settings


class OT_IS_FORM_Settings(BaseOTConvergenceSamplingSettings):  # noqa: N801
    """The settings for the FORM-based importance sampling algorithm.

    Use them to configure a reliability algorithm
    that estimates the probability of an event
    by FORM-based importance sampling.

    Do not confuse them with
    [ISFORMSampler_Settings][gemseo.uncertainty.sensitivity.is_form_sampler_settings.ISFORMSampler_Settings],
    the settings of the importance sampler
    that
    [ROSobolAnalysis.compute_samples][gemseo.uncertainty.sensitivity.ro_sobol.ROSobolAnalysis.compute_samples]
    uses to draw the samples of the reliability-oriented Sobol' indices.
    """

    control: bool = Field(
        default=False,
        description="Whether the algorithm is controlled by the tangent hyperplan.",
    )

    form_settings: OT_FORM_Settings = Field(
        default_factory=OT_FORM_Settings,
        description="""The settings of the first-step FORM algorithm.

They must be an instance of
[OT_FORM_Settings][gemseo.uncertainty.reliability.openturns.form_settings.OT_FORM_Settings],
not of one of its subclasses.
Their `use_database` is replaced by the `use_database` of these settings,
which applies to both the first step and the importance sampling.""",
    )

    @field_validator("form_settings")
    @classmethod
    def __validate_form_settings(
        cls, form_settings: OT_FORM_Settings
    ) -> OT_FORM_Settings:
        """Check the settings of the first-step algorithm.

        Args:
            form_settings: The settings of the first-step algorithm.

        Returns:
            The settings of the first-step algorithm.

        Raises:
            ValueError: When the settings are not exactly those of FORM.
        """
        if type(form_settings) is not OT_FORM_Settings:
            msg = (
                "The settings of the first-step algorithm must be "
                "exactly OT_FORM_Settings, not one of its subclasses, "
                "as the importance sampling uses only the design point; "
                f"got an instance of {type(form_settings).__name__}."
            )
            raise ValueError(msg)

        return form_settings
