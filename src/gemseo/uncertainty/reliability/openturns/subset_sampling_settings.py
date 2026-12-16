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
"""The settings for the subset sampling algorithm."""

from __future__ import annotations

from functools import partial

from openturns import ResourceMap
from openturns.SpecFunc import MinScalar
from pydantic import Field
from pydantic import PositiveFloat
from pydantic import PositiveInt

from gemseo.uncertainty.reliability.openturns.base_sampling_settings import (
    BaseOTSamplingSettings,
)


class OT_SubsetSampling_Settings(BaseOTSamplingSettings):  # noqa: N801
    """The settings of the subset sampling algorithm [@AuBeck2001]."""

    maximum_outer_sampling: PositiveInt = Field(
        default=1000, description="The number of samples per level."
    )

    minimum_probability: PositiveFloat = Field(
        default=MinScalar,
        description="Allows one to stop the algorithm "
        "if the probability becomes too small.",
        lt=1.0,
    )

    proposal_range: PositiveFloat = Field(
        default_factory=partial(
            ResourceMap.GetAsScalar, "SubsetSampling-DefaultProposalRange"
        ),
        description="The width of the uniform proposal distribution, "
        "centred on the current state in the standard normal space, "
        "of the component-wise modified Metropolis sampling; "
        "a too large width lowers the acceptance rate, "
        "a too small one increases the correlation of the samples. "
        "Its default value is read from the OpenTURNS ResourceMap "
        "when the settings are created.",
    )

    target_probability: PositiveFloat = Field(
        default_factory=partial(
            ResourceMap.GetAsScalar, "SubsetSampling-DefaultConditionalProbability"
        ),
        description="The probability targeted at each level but the last, "
        r"i.e. $\mathbb{P}[E_1]$ and the conditional probabilities "
        r"$\mathbb{P}[E_i|E_{i-1}]$ for $i<m$, "
        "in the expression "
        r"$\mathbb{P}[E]=\mathbb{P}[E_1]\prod_{i=2}^m\mathbb{P}[E_i|E_{i-1}]$. "
        "Its default value is read from the OpenTURNS ResourceMap "
        "when the settings are created.",
        lt=1.0,
    )
