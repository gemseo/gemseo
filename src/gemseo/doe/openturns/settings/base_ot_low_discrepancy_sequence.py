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
"""Settings for the OpenTURNS low-discrepancy sequences."""

from __future__ import annotations

from pydantic import Field

from gemseo.doe.openturns.settings.base_openturns_settings import BaseOpenTURNSSettings


class BaseOTLowDiscrepancySequenceSettings(BaseOpenTURNSSettings):
    """The settings for the low-discrepancy sequences from the OpenTURNS library."""

    random_shift: bool = Field(
        default=False,
        description="""Whether to shift the points by a random vector modulo 1.

This Cranley-Patterson rotation is drawn with `seed`.
It randomizes the sequence so that the quasi-Monte Carlo estimator is unbiased.
""",
    )
