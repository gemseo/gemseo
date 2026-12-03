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
"""Settings for the stratified DOEs from the OpenTURNS library."""

from __future__ import annotations

from collections.abc import Sequence  # noqa: TC003

from pydantic import Field
from pydantic import NonNegativeInt

from gemseo.doe.openturns.settings.base_openturns_settings import BaseOpenTURNSSettings


class BaseOTStratifiedDOESettings(BaseOpenTURNSSettings):
    """The settings for the stratified DOEs from the OpenTURNS library."""

    n_samples: NonNegativeInt = Field(
        default=0,
        description="""The number of samples.

If 0, set from the options.
If positive,
the design is centered at 0.5 with equispaced levels,
the options `levels` and `centers` being ignored,
and has the largest number of samples not exceeding this one.""",
    )

    levels: float | Sequence[float] = Field(
        default=(),
        description="""The levels.

In the case of axial, composite and factorial DOEs,
the positions of the levels relative to the center,
as fractions of the distance from the center
to the lower or upper bound of the unit hypercube;
the values must be in $]0,1]$.
For example,
in dimension 1,
`[0.2, 0.8]` generates the samples `[0.5, 0.6, 0.4, 0.9, 0.1]`
for an axial DOE centered at 0.5
and `[0.25, 0.4, 0.2, 0.85, 0.05]` for an axial DOE centered at 0.25.

A single number is a single level.
""",
    )

    centers: Sequence[float] | float = Field(
        default=0.5,
        description="""The center of DOE in the unit hypercube.

This option is available for the axial, composite and factorial DOE algorithms.
If scalar,
this value is applied to each direction of the hypercube;
the values must be in $]0,1[$.
""",
    )
