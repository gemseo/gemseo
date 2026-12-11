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
"""Settings for the Halton sequence DOE from the OpenTURNS library."""

from __future__ import annotations

from pydantic import Field

from gemseo.doe.openturns.settings.base_ot_low_discrepancy_sequence import (
    BaseOTLowDiscrepancySequenceSettings,
)
from gemseo.enum._halton_scrambling import HaltonScrambling


class OT_HALTON_Settings(BaseOTLowDiscrepancySequenceSettings):  # noqa: N801
    """The settings for the Halton sequence DOE from the OpenTURNS library."""

    scrambling: HaltonScrambling = Field(
        default=HaltonScrambling.NONE,
        description="""The scrambling of the sequence.

`RANDOM` applies random permutations to the nonzero digits,
drawn with `seed`.
As it keeps the digit 0 in place,
the first coordinate, in base 2, is the same for every seed,
so that the quasi-Monte Carlo estimator is not unbiased.
Use `random_shift`, alone or with `RANDOM`,
to make it unbiased and estimate its error by repetition.
`REVERSE` gives the points of `OT_REVERSE_HALTON`.
""",
    )
