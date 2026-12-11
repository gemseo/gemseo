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
"""The Halton sequence algorithm."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import ClassVar
from typing import Final

from numpy import iinfo
from numpy import uint32
from openturns import HaltonSequence
from openturns import RandomGenerator
from openturns import ResourceMap

from gemseo.doe.openturns._algorithm.base_ot_low_discrepancy_sequence import (
    BaseOTLowDiscrepancySequence,
)
from gemseo.enum._halton_scrambling import HaltonScrambling

if TYPE_CHECKING:
    from gemseo.doe.openturns.settings.ot_halton import OT_HALTON_Settings
    from gemseo.util.typing import RealArray

_scrambling_seed_key: Final[str] = "LowDiscrepancySequence-ScramblingSeed"
"""The key of the `ResourceMap` of OpenTURNS setting the seed of the permutations."""

_scrambling_seed_bound: Final[int] = iinfo(uint32).max
"""The exclusive upper bound of the seed of the permutations.

It is the largest value of the OpenTURNS type `UnsignedInteger` on every platform,
as this type has 32 bits on Windows.
"""


class OTHaltonSequence(BaseOTLowDiscrepancySequence):
    """The Halton sequence algorithm.

    Note:
         This class is a singleton.
    """

    _algo_class: ClassVar[type[HaltonSequence]] = HaltonSequence

    def _create_sequence(
        self, dimension: int, settings: OT_HALTON_Settings
    ) -> HaltonSequence:  # noqa: D102
        sequence = super()._create_sequence(dimension, settings)
        sequence.setScrambling(settings.scrambling)
        return sequence

    def generate_samples(
        self, dimension: int, settings: OT_HALTON_Settings
    ) -> RealArray:  # noqa: D102
        if settings.scrambling != HaltonScrambling.RANDOM:
            return super().generate_samples(dimension, settings)

        # Workaround for a limitation of OpenTURNS (1.27 and 1.28,
        # https://github.com/openturns/openturns/issues/3470):
        # setScramblingState has no effect on the random permutations,
        # as HaltonSequence.initialize resets the scrambling state
        # from the ResourceMap key before building them.
        # As the LowDiscrepancyExperiment initializes the sequence again,
        # the key is set during the whole generation,
        # to a seed drawn from the global random generator,
        # already seeded with the seed of the algorithm.
        previous_seed = ResourceMap.GetAsUnsignedInteger(_scrambling_seed_key)
        ResourceMap.SetAsUnsignedInteger(
            _scrambling_seed_key,
            RandomGenerator.IntegerGenerate(_scrambling_seed_bound),
        )
        try:
            return super().generate_samples(dimension, settings)
        finally:
            ResourceMap.SetAsUnsignedInteger(_scrambling_seed_key, previous_seed)
