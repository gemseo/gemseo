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
"""The Sobol' sequence algorithm."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import ClassVar

from openturns import SobolSequence

from gemseo.doe.openturns._algorithm.base_ot_low_discrepancy_sequence import (
    BaseOTLowDiscrepancySequence,
)
from gemseo.util._compatibility.openturns import sobol_sequence_has_scrambling

if TYPE_CHECKING:
    from gemseo.doe.openturns.settings.ot_sobol import OT_SOBOL_Settings


class OTSobolSequence(BaseOTLowDiscrepancySequence):
    """The Sobol' sequence algorithm.

    Note:
        This class is a singleton.
    """

    _algo_class: ClassVar[type[SobolSequence]] = SobolSequence

    def _create_sequence(
        self, dimension: int, settings: OT_SOBOL_Settings
    ) -> SobolSequence:  # noqa: D102
        sequence = super()._create_sequence(dimension, settings)
        # The scrambling is set even when it is NONE,
        # otherwise the ResourceMap key SobolSequence-Scrambling would decide.
        if sobol_sequence_has_scrambling:  # pragma: no branch
            sequence.setScrambling(settings.scrambling)

        return sequence
