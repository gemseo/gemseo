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
"""The low-discrepancy sequence algorithm."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import ClassVar

import openturns
from numpy import array

from gemseo.doe.openturns._algorithm.base_ot_doe import BaseOTDOE

if TYPE_CHECKING:
    from openturns import LowDiscrepancySequenceImplementation

    from gemseo.doe.openturns.settings.base_ot_low_discrepancy_sequence import (
        BaseOTLowDiscrepancySequenceSettings,
    )
    from gemseo.util.typing import RealArray


class BaseOTLowDiscrepancySequence(BaseOTDOE):
    """The low-discrepancy sequence algorithm."""

    _algo_class: ClassVar[type[LowDiscrepancySequenceImplementation]]

    def _create_sequence(
        self, dimension: int, settings: BaseOTLowDiscrepancySequenceSettings
    ) -> LowDiscrepancySequenceImplementation:
        """Create the sequence.

        Args:
            dimension: The dimension of the sequence.
            settings: The settings of the algorithm.

        Returns:
            The sequence.
        """
        return self._algo_class(dimension)

    def generate_samples(
        self, dimension: int, settings: BaseOTLowDiscrepancySequenceSettings
    ) -> RealArray:  # noqa: D102
        experiment = openturns.LowDiscrepancyExperiment(
            self._create_sequence(dimension, settings),
            self._get_uniform_distribution(dimension),
            settings.n_samples,
        )
        experiment.setRandomize(settings.random_shift)
        return array(experiment.generate())
