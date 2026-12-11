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
"""The settings of the Monte Carlo sampling algorithm."""

from __future__ import annotations

from openturns import MonteCarloExperiment as OTMonteCarloExperiment
from openturns import WeightedExperimentImplementation

from gemseo.uncertainty.reliability.openturns.base_convergence_sampling_settings import (  # noqa: E501
    BaseOTConvergenceSamplingSettings,
)


class OT_MC_Settings(BaseOTConvergenceSamplingSettings):  # noqa: N801
    """The settings of the Monte Carlo sampling algorithm."""

    def create_experiment(self) -> WeightedExperimentImplementation:
        """Create the weighted experiment.

        Returns:
            The weighted experiment.
        """
        return OTMonteCarloExperiment()
