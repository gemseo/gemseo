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
"""Helpers shared by the tests of the penalty drivers."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Final
from typing import NamedTuple

from numpy import array
from numpy import linspace

from gemseo.optimization import IncrementalPenaltyOptimization_Settings
from gemseo.optimization import JoinesHouckAdditivePenalty_Settings
from gemseo.optimization import SinePenaltyOptimization_Settings
from gemseo.optimization import SLSQP_Settings
from gemseo.optimization.penalty.incremental_penalty_optimization import (
    IncrementalPenaltyOptimization,
)
from gemseo.optimization.penalty.sine_penalty_optimization import (
    SinePenaltyOptimization,
)

if TYPE_CHECKING:
    from typing import Any

    from gemseo.core.function.array_function import ArrayFunction
    from gemseo.optimization import OptimizationProblem
    from gemseo.optimization.penalty.base_penalty_optimization import (
        BasePenaltyOptimization,
    )
    from gemseo.optimization.penalty.settings.base_penalty_optimization import (
        BasePenaltyOptimizationSettings,
    )
    from gemseo.optimization.penalty.strategy.settings.base_additive import (
        BaseAdditivePenaltySettings,
    )
    from gemseo.optimization.result import OptimizationResult
    from gemseo.util.typing import RealArray

choices: Final[RealArray] = array([1.0, 2.0, 5.0, 10.0])
"""Unevenly spaced choices of a discrete variable."""

encoded_value: Final[RealArray] = linspace(1.0, 0.0, 34)
"""A value of the encoded space of the mixed problem.

The encoded vector is `[n (10 increments), m_0 (10), m_1 (10), d (3), x]`.
"""


class PenaltyDriver(NamedTuple):
    """A penalty driver under test."""

    name: str
    """The name of the driver in the identifiers of the tests."""

    driver_class: type[BasePenaltyOptimization]
    """The class of the driver."""

    settings_class: type[BasePenaltyOptimizationSettings]
    """The class of the settings of the driver."""

    penalty_suffix: str
    """The suffix of the names of the penalties."""

    def create_settings(self, **settings: Any) -> BasePenaltyOptimizationSettings:
        """Create the settings of the driver, converging within 20 sub-problems.

        Args:
            **settings: The other settings of the driver.

        Returns:
            The settings.
        """
        return self.settings_class(**{
            "strategy_settings": JoinesHouckAdditivePenalty_Settings(tolerance=1e-4),
            "sub_algorithm_settings": SLSQP_Settings(max_iter=100),
            **settings,
        })

    def create_penalties(
        self, problem: OptimizationProblem, **settings: Any
    ) -> list[tuple[BaseAdditivePenaltySettings, list[ArrayFunction]]]:
        """Create the penalties of a problem without solving it.

        They are grouped by strategy, as for a run.

        Args:
            problem: The problem.
            **settings: The settings of the driver.

        Returns:
            The settings of the penalty strategies and their penalties.
        """
        driver = self.driver_class()
        driver._settings = self.settings_class(**settings)
        driver._create_encoding(problem)
        return driver._BasePenaltyOptimization__create_penalties(problem)

    def execute(
        self, problem: OptimizationProblem, **settings: Any
    ) -> OptimizationResult:
        """Solve a problem with the driver.

        Args:
            problem: The problem.
            **settings: The other settings of the driver.

        Returns:
            The result of the run.
        """
        return self.driver_class().execute(
            problem, settings=self.create_settings(**settings)
        )


sine: Final[PenaltyDriver] = PenaltyDriver(
    "sine", SinePenaltyOptimization, SinePenaltyOptimization_Settings, "sine_penalty"
)
"""The sine penalty driver."""

incremental: Final[PenaltyDriver] = PenaltyDriver(
    "incremental",
    IncrementalPenaltyOptimization,
    IncrementalPenaltyOptimization_Settings,
    "incremental_penalty",
)
"""The incremental penalty driver."""

penalty_drivers: Final[tuple[PenaltyDriver, ...]] = (sine, incremental)
"""The penalty drivers tested on the same problems."""
