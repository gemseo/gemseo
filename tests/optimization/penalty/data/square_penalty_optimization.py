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
"""A penalty driver available through the factory, for the tests of scenarios."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import ClassVar

from gemseo.core.function.array_function import ArrayFunction
from gemseo.optimization.core.base_optimization_library import (
    OptimizationAlgorithmDescription,
)
from gemseo.optimization.penalty.base_penalty_optimization import (
    BasePenaltyOptimization,
)
from gemseo.optimization.penalty.settings.base_penalty_optimization import (
    BasePenaltyOptimizationSettings,
)
from gemseo.optimization.penalty.strategy.settings.joines_houck_additive import (
    JoinesHouckAdditivePenalty_Settings,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gemseo.optimization.penalty.strategy.settings.base_additive import (
        BaseAdditivePenaltySettings,
    )
    from gemseo.optimization.problem import OptimizationProblem


class SquarePenaltyOptimization_Settings(BasePenaltyOptimizationSettings):  # noqa: N801
    """The settings of the penalty driver of the tests of scenarios."""


class SquarePenaltyOptimization(
    BasePenaltyOptimization[SquarePenaltyOptimization_Settings]
):
    """A penalty driver penalizing the square norm of the design vector."""

    ALGORITHM_INFOS: ClassVar[dict[str, OptimizationAlgorithmDescription]] = {
        "SquarePenaltyOptimization": OptimizationAlgorithmDescription(
            algorithm_name="SquarePenaltyOptimization",
            internal_algorithm_name="SquarePenaltyOptimization",
            handle_equality_constraints=True,
            handle_inequality_constraints=True,
            settings_class=SquarePenaltyOptimization_Settings,
        )
    }

    def __init__(self, algo_name: str = "SquarePenaltyOptimization") -> None:  # noqa: D107
        super().__init__(algo_name)

    def _create_penalties(
        self, problem: OptimizationProblem
    ) -> Sequence[tuple[BaseAdditivePenaltySettings, Sequence[ArrayFunction]]]:
        penalty = ArrayFunction(
            lambda x: (x**2).sum(keepdims=True),
            name="P",
            jac=lambda x: 2 * x[None, :],
        )
        return [(JoinesHouckAdditivePenalty_Settings(), [penalty])]
