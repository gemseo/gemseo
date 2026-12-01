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
"""Augmented Lagrangian of order 1."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import ClassVar

from gemseo.optimization.augmented_lagrangian.base_penalty_heuristic import (
    BaseAugmentedLagrangianPenaltyHeuristic,
)
from gemseo.optimization.augmented_lagrangian.settings.order_1 import (
    Augmented_Lagrangian_Order_1_Settings,
)
from gemseo.optimization.core.base_optimization_library import (
    OptimizationAlgorithmDescription,
)
from gemseo.optimization.lagrange_multipliers import LagrangeMultipliers

if TYPE_CHECKING:
    from gemseo.optimization.problem import OptimizationProblem
    from gemseo.optimization.result import OptimizationResult
    from gemseo.util.typing import NumberArray


class AugmentedLagrangianOrder1(
    BaseAugmentedLagrangianPenaltyHeuristic[Augmented_Lagrangian_Order_1_Settings]
):
    """An augmented Lagrangian algorithm of order 1.

    The Lagrange multipliers are updated using gradient information
    computed using the
    [LagrangeMultipliers][gemseo.optimization.lagrange_multipliers.LagrangeMultipliers]
    class.
    """

    __lagrange_multiplier_calculator: LagrangeMultipliers | None
    """The Lagrange multiplier calculator."""

    ALGORITHM_INFOS: ClassVar[dict[str, OptimizationAlgorithmDescription]] = {
        # TODO: o -> O
        "Augmented_Lagrangian_Order_1": OptimizationAlgorithmDescription(
            algorithm_name="Augmented_Lagrangian_Order_1",
            description="Augmented Lagrangian algorithm using gradient information",
            internal_algorithm_name="Augmented_Lagrangian",
            handle_equality_constraints=True,
            handle_inequality_constraints=True,
            require_gradient=True,
            settings_class=Augmented_Lagrangian_Order_1_Settings,
        ),
    }

    def __init__(self, algo_name: str = "Augmented_Lagrangian_Order_1") -> None:  # noqa:D107
        super().__init__(algo_name)
        self.__lagrange_multiplier_calculator = None

    def _pre_run(self, problem: OptimizationProblem) -> None:
        # Discard a calculator left by a previous execution which raised an error,
        # since _post_run was not called then.
        self.__lagrange_multiplier_calculator = None
        super()._pre_run(problem)

    def _post_run(
        self,
        problem: OptimizationProblem,
        result: OptimizationResult,
        max_input_space_dimension_to_log: int,
    ) -> None:
        super()._post_run(problem, result, max_input_space_dimension_to_log)
        # Reset this cached attribute since an algorithm shall be stateless to take
        # full advantage of the algorithm factory cache.
        self.__lagrange_multiplier_calculator = None

    def _update_lagrange_multipliers(
        self,
        eq_lag: dict[str, NumberArray],
        ineq_lag: dict[str, NumberArray],
        x_opt: NumberArray,
    ) -> None:  # noqa:D107
        if not eq_lag and not ineq_lag:
            # The sub-problem keeps all the constraints: no multiplier to update.
            return

        if self.__lagrange_multiplier_calculator is None:
            self.__lagrange_multiplier_calculator = LagrangeMultipliers(self._problem)

        self.__lagrange_multiplier_calculator.compute(x_opt)
        lag_ms = self.__lagrange_multiplier_calculator.get_multipliers_arrays()
        # Only update the multipliers of the constraints handled by the augmented
        # Lagrangian; the sub-problem constraints must not be penalized.
        eq_multipliers = lag_ms[LagrangeMultipliers.equality]
        for name in eq_lag:
            eq_lag[name] = eq_multipliers[name]

        ineq_multipliers = lag_ms[LagrangeMultipliers.inequality]
        for name in ineq_lag:
            ineq_lag[name] = ineq_multipliers[name]
