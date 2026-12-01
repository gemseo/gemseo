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
"""The additive penalty strategy of Joines and Houck."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import ClassVar

from numpy import array

from gemseo.optimization.penalty.strategy.base_additive import BaseAdditivePenalty
from gemseo.optimization.penalty.strategy.settings.joines_houck_additive import (
    JoinesHouckAdditivePenalty_Settings,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from gemseo.core.problem.database import Database
    from gemseo.util.typing import NumberArray


class JoinesHouckAdditivePenalty(
    BaseAdditivePenalty[JoinesHouckAdditivePenalty_Settings]
):
    r"""The additive penalty strategy of Joines and Houck.

    The coefficient of every penalty for the sub-problem $t+1$,
    $t$ starting at $0$,
    is $\mu_t = (C t)^\alpha$,
    whatever the values of the penalties:
    it is a schedule that needs no feedback from the search.
    The first sub-problem is thus unpenalized.
    Without tolerance, the strategy is never converged.

    Joines and Houck [@joines1994use] count the generations of a genetic algorithm,
    usually with $C = 0.5$;
    here $t$ counts the sub-problems, at most `max_iter`,
    hence a larger default $C = 1$.
    The exponent $\beta$ of their constraint violations
    is part of the penalties $P_i$.
    The coefficient is absolute, not scaled by the objective,
    and at most $(C(\text{max\_iter} - 1))^\alpha$.
    """

    settings_class: ClassVar[type[JoinesHouckAdditivePenalty_Settings]] = (
        JoinesHouckAdditivePenalty_Settings
    )

    def get_initial_coefficients(self) -> dict[str, NumberArray]:  # noqa: D102
        return self.__compute_coefficients(0)

    def compute_coefficients(  # noqa: D102
        self,
        penalty_values: Mapping[str, NumberArray],
        objective_value: NumberArray,
        coefficients: Mapping[str, NumberArray],
        iteration: int,
        database: Database,
    ) -> dict[str, NumberArray]:
        # The outer iteration t + 1 has just ended,
        # so the next sub-problem is the one of index t + 1 of the schedule.
        return self.__compute_coefficients(iteration)

    def __compute_coefficients(self, index: int) -> dict[str, NumberArray]:
        """Compute the coefficients at an index of the schedule.

        Args:
            index: The index $t$ of the schedule, starting at 0.

        Returns:
            The coefficients bound to the names of the penalties.
        """
        settings = self._settings
        coefficient = array((settings.C * index) ** settings.alpha)
        return {name: coefficient.copy() for name in self._names}
