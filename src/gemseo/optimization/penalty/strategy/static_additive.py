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
"""The static additive penalty strategy."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import ClassVar

from numpy import array

from gemseo.optimization.penalty.strategy.base_additive import BaseAdditivePenalty
from gemseo.optimization.penalty.strategy.settings.static_additive import (
    StaticAdditivePenalty_Settings,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from gemseo.core.problem.database import Database
    from gemseo.util.typing import NumberArray


class StaticAdditivePenalty(BaseAdditivePenalty[StaticAdditivePenalty_Settings]):
    """The static additive penalty strategy.

    The coefficient of every penalty is constant over the iterations.
    Without tolerance, the strategy has converged after the first sub-problem,
    e.g. for a regularization.
    With a tolerance,
    the next sub-problems are the same as the first one,
    so the tolerance only decides
    whether the result is reported as converged.
    """

    settings_class: ClassVar[type[StaticAdditivePenalty_Settings]] = (
        StaticAdditivePenalty_Settings
    )

    _has_converged_without_tolerance: ClassVar[bool] = True

    def get_initial_coefficients(self) -> dict[str, NumberArray]:  # noqa: D102
        return {name: array(self._settings.coefficient) for name in self._names}

    def compute_coefficients(  # noqa: D102
        self,
        penalty_values: Mapping[str, NumberArray],
        objective_value: NumberArray,
        coefficients: Mapping[str, NumberArray],
        iteration: int,
        database: Database,
    ) -> dict[str, NumberArray]:
        return {name: coefficients[name] for name in self._names}
