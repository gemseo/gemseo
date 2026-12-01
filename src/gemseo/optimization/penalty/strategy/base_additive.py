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
"""The base class of the additive penalty strategies."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING
from typing import ClassVar
from typing import Generic
from typing import TypeVar

from numpy import all as np_all
from numpy import asarray
from numpy import atleast_2d
from numpy import ndarray

from gemseo.core.function.array_function import ArrayFunction
from gemseo.optimization.penalty.strategy.settings.base_additive import (
    BaseAdditivePenaltySettings,
)
from gemseo.util.metaclass import ABCGoogleDocstringInheritanceMeta

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Sequence

    from gemseo.core.problem.database import Database
    from gemseo.util.typing import NumberArray

T = TypeVar("T", bound=BaseAdditivePenaltySettings)


class _WeightedSum:
    r"""The weighted sum $\sum_i \mu_i P_i$ of penalties, with its Jacobian.

    The terms are summed in a loop,
    unlike a chain of additions of functions,
    whose evaluation recurses once per penalty.
    A method of an instance, unlike a closure, keeps the function picklable.
    """

    __coefficients: tuple[NumberArray, ...]
    """The coefficients of the penalties."""

    __penalties: tuple[ArrayFunction, ...]
    """The penalties."""

    def __init__(
        self,
        penalties: Sequence[ArrayFunction],
        coefficients: Sequence[NumberArray],
    ) -> None:
        """
        Args:
            penalties: The penalties.
            coefficients: The coefficients of the penalties.
        """  # noqa: D205, D212
        self.__penalties = tuple(penalties)
        self.__coefficients = tuple(coefficients)

    def compute(self, value: NumberArray) -> NumberArray:
        """Compute the weighted sum.

        Args:
            value: The input value.

        Returns:
            The weighted sum of the penalties.
        """
        terms = zip(self.__coefficients, self.__penalties, strict=True)
        coefficient, penalty = next(terms)
        output = coefficient * penalty.evaluate(value)
        for coefficient, penalty in terms:
            output = output + coefficient * penalty.evaluate(value)

        return output

    def compute_jacobian(self, value: NumberArray) -> NumberArray:
        """Compute the Jacobian of the weighted sum.

        Args:
            value: The input value.

        Returns:
            The weighted sum of the Jacobians of the penalties,
            with one row since the penalties are scalar.
        """
        terms = zip(self.__coefficients, self.__penalties, strict=True)
        coefficient, penalty = next(terms)
        output = coefficient * penalty.jac(value)
        for coefficient, penalty in terms:
            output = output + coefficient * penalty.jac(value)

        # A dense Jacobian of a scalar function given as a vector becomes a row,
        # and a Jacobian given as a sparse matrix,
        # densified as a `numpy.matrix` by the evaluation of the penalty,
        # becomes an array,
        # since a matrix would turn the gradient of the objective into a matrix.
        return atleast_2d(asarray(output)) if isinstance(output, ndarray) else output


class BaseAdditivePenalty(Generic[T], metaclass=ABCGoogleDocstringInheritanceMeta):
    r"""The base class of the additive penalty strategies.

    Such a strategy adds the term $\sum_i \mu_i P_i$
    to the objective of each sub-problem,
    where $P_i$ is a non-negative penalty and $\mu_i$ its coefficient.

    The coefficients are held by the driver running the sub-problems:
    a strategy receives them and returns the ones of the next sub-problem.
    """

    settings_class: ClassVar[type[BaseAdditivePenaltySettings]]
    """The Pydantic model of the settings of the strategy."""

    _has_converged_without_tolerance: ClassVar[bool] = False
    """Whether the strategy has converged when its settings have no tolerance."""

    _names: tuple[str, ...]
    """The names of the penalties handled by the strategy."""

    _settings: T
    """The settings of the strategy."""

    def __init__(self, penalties: Sequence[ArrayFunction], settings: T) -> None:
        """
        Args:
            penalties: The penalties handled by the strategy,
                created by the driver.
                The strategy uses only their names,
                since the sub-problems use their versions
                bound to the database of the driver.
            settings: The settings of the strategy.

        Raises:
            ValueError: When no penalty is given.
        """  # noqa: D205, D212
        if not penalties:
            msg = "A penalty strategy must handle at least one penalty."
            raise ValueError(msg)

        self._names = tuple(penalty.name for penalty in penalties)
        self._settings = settings

    @property
    def settings(self) -> T:
        """The settings of the strategy."""
        return self._settings

    @abstractmethod
    def get_initial_coefficients(self) -> dict[str, NumberArray]:
        """Return the coefficients of the first sub-problem.

        Returns:
            The coefficients bound to the names of the penalties.
        """

    @abstractmethod
    def compute_coefficients(
        self,
        penalty_values: Mapping[str, NumberArray],
        objective_value: NumberArray,
        coefficients: Mapping[str, NumberArray],
        iteration: int,
        database: Database,
    ) -> dict[str, NumberArray]:
        """Compute the coefficients of the next sub-problem.

        Args:
            penalty_values: The values of the penalties at the last outer iterate,
                bound to their names,
                possibly including penalties handled by other strategies.
            objective_value: The value of the objective at the last outer iterate.
            coefficients: The coefficients of the last sub-problem,
                bound to the names of the penalties,
                possibly including penalties handled by other strategies.
            iteration: The number of the outer iteration that has just ended,
                starting at 1.
            database: The database of the driver,
                holding the history of the objective and of the penalties.

        Returns:
            The coefficients of the next sub-problem
            for the penalties handled by the strategy,
            bound to their names.
        """

    def create_weighted_penalty(
        self,
        penalties: Mapping[str, ArrayFunction],
        coefficients: Mapping[str, NumberArray],
    ) -> ArrayFunction:
        r"""Create the weighted penalty added to the objective of a sub-problem.

        Args:
            penalties: The penalties bound to their names.
            coefficients: The coefficients bound to the names of the penalties.

        Returns:
            The term $\sum_i \mu_i P_i$, with its Jacobian.
        """
        names = self._names
        weighted_sum = _WeightedSum(
            [penalties[name] for name in names],
            [coefficients[name] for name in names],
        )
        terms = "+".join(f"{coefficients[name]}*{name}" for name in names)
        return ArrayFunction(
            weighted_sum.compute,
            name=f"[{terms}]",
            jac=weighted_sum.compute_jacobian,
            input_names=penalties[names[0]].input_names,
        )

    def has_converged(self, penalty_values: Mapping[str, NumberArray]) -> bool:
        """Check whether the penalties are small enough to stop the outer iterations.

        Args:
            penalty_values: The values of the penalties at the last outer iterate,
                bound to their names,
                possibly including penalties handled by other strategies.

        Returns:
            Whether every penalty is lower than or equal to the tolerance,
            or, without tolerance, whether the strategy has converged by nature.
        """
        tolerance = self._settings.tolerance
        if tolerance is None:
            return self._has_converged_without_tolerance

        return all(
            bool(np_all(penalty_values[name] <= tolerance)) for name in self._names
        )
