# Copyright 2022 Airbus SAS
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
#
# Contributors:
#    INITIAL AUTHORS - initial API and implementation and/or initial
#                           documentation
#        :author: Gabriel Max DE MENDONÇA ABRANTES
r"""The knapsack problem.

The knapsack problem [@kellerer2004knapsack] is an integer linear programming benchmark.
Given $n$ items of values $v_1,\ldots,v_n$ and weights $w_1,\ldots,w_n$,

$$
   \begin{aligned}
   \text{maximize the objective function}
   & f(x) = \sum_{i=1}^n v_i x_i \\
   \text{with respect to the integer design variables}&x_1,\ldots,x_n \\
   \text{subject to the general constraints}
   & g_1(x) = \sum_{i=1}^n w_i x_i - W \leq 0\\
   & g_2(x) = \sum_{i=1}^n x_i - N \leq 0\\
   \text{subject to the bound constraints}
   & 0 \leq x_i \leq u_i,\quad i=1,\ldots,n
   \end{aligned}
$$

where $W$ is the weight capacity of the knapsack,
$N$ its capacity in number of items
and $u_i$ the maximum number of copies of the $i$-th item.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import ClassVar
from typing import Self

from numpy import array
from numpy import atleast_2d
from numpy import inf
from numpy import ones
from numpy import zeros
from numpy.random import default_rng

from gemseo.core.function.array_function import ArrayFunction
from gemseo.optimization.problem import OptimizationProblem
from gemseo.space.design import DesignSpace
from gemseo.util.seeder import seed as default_seed

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gemseo.util.typing import NumberArray


class Knapsack(OptimizationProblem):
    """The knapsack optimization problem.

    Choose how many copies of each item to pack in a knapsack
    so as to maximize the total value of the knapsack
    while respecting its capacities.

    Different variants of the problem can be built:

    - the 0-1 knapsack problem,
      where each item is packed at most once
      (default),
    - the bounded knapsack problem,
      where the $i$-th item is packed at most $u_i$ times
      (pass `items_ub`),
    - the unbounded knapsack problem,
      where the items can be packed any number of times
      (set `binary` to `False`).

    The capacity of the knapsack can be a maximum weight (`capacity_weight`),
    a maximum number of items (`capacity_items`)
    or both.
    """

    _maximize_objective: ClassVar[bool] = True
    """Whether to maximize the objective."""

    _values: NumberArray
    """The values of the items."""

    _weights: NumberArray
    """The weights of the items."""

    _capacity_weight: float | None
    """The weight capacity of the knapsack, if any."""

    _capacity_items: int | None
    """The capacity of the knapsack in number of items, if any."""

    def __init__(
        self,
        values: Sequence[float] | NumberArray,
        weights: Sequence[float] | NumberArray,
        items_ub: Sequence[int] | None = None,
        binary: bool = True,
        capacity_weight: float | None = None,
        capacity_items: int | None = None,
        initial_guess: Sequence[int] | None = None,
    ) -> None:
        """
        Args:
            values: The values of the items.
            weights: The weights of the items.
            items_ub: The maximum numbers of copies of the items.
                If `None`, use `binary`.
            binary: Whether each item can be packed at most once.
                Otherwise, the items can be packed any number of times.
                Ignored when `items_ub` is not `None`.
            capacity_weight: The weight capacity of the knapsack.
                If `None`, the weight of the knapsack is not limited.
            capacity_items: The capacity of the knapsack in number of items.
                If `None`, the number of items in the knapsack is not limited.
            initial_guess: The initial numbers of copies of the items.
                If `None`, start from an empty knapsack.

        Raises:
            ValueError: When there is no item,
                when the values or the weights are not 1-D,
                when the sizes of the arrays differ,
                when no capacity is given
                or when a capacity is not positive.
        """  # noqa: D205 D212
        self._values = array(values, dtype=float)
        self._weights = array(weights, dtype=float)
        n_items = self._values.size
        upper_bound = None if items_ub is None else array(items_ub)
        value = zeros(n_items) if initial_guess is None else array(initial_guess)
        errors = [
            f"{name} has {array_.ndim} dimensions instead of 1"
            for name, array_ in (("values", self._values), ("weights", self._weights))
            if array_.ndim != 1
        ]
        errors.extend(
            f"{name} has size {array_.size} instead of {n_items}"
            for name, array_ in (
                ("weights", self._weights),
                ("items_ub", upper_bound),
                ("initial_guess", value),
            )
            if array_ is not None and array_.size != n_items
        )
        if n_items == 0:
            errors.append("values is empty")

        if capacity_weight is None and capacity_items is None:
            errors.append("neither capacity_weight nor capacity_items is set")

        if capacity_weight is not None and capacity_weight <= 0:
            errors.append(
                f"capacity_weight is {capacity_weight} instead of a positive number"
            )

        if capacity_items is not None and capacity_items < 1:
            errors.append(
                f"capacity_items is {capacity_items} instead of a positive integer"
            )

        if errors:
            msg = f"The knapsack problem is ill-defined: {'; '.join(errors)}."
            raise ValueError(msg)

        self._capacity_weight = capacity_weight
        self._capacity_items = capacity_items
        design_space = DesignSpace()
        design_space.add_integer_variable(
            "x",
            size=n_items,
            lower_bound=0,
            upper_bound=(ones(n_items) if binary else inf)
            if upper_bound is None
            else upper_bound,
            value=value,
        )
        super().__init__(design_space)
        self.objective = self._create_objective()
        self.minimize_objective = not self._maximize_objective
        if capacity_weight is not None:
            self.add_constraint(
                ArrayFunction(
                    self._compute_weight_constraint,
                    name="weight_surpass",
                    f_type=ArrayFunction.FunctionType.INEQ,
                    jac=self._compute_weight_constraint_jacobian,
                    expr="sum(weights * x) - capacity_weight",
                    input_names=("x",),
                    dim=1,
                )
            )

        if capacity_items is not None:
            self.add_constraint(
                ArrayFunction(
                    self._compute_items_constraint,
                    name="items_surpass",
                    f_type=ArrayFunction.FunctionType.INEQ,
                    jac=self._compute_items_constraint_jacobian,
                    expr="sum(x) - capacity_items",
                    input_names=("x",),
                    dim=1,
                )
            )

    @classmethod
    def create_random(
        cls,
        n_items: int,
        capacity_level: float = 0.1,
        binary: bool = True,
        seed: int = default_seed,
    ) -> Self:
        """Create a knapsack problem with random items.

        The values and the weights of the items are integers
        drawn uniformly between 1 and 99.
        The knapsack is limited in weight only.

        Args:
            n_items: The number of items.
            capacity_level: The weight capacity of the knapsack
                as a fraction of the total weight of the items,
                strictly between 0 and 1.
            binary: Whether each item can be packed at most once.
                Otherwise, the items can be packed any number of times.
            seed: The seed of the random number generator.

        Returns:
            A knapsack problem with random items.

        Raises:
            ValueError: When the number of items is not positive
                or when the capacity level is not strictly between 0 and 1.
        """
        errors = []
        if n_items < 1:
            errors.append(f"n_items is {n_items} instead of a positive integer")

        if not 0.0 < capacity_level < 1.0:
            errors.append(
                f"capacity_level is {capacity_level} "
                "instead of a number strictly between 0 and 1"
            )

        if errors:
            msg = f"A random knapsack problem cannot be created: {'; '.join(errors)}."
            raise ValueError(msg)

        rng = default_rng(seed)
        values = rng.integers(1, 100, size=n_items)
        weights = rng.integers(1, 100, size=n_items)
        return cls(
            values,
            weights,
            binary=binary,
            capacity_weight=capacity_level * weights.sum(),
        )

    def _create_objective(self) -> ArrayFunction:
        """Create the objective.

        Returns:
            The objective.
        """
        return ArrayFunction(
            self._compute_value,
            name=self.__class__.__name__,
            f_type=ArrayFunction.FunctionType.OBJ,
            jac=self._compute_value_jacobian,
            expr="sum(values * x)",
            input_names=("x",),
            dim=1,
        )

    def _compute_value(self, design_variables: NumberArray) -> NumberArray:
        """Compute the value of the knapsack.

        Args:
            design_variables: The design variables vector.

        Returns:
            The value of the knapsack.
        """
        return array([self._values @ design_variables])

    def _compute_value_jacobian(self, design_variables: NumberArray) -> NumberArray:
        """Compute the Jacobian of the value of the knapsack.

        Args:
            design_variables: The design variables vector.

        Returns:
            The Jacobian of the value of the knapsack.
        """
        return atleast_2d(self._values).copy()

    def _compute_weight_constraint(self, design_variables: NumberArray) -> NumberArray:
        """Compute the weight constraint.

        Args:
            design_variables: The design variables vector.

        Returns:
            The excess weight of the knapsack.
        """
        return array([self._weights @ design_variables - self._capacity_weight])

    def _compute_weight_constraint_jacobian(
        self, design_variables: NumberArray
    ) -> NumberArray:
        """Compute the Jacobian of the weight constraint.

        Args:
            design_variables: The design variables vector.

        Returns:
            The Jacobian of the weight constraint.
        """
        return atleast_2d(self._weights).copy()

    def _compute_items_constraint(self, design_variables: NumberArray) -> NumberArray:
        """Compute the constraint on the number of items.

        Args:
            design_variables: The design variables vector.

        Returns:
            The excess number of items in the knapsack.
        """
        return array([design_variables.sum() - self._capacity_items])

    @staticmethod
    def _compute_items_constraint_jacobian(
        design_variables: NumberArray,
    ) -> NumberArray:
        """Compute the Jacobian of the constraint on the number of items.

        Args:
            design_variables: The design variables vector.

        Returns:
            The Jacobian of the constraint on the number of items.
        """
        return ones((1, design_variables.size))
