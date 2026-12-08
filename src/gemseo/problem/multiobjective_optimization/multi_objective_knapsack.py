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
r"""The multi-objective knapsack problem.

Given $n$ items of values $v_1,\ldots,v_n$ and weights $w_1,\ldots,w_n$,

$$
   \begin{aligned}
   \text{minimize the objective function}
   & f_1(x) = -\sum_{i=1}^n v_i x_i \\
   & f_2(x) = \sum_{i=1}^n x_i \\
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

from numpy import array
from numpy import ones
from numpy import vstack

from gemseo.core.function.array_function import ArrayFunction
from gemseo.problem.optimization.knapsack import Knapsack

if TYPE_CHECKING:
    from gemseo.util.typing import NumberArray


class MultiObjectiveKnapsack(Knapsack):
    """The multi-objective knapsack optimization problem.

    With respect to the single-objective
    [Knapsack][gemseo.problem.optimization.knapsack.Knapsack],
    it minimizes the number of items in the knapsack
    in addition to maximizing its value.
    The first objective is the opposite of the value of the knapsack
    and the second one is the number of items,
    both to be minimized.

    All the variants of the
    [Knapsack][gemseo.problem.optimization.knapsack.Knapsack]
    can be built.
    """

    _maximize_objective: ClassVar[bool] = False
    """Whether to maximize the objective."""

    def _create_objective(self) -> ArrayFunction:  # noqa: D102
        return ArrayFunction(
            self._compute_objective,
            name=self.__class__.__name__,
            f_type=ArrayFunction.FunctionType.OBJ,
            jac=self._compute_objective_jacobian,
            expr="[-sum(values * x), sum(x)]",
            input_names=("x",),
            dim=2,
        )

    def _compute_objective(self, design_variables: NumberArray) -> NumberArray:
        """Compute the objectives.

        Args:
            design_variables: The design variables vector.

        Returns:
            The opposite of the value of the knapsack and its number of items.
        """
        return array([-self._values @ design_variables, design_variables.sum()])

    def _compute_objective_jacobian(self, design_variables: NumberArray) -> NumberArray:
        """Compute the Jacobian of the objectives.

        Args:
            design_variables: The design variables vector.

        Returns:
            The Jacobian of the objectives.
        """
        return vstack((-self._values, ones(design_variables.size)))
