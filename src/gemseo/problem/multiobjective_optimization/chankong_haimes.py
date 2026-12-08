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
r"""Chankong and Haimes multi-objective problem.

The Chankong-Haimes problem [@chankong1983multiobjective] reads

$$
   \begin{aligned}
   \text{minimize the objective function}
   & f_1(x, y) = 2 + (x - 2)^2 + (y - 1)^2 \\
   & f_2(x, y) = 9x - (y - 1)^2 \\
   \text{with respect to the design variables}&x,\,y \\
   \text{subject to the general constraints}
   & g_1(x, y) = x^2 + y^2 - 225 \leq 0\\
   & g_2(x, y) = x - 3y + 10 \leq 0\\
   \text{subject to the bound constraints}
   & -20.0 \leq x \leq 20.0\\
   & -20.0 \leq y \leq 20.0
   \end{aligned}
$$
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from numpy import array

from gemseo.core.function.array_function import ArrayFunction
from gemseo.optimization.problem import OptimizationProblem
from gemseo.space.design import DesignSpace

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gemseo.util.typing import NumberArray


class ChankongHaimes(OptimizationProblem):
    """The Chankong and Haimes optimization problem."""

    def __init__(
        self,
        lower_bound: float = -20.0,
        upper_bound: float = 20.0,
        initial_guess: Sequence[float] | None = None,
    ) -> None:
        """
        Args:
            lower_bound: The lower bound (common value to all variables).
            upper_bound: The upper bound (common value to all variables).
            initial_guess: The initial guess for the optimal solution.
                If `None`, use the centre of the bounds.
        """  # noqa: D205 D212
        design_space = DesignSpace()
        design_space.add_real_variable(
            "x", lower_bound=lower_bound, upper_bound=upper_bound
        )
        design_space.add_real_variable(
            "y", lower_bound=lower_bound, upper_bound=upper_bound
        )
        if initial_guess is None:
            centre = (lower_bound + upper_bound) / 2
            initial_guess = (centre, centre)

        design_space.set_current_value(array(initial_guess))
        super().__init__(design_space)

        self.objective = ArrayFunction(
            self._compute_objective,
            name=self.__class__.__name__,
            f_type=ArrayFunction.FunctionType.OBJ,
            jac=self._compute_objective_jacobian,
            expr="[2 + (x-2)**2 + (y-1)**2, 9*x - (y-1)**2]",
            input_names=("x", "y"),
            dim=2,
        )
        self.add_constraint(
            ArrayFunction(
                self._compute_constraint_1,
                name="ineq1",
                f_type=ArrayFunction.FunctionType.INEQ,
                jac=self._compute_constraint_1_jacobian,
                expr="x**2 + y**2 - 225",
                input_names=("x", "y"),
                dim=1,
            )
        )
        self.add_constraint(
            ArrayFunction(
                self._compute_constraint_2,
                name="ineq2",
                f_type=ArrayFunction.FunctionType.INEQ,
                jac=self._compute_constraint_2_jacobian,
                expr="x - 3*y + 10",
                input_names=("x", "y"),
                dim=1,
            )
        )

    @staticmethod
    def _compute_objective(design_variables: NumberArray) -> NumberArray:
        """Compute the objectives.

        Args:
            design_variables: The design variables vector.

        Returns:
            The values of the objectives.
        """
        x, y = design_variables
        return array([2.0 + (x - 2.0) ** 2 + (y - 1.0) ** 2, 9.0 * x - (y - 1.0) ** 2])

    @staticmethod
    def _compute_objective_jacobian(design_variables: NumberArray) -> NumberArray:
        """Compute the Jacobian of the objectives.

        Args:
            design_variables: The design variables vector.

        Returns:
            The Jacobian of the objectives w.r.t. the design variables.
        """
        x, y = design_variables
        return array([
            [2.0 * (x - 2.0), 2.0 * (y - 1.0)],
            [9.0, -2.0 * (y - 1.0)],
        ])

    @staticmethod
    def _compute_constraint_1(design_variables: NumberArray) -> NumberArray:
        """Compute the first constraint.

        Args:
            design_variables: The design variables vector.

        Returns:
            The value of the first constraint.
        """
        x, y = design_variables
        return array([x**2 + y**2 - 225.0])

    @staticmethod
    def _compute_constraint_1_jacobian(design_variables: NumberArray) -> NumberArray:
        """Compute the Jacobian of the first constraint.

        Args:
            design_variables: The design variables vector.

        Returns:
            The Jacobian of the first constraint w.r.t. the design variables.
        """
        x, y = design_variables
        return array([[2.0 * x, 2.0 * y]])

    @staticmethod
    def _compute_constraint_2(design_variables: NumberArray) -> NumberArray:
        """Compute the second constraint.

        Args:
            design_variables: The design variables vector.

        Returns:
            The value of the second constraint.
        """
        x, y = design_variables
        return array([x - 3.0 * y + 10.0])

    @staticmethod
    def _compute_constraint_2_jacobian(design_variables: NumberArray) -> NumberArray:
        """Compute the Jacobian of the second constraint.

        Args:
            design_variables: The design variables vector.

        Returns:
            The Jacobian of the second constraint w.r.t. the design variables.
        """
        return array([[1.0, -3.0]])
