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
r"""Mixed-integer maximization of a bivariate quadratic.

This unconstrained problem mixes an integer variable and a real one,
to test the optimization algorithms handling mixed variables:

$$
   \begin{aligned}
   \text{maximize the objective function}
   & f(x_1, x_2) = x_1 + x_2^2 \\
   \text{with respect to the integer design variable}&x_1 \\
   \text{and the real design variable}&x_2 \\
   \text{subject to the bound constraints}
   & -5 \leq x_1 \leq 5\\
   & -5.0 \leq x_2 \leq 4.0
   \end{aligned}
$$

The maximum is $f(5, -5) = 30$.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from numpy import array

from gemseo.core.function.array_function import ArrayFunction
from gemseo.optimization.problem import OptimizationProblem
from gemseo.space.design import DesignSpace

if TYPE_CHECKING:
    from gemseo.util.typing import NumberArray
    from gemseo.util.typing import RealArray


class AnalyticBivariateQuadratic(OptimizationProblem):
    """Mixed-integer maximization of a bivariate quadratic."""

    def __init__(self) -> None:  # noqa: D107
        design_space = DesignSpace()
        design_space.add_integer_variable("x1", lower_bound=-5, upper_bound=5, value=0)
        design_space.add_real_variable(
            "x2", lower_bound=-5.0, upper_bound=4.0, value=0.0
        )
        super().__init__(design_space)
        self.objective = ArrayFunction(
            self._compute_objective,
            name=self.__class__.__name__,
            f_type=ArrayFunction.FunctionType.OBJ,
            jac=self._compute_objective_jacobian,
            expr="x1 + x2**2",
            input_names=("x1", "x2"),
            dim=1,
        )
        self.minimize_objective = False

    @staticmethod
    def _compute_objective(design_variables: NumberArray) -> NumberArray:
        """Compute the objective.

        Args:
            design_variables: The design variables vector.

        Returns:
            The value of the objective.
        """
        x1, x2 = design_variables
        return array([x1 + x2**2])

    @staticmethod
    def _compute_objective_jacobian(design_variables: NumberArray) -> NumberArray:
        """Compute the Jacobian of the objective.

        Args:
            design_variables: The design variables vector.

        Returns:
            The Jacobian of the objective w.r.t. the design variables.
        """
        return array([[1.0, 2.0 * design_variables[1]]])

    @staticmethod
    def get_solution() -> tuple[RealArray, float]:
        """Return the analytical solution of the problem.

        Returns:
            The design variables and the maximum of the objective.
            [OptimizationResult.f_opt][gemseo.optimization.result.OptimizationResult.f_opt]
            stores the opposite of this maximum
            when the problem uses the standardized objective,
            which is the default.
        """
        return array([5.0, -5.0]), 30.0
