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
# Contributors:
#    INITIAL AUTHORS - API and implementation and/or documentation
#        :author: Jean-Christophe Giret
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
"""An analytical problem to test the non-early termination of optimization
algorithms."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import ClassVar

from numpy import array
from numpy import zeros

from gemseo.core.function.array_function import ArrayFunction
from gemseo.optimization.problem import OptimizationProblem
from gemseo.space.design import DesignSpace

if TYPE_CHECKING:
    from numpy import ndarray


class X2(OptimizationProblem):
    """A very basic quadratic analytical OptimizationProblem:

    It is used to test the premature termination of some optimization algorithms,
    when the criterion `n_stop_crit_x` is not properly set (see bug #307).

    - Objective to minimize: :math:`x_^2`
    - Analytical optimum: :math:`x^*=0.`
    """

    analytical_solution: ClassVar[tuple[ndarray, ndarray]] = (
        array([0.0]),
        array([0.0]),
    )
    """The design and objective values at the optimum."""

    def __init__(self, initial_value: float = 1.0) -> None:
        """
        Args:
            initial_value: The initial design value of the problem.
        """
        design_space = DesignSpace()
        design_space.add_real_variable(
            "x", lower_bound=-1.0, upper_bound=1.0, value=initial_value
        )
        # The latter design variables are not used in the function
        # This is done on purpose to check that they do not trigger an early
        # termination of the tested optimization algorithm.
        design_space.add_real_variable(
            "a", lower_bound=-1.0, upper_bound=1.0, value=initial_value
        )
        design_space.add_real_variable(
            "b", lower_bound=-1.0, upper_bound=1.0, value=initial_value
        )
        design_space.add_real_variable(
            "c", lower_bound=-1.0, upper_bound=1.0, value=initial_value
        )
        design_space.add_real_variable(
            "d", lower_bound=-1.0, upper_bound=1.0, value=initial_value
        )

        super().__init__(design_space)
        self.objective = ArrayFunction(
            self.__compute_x2,
            name="x2",
            f_type="obj",
            jac=self.__compute_x2_jac,
            expr="x**2",
            input_names=["x", "a", "b", "c", "d"],
        )

    @staticmethod
    def __compute_x2(x_dv: ndarray) -> ndarray:
        """Compute the objective :math:`x^2`.

        Args:
            x_dv: The design variable vector.

        Returns:
            The objective value.
        """
        return array([x_dv[0] ** 2])

    @staticmethod
    def __compute_x2_jac(x_dv: ndarray) -> ndarray:
        """Compute the gradient of the objective.

        Args:
            x_dv: The design variable vector.

        Returns:
            The value of the objective gradient.
        """
        jac = zeros(len(x_dv))
        jac[0] = 2.0 * x_dv[0]
        return jac

    def get_solution(self) -> tuple[ndarray, ndarray]:
        """Compute the analytical solution of the problem.

        Returns:
            The theoretical optimum of the problem.
        """
        return self.analytical_solution
