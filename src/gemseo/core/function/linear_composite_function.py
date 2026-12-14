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
"""Linear composite function."""

from __future__ import annotations

from typing import TYPE_CHECKING

from numpy import atleast_1d

from gemseo.core.function.array_function import ArrayFunction
from gemseo.util._compatibility.scipy import sparse_classes
from gemseo.util.string import pretty_str

if TYPE_CHECKING:
    from gemseo.util.typing import RealArray


class LinearCompositeFunction(ArrayFunction):
    r"""Linear composite function.

    Given a matrix $A$ of shape $(m, n)$,
    a function $f$ whose input has $m$ components
    and an input vector $x$ of $n$ components,
    the linear composite function outputs $f(Ax)$
    and its Jacobian is $J_f(Ax)A$.
    """

    _function: ArrayFunction
    r"""The function $f$."""

    _matrix: RealArray
    r"""The matrix $A$ of shape $(m, n)$."""

    def __init__(
        self,
        function: ArrayFunction,
        matrix: RealArray,
    ) -> None:
        r"""
        Args:
            function: The function $f$.
            matrix: The matrix $A$ of shape $(m, n)$.
        """  # noqa: D205, D212, D415
        self._function = function
        self._matrix = matrix
        input_names = function.input_names
        if len(input_names) == 1:
            x = function.input_names[0]
        else:
            x = f"({pretty_str(function.input_names, use_and=False)})'"

        super().__init__(
            self._restricted_function,
            f"[{function.name} o A]",
            jac=self._restricted_jac,
            f_type=function.f_type,
            expr=f"{function.name}(A.{x})",
            input_names=function.input_names,
            dim=function.dim,
            output_names=function.output_names,
        )

    def _restricted_function(self, x_vect: RealArray) -> RealArray:
        """Evaluate $f(Ax)$.

        Args:
            x_vect: The input vector $x$.

        Returns:
            The value $f(Ax)$.
        """
        return self._function.evaluate(self._matrix.dot(x_vect))

    def _restricted_jac(self, x_vect: RealArray) -> RealArray:
        """Compute the Jacobian of $f(Ax)$.

        Args:
            x_vect: The input vector $x$.

        Returns:
            The Jacobian $J_f(Ax)A$.
        """
        jacobian = self._function.jac(self._matrix.dot(x_vect))
        if isinstance(jacobian, sparse_classes):
            return jacobian @ self._matrix

        return atleast_1d(jacobian) @ self._matrix
