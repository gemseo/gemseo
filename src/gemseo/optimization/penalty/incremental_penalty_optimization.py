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
"""The incremental penalty optimization driver."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import ClassVar

from numpy import arange
from numpy import atleast_1d
from numpy import float64
from numpy import result_type
from numpy import zeros

from gemseo.core.function.array_function import ArrayFunction
from gemseo.optimization.core.base_optimization_library import (
    OptimizationAlgorithmDescription,
)
from gemseo.optimization.penalty.base_penalty_optimization import (
    BasePenaltyOptimization,
)
from gemseo.optimization.penalty.settings.incremental_penalty_optimization import (
    IncrementalPenaltyOptimization_Settings,
)
from gemseo.space.encoding.incremental import SpaceIncrementalEncoding

if TYPE_CHECKING:
    from gemseo.optimization.problem import OptimizationProblem
    from gemseo.space.encoding.incremental import _EncodedComponent
    from gemseo.util.typing import NumberArray
    from gemseo.util.typing import RealArray


class _VariancePenalty:
    r"""The variance penalty of the increments of an encoded component.

    With the admissible values $u_1 < \dots < u_N$ of the component,
    or their ranks,
    and the differences $\delta_k = u_{k+1} - u_k$,
    the increments $\beta$ stand for the value
    $u_1 + \sum_k \beta_k \delta_k$
    and for the weights $w_1 = 1 - \beta_1$,
    $w_k = \beta_{k-1} - \beta_k$ and $w_N = \beta_{N-1}$ of the admissible values.
    The penalty is the variance of the admissible value under these weights,
    divided by its largest value $(u_N - u_1)^2 / 4$:

    $$P(\beta) = \frac{4}{(u_N - u_1)^2}
    \left(\sum_k \beta_k \delta_k (u_{k+1} + u_k - 2 u_1)
    - \Big(\sum_k \beta_k \delta_k\Big)^2\right).$$
    """

    __increment_slice: slice
    """The slice of the increments of the component in the encoded space."""

    __dimension: int
    """The dimension of the encoded space."""

    __linear_coefficients: RealArray
    r"""The coefficients $\delta_k (u_{k+1} + u_k - 2 u_1)$, normalized."""

    __differences: RealArray
    r"""The differences $\delta_k$, normalized."""

    def __init__(
        self,
        component: _EncodedComponent,
        dimension: int,
        use_value_distances: bool,
    ) -> None:
        """
        Args:
            component: The encoded component.
            dimension: The dimension of the encoded space.
            use_value_distances: Whether to use the admissible values
                rather than their ranks.
        """  # noqa: D205, D212
        values = component.values
        u = values if use_value_distances else arange(values.size, dtype=float64)
        differences = u[1:] - u[:-1]
        scale = 2.0 / (u[-1] - u[0])
        self.__increment_slice = component.increment_slice
        self.__dimension = dimension
        self.__differences = scale * differences
        self.__linear_coefficients = (
            scale**2 * differences * (u[1:] + u[:-1] - 2.0 * u[0])
        )

    def compute_output(self, value: NumberArray) -> NumberArray:
        """Compute the penalty.

        Args:
            value: A value of the encoded space.

        Returns:
            The penalty.
        """
        increments = value[self.__increment_slice]
        return atleast_1d(
            self.__linear_coefficients @ increments
            - (self.__differences @ increments) ** 2
        )

    def compute_jacobian(self, value: NumberArray) -> NumberArray:
        """Compute the Jacobian of the penalty.

        Args:
            value: A value of the encoded space.

        Returns:
            The Jacobian of the penalty.
        """
        increments = value[self.__increment_slice]
        jacobian = zeros((1, self.__dimension), dtype=result_type(value.dtype, float64))
        jacobian[0, self.__increment_slice] = (
            self.__linear_coefficients
            - 2.0 * (self.__differences @ increments) * self.__differences
        )
        return jacobian


class IncrementalPenaltyOptimization(
    BasePenaltyOptimization[IncrementalPenaltyOptimization_Settings]
):
    r"""A driver encoding the integer and discrete variables by increments.

    Every component $d$ of an integer or discrete variable
    with admissible values $v_1 < \dots < v_N$,
    i.e. the integers between its bounds, which must be finite,
    or its choices,
    is replaced by $N - 1$ increments $\beta_k \in [0, 1]$,
    $d = v_1 + \sum_k \beta_k (v_{k+1} - v_k)$,
    under the ordering constraints $\beta_{k+1} \leq \beta_k$,
    as [SpaceIncrementalEncoding][gemseo.space.encoding.incremental.SpaceIncrementalEncoding]
    does [@markowitz1957solution];
    the functions of the problem are evaluated at this relaxed value $d$.
    The increments of a component are driven towards binary values,
    which stand for an admissible value,
    by the variance penalty

    $$P(\beta) = \frac{4}{(u_N - u_1)^2}
    \left(\sum_{k=1}^N w_k u_k^2 - \Big(\sum_{k=1}^N w_k u_k\Big)^2\right),$$

    i.e. the variance of the admissible value
    under the weights $w_1 = 1 - \beta_1$,
    $w_k = \beta_{k-1} - \beta_k$ and $w_N = \beta_{N-1}$
    that the increments stand for,
    divided by its largest value;
    $u$ are the admissible values,
    or their ranks if `use_value_distances` is `False`.
    It is zero at binary increments only, under the ordering constraints,
    and it costs more to mix distant admissible values than close ones.
    $P$ is a concave quadratic function,
    so that it has no other local minimum than the binary increments;
    with the admissible values,
    it is of rank one,
    concave along the direction changing $d$
    and linear when $d$ is fixed.
    A component with a single admissible value is neither encoded nor penalized.
    Each component has its own penalty,
    named `{name}_incremental_penalty` for a scalar variable
    and `{name}[{i}]_incremental_penalty` for the component $i$ of a vector one,
    as the indexed names of the variables,
    so that two components never share a penalty name,
    and a single strategy, set by `strategy_settings`, handles them all,
    except for the variables named in `variable_strategy_settings`,
    each of which has its own strategy.

    Each outer iterate is decoded to the admissible value nearest to $d$,
    an integer being rounded half to even
    and a tie between two choices going to the lowest one.
    As for every penalty driver,
    the solution is the best feasible point of the database of the problem,
    which receives these admissible values,
    so that `problem.optimum` is this solution;
    it may come from an earlier outer iterate than the last one.

    A component of an integer variable has as many increments
    as there are integers between its bounds, minus one,
    so a wide range of integers makes large sub-problems;
    an integer variable with more admissible values than
    [max_n_admissible_values][gemseo.space.encoding.incremental.SpaceIncrementalEncoding.max_n_admissible_values],
    summed over its components,
    is refused.
    Since the increments are subject to ordering constraints,
    which are inequality constraints,
    the sub-driver must handle inequality constraints
    as soon as a component has more than two admissible values.
    """  # noqa: E501

    ALGORITHM_INFOS: ClassVar[dict[str, OptimizationAlgorithmDescription]] = {
        "IncrementalPenaltyOptimization": OptimizationAlgorithmDescription(
            algorithm_name="IncrementalPenaltyOptimization",
            description=(
                "Encode the integer and discrete variables by increments "
                "and drive them towards admissible values with variance penalties."
            ),
            internal_algorithm_name="IncrementalPenaltyOptimization",
            handle_equality_constraints=True,
            handle_inequality_constraints=True,
            handle_integer_variables=True,
            handle_discrete_variables=True,
            settings_class=IncrementalPenaltyOptimization_Settings,
        )
    }

    _penalty_name_suffix: ClassVar[str] = "_incremental_penalty"
    """The suffix of the name of a variance penalty."""

    __encoding: SpaceIncrementalEncoding | None
    """The encoding of the design space of the problem, if any variable is encoded."""

    def __init__(self, algo_name: str = "IncrementalPenaltyOptimization") -> None:  # noqa: D107
        super().__init__(algo_name)

    def _reset(self) -> None:
        super()._reset()
        self.__encoding = None

    def _create_encoding(
        self, problem: OptimizationProblem
    ) -> tuple[SpaceIncrementalEncoding, ArrayFunction] | None:
        encoding = SpaceIncrementalEncoding(problem.design_space)
        if not encoding.encoded_names:
            return None

        self.__encoding = encoding
        return encoding, encoding.create_decoding_function()

    def _create_variable_penalties(
        self, problem: OptimizationProblem
    ) -> dict[str, list[ArrayFunction]]:
        encoding = self.__encoding
        name_to_penalties: dict[str, list[ArrayFunction]] = {}
        if encoding is not None:
            dimension = encoding.encoded_space.dimension
            use_value_distances = self._settings.use_value_distances
            suffix = self._penalty_name_suffix
            for name, components in encoding._name_to_components.items():
                for i, component in enumerate(components):
                    if component.values.size == 1:
                        continue

                    penalty = _VariancePenalty(
                        component, dimension, use_value_distances
                    )
                    name_to_penalties.setdefault(name, []).append(
                        ArrayFunction(
                            penalty.compute_output,
                            name=(
                                f"{name}{suffix}"
                                if len(components) == 1
                                else f"{name}[{i}]{suffix}"
                            ),
                            jac=penalty.compute_jacobian,
                        )
                    )

        return name_to_penalties
