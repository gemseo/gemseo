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
"""The sine penalty optimization driver."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
from typing import ClassVar

from numpy import arange
from numpy import array
from numpy import asarray
from numpy import clip
from numpy import float64
from numpy import pi
from numpy import result_type
from numpy import rint
from numpy import searchsorted
from numpy import sin
from numpy import zeros
from scipy.interpolate import PchipInterpolator

from gemseo.core.function.array_function import ArrayFunction
from gemseo.enum._variable_type import VariableType
from gemseo.optimization.core.base_optimization_library import (
    OptimizationAlgorithmDescription,
)
from gemseo.optimization.penalty.base_penalty_optimization import (
    BasePenaltyOptimization,
)
from gemseo.optimization.penalty.settings.sine_penalty_optimization import (
    SinePenaltyOptimization_Settings,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gemseo.optimization.penalty.strategy.settings.base_additive import (
        BaseAdditivePenaltySettings,
    )
    from gemseo.optimization.problem import OptimizationProblem
    from gemseo.util.typing import NumberArray
    from gemseo.util.typing import RealArray

logger = logging.getLogger(__name__)


class _ContinuousIndex:
    r"""The continuous index of the choices of a discrete variable.

    It is the monotone PCHIP interpolation $\sigma$ through the points $(v_j, j)$,
    $v_0 < \dots < v_{N-1}$ being the choices.
    It is evaluated from the coefficients of its cubic pieces
    rather than by SciPy,
    which discards the imaginary part of a complex value,
    so that the complex step differentiates it.
    """

    __breakpoints: RealArray
    """The breakpoints of the cubic pieces, i.e. the choices."""

    __coefficients: RealArray
    """The coefficients of the cubic pieces, of shape `(4, N - 1)`."""

    def __init__(self, choices: RealArray) -> None:
        """
        Args:
            choices: The sorted distinct choices, at least two.
        """  # noqa: D205, D212
        interpolator = PchipInterpolator(choices, arange(choices.size, dtype=float64))
        self.__breakpoints = interpolator.x
        self.__coefficients = interpolator.c

    def compute(self, value: NumberArray) -> tuple[NumberArray, NumberArray]:
        """Compute the continuous index and its derivative.

        Args:
            value: The value of the variable, real or complex.

        Returns:
            The continuous index and its derivative with respect to the value.
        """
        breakpoints = self.__breakpoints
        # The piece is the one the real part lies in,
        # the first or the last one outside the choices.
        piece = clip(
            searchsorted(breakpoints, value.real, side="right") - 1,
            0,
            breakpoints.size - 2,
        )
        c_3, c_2, c_1, c_0 = self.__coefficients[:, piece]
        delta = value - breakpoints[piece]
        index = ((c_3 * delta + c_2) * delta + c_1) * delta + c_0
        derivative = (3 * c_3 * delta + 2 * c_2) * delta + c_1
        return index, derivative

    def project(self, value: complex) -> float:
        """Project a value onto the choices.

        Args:
            value: The value of the variable,
                whose imaginary part is ignored, e.g. with the complex step.

        Returns:
            The choice whose index is the nearest integer
            to the continuous index of the value
            clipped to the interval of the choices,
            outside which this index is not monotone.
        """
        breakpoints = self.__breakpoints
        index, _ = self.compute(
            clip(asarray(value).real, breakpoints[0], breakpoints[-1])
        )
        return breakpoints[int(clip(rint(index), 0, breakpoints.size - 1))]


class _SinePenalty:
    r"""The sine penalty of a component of an integer or discrete variable.

    It is $P(x) = \sin^2(\pi \sigma(z))$,
    where $z$ is the component of the design vector $x$
    and $\sigma$ its continuous index,
    the identity for an integer variable.
    """

    __component: int
    """The index of the component in the design vector."""

    __dimension: int
    """The dimension of the design vector."""

    __continuous_index: _ContinuousIndex | None
    """The continuous index of a discrete variable, `None` for an integer one."""

    def __init__(
        self,
        component: int,
        dimension: int,
        continuous_index: _ContinuousIndex | None,
    ) -> None:
        """
        Args:
            component: The index of the component in the design vector.
            dimension: The dimension of the design vector.
            continuous_index: The continuous index of a discrete variable,
                `None` for an integer one.
        """  # noqa: D205, D212
        self.__component = component
        self.__dimension = dimension
        self.__continuous_index = continuous_index

    def __compute_index(self, x: NumberArray) -> tuple[NumberArray, NumberArray]:
        """Compute the continuous index of the component and its derivative.

        Args:
            x: The design vector.

        Returns:
            The continuous index and its derivative with respect to the component.
        """
        value = asarray(x[self.__component])
        if self.__continuous_index is None:
            return value, array(1.0)

        return self.__continuous_index.compute(value)

    def compute_output(self, x: NumberArray) -> NumberArray:
        """Compute the penalty.

        Args:
            x: The design vector.

        Returns:
            The penalty, in $[0, 1]$ for a real design vector.
        """
        index, _ = self.__compute_index(x)
        return array([sin(pi * index) ** 2])

    def compute_jacobian(self, x: NumberArray) -> NumberArray:
        """Compute the Jacobian of the penalty.

        Args:
            x: The design vector.

        Returns:
            The Jacobian, with one row.
        """
        index, derivative = self.__compute_index(x)
        jacobian = zeros((1, self.__dimension), dtype=result_type(x, float64))
        jacobian[0, self.__component] = pi * sin(2 * pi * index) * derivative
        return jacobian


class SinePenaltyOptimization(
    BasePenaltyOptimization[SinePenaltyOptimization_Settings]
):
    r"""A driver penalizing the integer and discrete variables with sine penalties.

    The integer and discrete variables are relaxed to float ones
    and every component $z$ of such a variable
    is driven towards an admissible value
    by the sine penalty

    $$P(z) = \sin^2(\pi \sigma(z)),$$

    where $\sigma$ is the continuous index of the admissible values:

    - for an integer variable, $\sigma(z) = z$;
    - for a discrete variable with choices $v_0 < \dots < v_{N-1}$,
      $\sigma$ is the monotone PCHIP interpolation
      [@fritsch1980monotone; @fritsch1984method]
      through the points $(v_j, j)$,
      which is continuously differentiable,
      and strictly increasing on $[v_0, v_{N-1}]$,
      even when the choices are unevenly spaced;
      outside this interval, the domain of the relaxed variable,
      it extends its first and last cubic pieces.

    On the domain of the relaxed variables,
    $P$ is zero at the admissible values only
    and its gradient $\pi \sin(2 \pi \sigma(z)) \sigma'(z)$ vanishes there.
    A discrete variable with a single choice is not penalized,
    its domain being this choice.
    Each component has its own penalty,
    named `{name}_sine_penalty` for a scalar variable
    and `{name}[{i}]_sine_penalty` for the component $i$ of a vector one,
    as the indexed names of the variables,
    so that two components never share a penalty name,
    and a single strategy, set by `strategy_settings`, handles them all,
    except for the variables named in `variable_strategy_settings`,
    each of which has its own strategy.
    A tolerance $\tau$ of this strategy places $\sigma(z)$
    within $\arcsin(\sqrt{\tau}) / \pi$ of an integer.

    As for every penalty driver,
    the solution is the best feasible point of the database of the problem,
    which receives the outer iterates rounded to admissible values,
    i.e. integers and choices,
    so that `problem.optimum` is this solution;
    it may come from an earlier outer iterate than the last one.
    A component $z$ of a discrete variable is rounded
    to the choice $v_j$ whose index $j$ is the nearest integer to $\sigma(z)$,
    i.e. the choice the sine penalty drives $z$ towards,
    which may not be the nearest choice to $z$ when the choices are unevenly spaced,
    e.g. $z = 5.4$ is rounded to $10$ for the choices $0, 1, 10$.

    The penalty has a local minimum at every admissible value,
    so the penalized problem is multimodal;
    the continuation,
    starting with a small coefficient,
    mitigates this.
    """

    ALGORITHM_INFOS: ClassVar[dict[str, OptimizationAlgorithmDescription]] = {
        "SinePenaltyOptimization": OptimizationAlgorithmDescription(
            algorithm_name="SinePenaltyOptimization",
            description=(
                "Relax the integer and discrete variables "
                "and drive them towards admissible values with sine penalties."
            ),
            internal_algorithm_name="SinePenaltyOptimization",
            handle_equality_constraints=True,
            handle_inequality_constraints=True,
            handle_integer_variables=True,
            handle_discrete_variables=True,
            settings_class=SinePenaltyOptimization_Settings,
        )
    }

    _penalty_name_suffix: ClassVar[str] = "_sine_penalty"
    """The suffix of the name of a sine penalty."""

    __discrete_components: dict[int, _ContinuousIndex]
    """The continuous indices of the penalized discrete components.

    They are bound to the indices of the components in the design vector.
    """

    def __init__(self, algo_name: str = "SinePenaltyOptimization") -> None:  # noqa: D107
        super().__init__(algo_name)

    def _reset(self) -> None:
        super()._reset()
        self.__discrete_components = {}

    def _create_penalties(
        self, problem: OptimizationProblem
    ) -> Sequence[tuple[BaseAdditivePenaltySettings, Sequence[ArrayFunction]]]:
        design_space = problem.design_space
        dimension = design_space.dimension
        name_to_penalties: dict[str, list[ArrayFunction]] = {}
        self.__discrete_components = {}
        for name, variable in design_space.variables.items():
            if variable.type == VariableType.INTEGER:
                continuous_index = None
            elif variable.type == VariableType.DISCRETE:
                choices = variable.choices
                if choices.size == 1:
                    continue

                continuous_index = _ContinuousIndex(choices)
            else:
                continue

            components = design_space.get_variables_indexes([name])
            penalties = name_to_penalties[name] = []
            for i, component in enumerate(components):
                if continuous_index is not None:
                    self.__discrete_components[int(component)] = continuous_index

                penalty = _SinePenalty(int(component), dimension, continuous_index)
                suffix = self._penalty_name_suffix
                penalties.append(
                    ArrayFunction(
                        penalty.compute_output,
                        name=(
                            f"{name}{suffix}"
                            if components.size == 1
                            else f"{name}[{i}]{suffix}"
                        ),
                        jac=penalty.compute_jacobian,
                    )
                )

        settings = self._settings
        variable_strategy_settings = settings.variable_strategy_settings
        unknown_names = sorted(variable_strategy_settings.keys() - name_to_penalties)
        if unknown_names:
            msg = (
                "The variable strategy settings name variables "
                "that are neither integer variables "
                "nor discrete variables with several choices: "
                f"{', '.join(unknown_names)}."
            )
            raise ValueError(msg)

        if not name_to_penalties:
            logger.warning(
                "The problem has no integer variable "
                "and no discrete variable with several choices; "
                "%s runs its sub-driver once, without penalty.",
                self._algo_name,
            )
            return []

        shared_penalties = [
            penalty
            for name, penalties in name_to_penalties.items()
            if name not in variable_strategy_settings
            for penalty in penalties
        ]
        strategies = [
            (strategy_settings, name_to_penalties[name])
            for name, strategy_settings in variable_strategy_settings.items()
        ]
        if shared_penalties:
            strategies.insert(0, (settings.strategy_settings, shared_penalties))

        return strategies

    def _project_onto_declared_domain(self, x: NumberArray) -> NumberArray:
        # The sine penalty of a component of a discrete variable
        # drives its continuous index towards the nearest integer,
        # so the component is set at the choice of this index,
        # rather than at its nearest choice,
        # which may differ for unevenly spaced choices.
        if self.__discrete_components:
            x = x.astype(result_type(x, float64))
            for component, continuous_index in self.__discrete_components.items():
                x[component] = continuous_index.project(x[component])

        return super()._project_onto_declared_domain(x)
