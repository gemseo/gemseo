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

"""The incremental encoding of the integer and discrete variables of a design space."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import ClassVar
from typing import Final

from numpy import arange
from numpy import asarray
from numpy import clip
from numpy import concatenate
from numpy import diff
from numpy import float64
from numpy import int64
from numpy import isfinite
from numpy import ones
from numpy import result_type
from numpy import rint
from numpy import unique
from numpy import zeros
from scipy.sparse import csr_array

from gemseo.core.function.array_function import ArrayFunction
from gemseo.core.function.linear_function import LinearFunction
from gemseo.enum import VariableType
from gemseo.space.design import DesignSpace
from gemseo.space.encoding.base import BaseSpaceEncoding
from gemseo.space.variable.factory import deterministic_variable_factory

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Mapping

    from gemseo.space.variable import DiscreteVariable
    from gemseo.util.typing import IntegerArray
    from gemseo.util.typing import NumberArray
    from gemseo.util.typing import RealArray

_max_exact_integer: Final[int] = 2**53
"""The largest absolute value up to which every integer is exactly a float64 number."""


@dataclass(frozen=True, eq=False)
class _EncodedComponent:
    """A component of a variable encoded by increments.

    The components of the encoded variables
    are given by `SpaceIncrementalEncoding._name_to_components`.
    """

    index: int
    """The index of the component in the original space."""

    values: RealArray
    """The admissible values of the component, sorted in ascending order.

    The array is read-only.
    """

    increment_slice: slice
    """The slice of the increments of the component in the encoded space.

    It is empty for a component with a single admissible value.
    """

    discrete_variable: DiscreteVariable | None
    """The discrete variable of the component, `None` for an integer variable."""

    def __post_init__(self) -> None:
        self.values.setflags(write=False)

    @property
    def is_integer(self) -> bool:
        """Whether the component is a component of an integer variable."""
        return self.discrete_variable is None

    @property
    def differences(self) -> RealArray:
        """The differences between two consecutive admissible values."""
        return diff(self.values)


class _RelaxedDecoding:
    r"""The map from an encoded value to the relaxed value of the original space.

    It computes $M\beta + b$ through the weights $w = A\beta + e$
    of the admissible values of each component,
    $w_1 = 1 - \beta_1$, $w_k = \beta_{k-1} - \beta_k$ and $w_N = \beta_{N-1}$,
    as $\sum_k w_k v_k$,
    so that binary increments give an admissible value exactly,
    without the rounding errors of a sum of differences.
    """

    __carried_matrix: csr_array
    """The matrix copying the components carried over."""

    __jacobian: csr_array
    r"""The matrix $M$, the Jacobian of the map."""

    __offset: RealArray
    r"""The offset $b$ of the map, read-only."""

    __values_matrix: csr_array
    """The matrix summing the admissible values weighted by the weights."""

    __weights_matrix: csr_array
    r"""The matrix $A$ of the weights $w = A\beta + e$."""

    __weights_offset: RealArray
    r"""The offset $e$ of the weights $w = A\beta + e$."""

    def __init__(
        self,
        weights_matrix: csr_array,
        weights_offset: RealArray,
        values_matrix: csr_array,
        carried_matrix: csr_array,
    ) -> None:
        r"""
        Args:
            weights_matrix: The matrix $A$ of the weights $w = A\beta + e$.
            weights_offset: The offset $e$ of the weights $w = A\beta + e$.
            values_matrix: The matrix summing the admissible values
                weighted by the weights.
            carried_matrix: The matrix copying the components carried over.
        """  # noqa: D205, D212
        self.__weights_matrix = weights_matrix
        self.__weights_offset = weights_offset
        self.__values_matrix = values_matrix
        self.__carried_matrix = carried_matrix
        self.__jacobian = csr_array(values_matrix @ weights_matrix + carried_matrix)
        self.__offset = values_matrix @ weights_offset
        # The offset is shared by every call;
        # it is read-only, since a change of the returned array
        # would change the decoding.
        self.__offset.setflags(write=False)

    @property
    def jacobian(self) -> csr_array:
        r"""The matrix $M$, the Jacobian of the map."""
        return self.__jacobian

    @property
    def offset(self) -> RealArray:
        r"""The offset $b$ of the map, read-only."""
        return self.__offset

    def compute_output(self, value: NumberArray) -> NumberArray:
        """Compute the relaxed value of the original space.

        Args:
            value: Values of the encoded space,
                with any leading shape followed by the dimension of this space.

        Returns:
            The relaxed values of the original space.
        """
        # The sparse products require a 2-D array.
        leading_shape = value.shape[:-1]
        value_2d = value.reshape(-1, value.shape[-1])
        weights = value_2d @ self.__weights_matrix.T + self.__weights_offset
        output = weights @ self.__values_matrix.T + value_2d @ self.__carried_matrix.T
        return output.reshape(*leading_shape, output.shape[-1])

    def compute_jacobian(self, value: NumberArray) -> csr_array:
        """Compute the Jacobian of the map.

        Args:
            value: A value of the encoded space.

        Returns:
            The Jacobian of the map.
        """
        return self.__jacobian


class SpaceIncrementalEncoding(BaseSpaceEncoding):
    r"""The incremental encoding of the integer and discrete variables of a space.

    A component $d$ of an encoded variable
    with admissible values $v_1 < \dots < v_N$,
    i.e. the integers between its bounds for an integer variable,
    which must be finite
    and must not exceed $2^{53}$ in absolute value,
    so that every admissible value is exactly a floating-point number,
    and its choices for a discrete variable,
    is replaced by $N - 1$ increments $\beta_k$:

    $$d = v_1 + \sum_{k=1}^{N-1} \beta_k (v_{k+1} - v_k).$$

    This is the incremental formulation of Markowitz and Manne
    [@markowitz1957solution]:
    the admissible value $v_j$ is encoded by the decreasing binary increments
    $\beta_k = 1$ for $k < j$ and $\beta_k = 0$ otherwise.
    In the encoded space,
    every encoded variable is replaced by an integer variable
    named after it with the suffix `_increments`,
    e.g. `x_increments` for `x`,
    bounded by $0$ and $1$,
    holding the increments of its components one after the other.
    The other variables are carried over as they are,
    as well as a variable whose components all have a single admissible value.
    An integer variable to encode must not have more than
    [max_n_admissible_values][gemseo.space.encoding.incremental.SpaceIncrementalEncoding.max_n_admissible_values]
    admissible values,
    summed over its components.

    A value of the original space is encoded
    only when the value of each encoded component is admissible.

    A value of the encoded space is decoded
    by computing the value $d$ above,
    which [matrix][gemseo.space.encoding.incremental.SpaceIncrementalEncoding.matrix]
    and [offset][gemseo.space.encoding.incremental.SpaceIncrementalEncoding.offset]
    express on the whole vector as $M\beta + b$,
    and by choosing the admissible value nearest to it:
    an integer component is rounded half to even and clipped to its bounds,
    and a discrete component is snapped to its nearest choice,
    a tie going to the lowest one,
    as the projection of a relaxed design space does.
    Increments with a NaN or infinite component are rejected.
    The components carried over are returned as they are, unchecked.

    [create_constraints][gemseo.space.encoding.incremental.SpaceIncrementalEncoding.create_constraints]
    returns, for each encoded variable `x` with a component
    of more than two admissible values,
    the ordering constraints $\beta_{k+1} - \beta_k \leq 0$
    of the increments of each component,
    named `x_increments_ordering`.

    The name of the increments of an encoded variable
    cannot be the name of a variable carried over.
    """  # noqa: E501

    _increments_suffix: ClassVar[str] = "_increments"
    """The suffix naming the increments of an encoded variable in the encoded space.

    The variable `x_increments` holds the increments of the encoded variable `x`.
    """

    max_n_admissible_values: ClassVar[int] = 1_000_000
    """The maximum number of admissible values of an integer variable to encode.

    The admissible values are summed over the components of the variable.
    A component has as many increments as admissible values, minus one,
    so an integer variable with more admissible values is refused.
    """

    __carried_encoded_indices: IntegerArray
    """The indices, in the encoded space, of the components carried over."""

    __carried_indices: IntegerArray
    """The indices, in the original space, of the components carried over."""

    __encoded_dimension: int
    """The dimension of the encoded space."""

    __increment_indices: IntegerArray
    """The indices, in the encoded space, of the increments."""

    __relaxed_decoding: _RelaxedDecoding
    r"""The map $M\beta + b$ to the relaxed original space."""

    _name_to_components: dict[str, tuple[_EncodedComponent, ...]]
    """The components of the encoded variables bound to their names."""

    def __init__(
        self,
        space: DesignSpace,
        encode_discrete: bool = True,
        encode_integer: bool = True,
    ) -> None:
        """
        Args:
            encode_discrete: Whether the discrete variables are encoded.
            encode_integer: Whether the integer variables are encoded.

        Raises:
            ValueError: When an integer variable to encode has an infinite bound
                or a bound larger than $2^{53}$ in absolute value,
                when an integer variable to encode
                has more admissible values than
                [max_n_admissible_values][gemseo.space.encoding.incremental.SpaceIncrementalEncoding.max_n_admissible_values],
                summed over its components,
                or when the name of the increments of an encoded variable
                is the name of a variable carried over.
        """  # noqa: D205, D212, E501
        super().__init__(space)
        name_to_indices = space.variables.name_to_indices
        name_to_components = {}
        carried_names = set()
        carried_indices = []
        carried_encoded_indices = []
        infinite_names = []
        too_large_names = []
        too_wide_names = []
        max_n_admissible_values = self.max_n_admissible_values
        encoded_start = 0
        for name, variable in space.variables.items():
            indices = name_to_indices[name]
            if variable.type == VariableType.DISCRETE and encode_discrete:
                choices = unique(asarray(variable.choices, dtype=float64))
                component_values = [choices] * len(indices)
            elif variable.type == VariableType.INTEGER and encode_integer:
                lower_bound = asarray(variable.lower_bound)
                upper_bound = asarray(variable.upper_bound)
                if not (isfinite(lower_bound).all() and isfinite(upper_bound).all()):
                    infinite_names.append(name)
                    continue

                # The admissible values are float64 numbers,
                # which represent exactly the integers up to 2**53 in absolute value;
                # the bounds are compared in their own type, without rounding.
                if (lower_bound < -_max_exact_integer).any() or (
                    upper_bound > _max_exact_integer
                ).any():
                    too_large_names.append(name)
                    continue

                lower_bound = lower_bound.astype(int64)
                upper_bound = upper_bound.astype(int64)
                # The admissible values are summed over the components
                # in Python integers, which do not overflow.
                n_values = sum(map(int, upper_bound - lower_bound)) + upper_bound.size
                if n_values > max_n_admissible_values:
                    too_wide_names.append(f"{name} ({n_values})")
                    continue

                component_values = [
                    arange(lower, upper + 1, dtype=int64).astype(float64)
                    for lower, upper in zip(lower_bound, upper_bound, strict=True)
                ]
            else:
                component_values = []

            if sum(values.size - 1 for values in component_values) == 0:
                size = len(indices)
                carried_names.add(name)
                carried_indices.extend(indices)
                carried_encoded_indices.extend(
                    range(encoded_start, encoded_start + size)
                )
                encoded_start += size
                continue

            components = []
            for index, values in zip(indices, component_values, strict=True):
                n_increments = values.size - 1
                components.append(
                    _EncodedComponent(
                        int(index),
                        values,
                        slice(encoded_start, encoded_start + n_increments),
                        None if variable.type == VariableType.INTEGER else variable,
                    )
                )
                encoded_start += n_increments

            name_to_components[name] = tuple(components)

        if infinite_names:
            msg = (
                f"{type(self).__name__} cannot encode an integer variable "
                "with an infinite bound, "
                "since its admissible values are the integers between its bounds: "
                f"{', '.join(infinite_names)}."
            )
            raise ValueError(msg)

        if too_large_names:
            msg = (
                f"{type(self).__name__} cannot encode an integer variable "
                "with a bound larger than 2**53 in absolute value, "
                "since its admissible values would not all be "
                "floating-point numbers exactly: "
                f"{', '.join(too_large_names)}."
            )
            raise ValueError(msg)

        if too_wide_names:
            msg = (
                f"{type(self).__name__} cannot encode an integer variable "
                f"with more than {max_n_admissible_values} admissible values "
                "summed over its components, "
                "since each of them but one per component needs an increment; "
                "the variables with their numbers of admissible values: "
                f"{', '.join(too_wide_names)}; "
                f"increase {type(self).__name__}.max_n_admissible_values "
                "to encode them."
            )
            raise ValueError(msg)

        self.__check_increments_names(name_to_components, carried_names)
        self._name_to_components = name_to_components
        self.__carried_indices = asarray(carried_indices, dtype=int64)
        self.__carried_encoded_indices = asarray(carried_encoded_indices, dtype=int64)
        self.__encoded_dimension = encoded_start
        self.__increment_indices = asarray(
            [
                index
                for components in name_to_components.values()
                for component in components
                for index in range(
                    component.increment_slice.start, component.increment_slice.stop
                )
            ],
            dtype=int64,
        )
        self.__relaxed_decoding = self.__create_relaxed_decoding()
        # The encoded space is created now,
        # so that it matches the components computed above
        # even if the original space changes afterwards.
        # With nothing to encode,
        # the encoded space is the original space itself
        # and follows its changes,
        # as a changed space calls for a new encoding anyway.
        _ = self.encoded_space

    def __create_relaxed_decoding(self) -> _RelaxedDecoding:
        r"""Create the map $M\beta + b$ from the encoded space to the original one.

        Returns:
            The map.
        """
        dimension = self._original_space.dimension
        encoded_dimension = self.__encoded_dimension
        n_carried = len(self.__carried_indices)
        carried_matrix = csr_array(
            (
                ones(n_carried),
                (self.__carried_indices, self.__carried_encoded_indices),
            ),
            shape=(dimension, encoded_dimension),
        )
        # The weight w_k of the admissible value v_k of a component
        # is beta_{k-1} - beta_k, with beta_0 = 1 and beta_N = 0.
        weight_rows = []
        weight_columns = []
        weight_data = []
        weights_offset = []
        value_rows = []
        value_columns = []
        value_data = []
        n_weights = 0
        for components in self._name_to_components.values():
            for component in components:
                start = component.increment_slice.start
                n_values = component.values.size
                for k in range(n_values):
                    if k > 0:
                        weight_rows.append(n_weights + k)
                        weight_columns.append(start + k - 1)
                        weight_data.append(1.0)

                    if k < n_values - 1:
                        weight_rows.append(n_weights + k)
                        weight_columns.append(start + k)
                        weight_data.append(-1.0)

                    weights_offset.append(1.0 if k == 0 else 0.0)
                    value_rows.append(component.index)
                    value_columns.append(n_weights + k)
                    value_data.append(component.values[k])

                n_weights += n_values

        return _RelaxedDecoding(
            csr_array(
                (weight_data, (weight_rows, weight_columns)),
                shape=(n_weights, encoded_dimension),
            ),
            asarray(weights_offset),
            csr_array(
                (value_data, (value_rows, value_columns)),
                shape=(dimension, n_weights),
            ),
            carried_matrix,
        )

    def __check_increments_names(
        self,
        name_to_components: Mapping[str, Iterable[_EncodedComponent]],
        carried_names: Collection[str],
    ) -> None:
        """Check that the names of the increments are not names of carried variables.

        Args:
            name_to_components: The components of the encoded variables
                bound to their names.
            carried_names: The names of the variables carried over.

        Raises:
            ValueError: When the name of the increments of an encoded variable
                is the name of a variable carried over.
        """
        taken_names = [
            increments_name
            for name in name_to_components
            if (increments_name := self.__get_increments_name(name)) in carried_names
        ]
        if taken_names:
            msg = (
                f"{type(self).__name__} cannot name the increments "
                "of the encoded variables, "
                "since the design space has other variables with these names: "
                f"{', '.join(taken_names)}."
            )
            raise ValueError(msg)

    def __get_increments_name(self, name: str) -> str:
        """Return the name of the increments of an encoded variable.

        Args:
            name: The name of the encoded variable.

        Returns:
            The name of its increments in the encoded space.
        """
        return f"{name}{self._increments_suffix}"

    @property
    def encoded_names(self) -> tuple[str, ...]:
        """The names of the variables this encoding replaces by increments.

        They are in the order of the original design space.
        """
        return tuple(self._name_to_components)

    @property
    def matrix(self) -> csr_array:
        r"""The matrix $M$ of the map $M\beta + b$ to the original coordinates.

        This map gives the relaxed value of the original space
        that a value of the encoded space stands for,
        before the choice of an admissible value.
        """
        return self.__relaxed_decoding.jacobian

    @property
    def offset(self) -> RealArray:
        r"""The offset $b$ of the map $M\beta + b$ to the original coordinates.

        The array is read-only.
        """
        return self.__relaxed_decoding.offset

    def _create_encoded_space(self) -> DesignSpace:  # noqa: D102
        space = self._original_space
        name_to_components = self._name_to_components
        if not name_to_components:
            # Nothing to encode: the encoded space is the original one.
            return space

        name_to_value = space._current_value
        name_to_increments = self.__encode({
            name: asarray(value)
            for name in name_to_components
            if (value := name_to_value.get(name)) is not None
        })
        # The encoded space is a plain design space,
        # since the constructor of a subclass may take other arguments
        # and register variables of its own.
        encoded_space = DesignSpace(space.name)
        encoded_space.enable_integer_variables_normalization = (
            space.enable_integer_variables_normalization
        )
        for name in space.variables:
            components = name_to_components.get(name)
            if components is None:
                encoded_space._add_variable_from(space, name)
                continue

            encoded_space._register_variable(
                self.__get_increments_name(name),
                deterministic_variable_factory.create(
                    VariableType.INTEGER,
                    size=sum(
                        component.increment_slice.stop - component.increment_slice.start
                        for component in components
                    ),
                    lower_bound=0,
                    upper_bound=1,
                ),
                None
                if (increments := name_to_increments.get(name)) is None
                else concatenate(increments),
            )

        return encoded_space

    def encode(self, value: NumberArray) -> NumberArray:  # noqa: D102
        if not self._name_to_components:
            return value

        encoded_value = zeros(
            (*value.shape[:-1], self.__encoded_dimension),
            dtype=result_type(value.dtype, float64),
        )
        encoded_value[..., self.__carried_encoded_indices] = value[
            ..., self.__carried_indices
        ]
        name_to_components = self._name_to_components
        name_to_increments = self.__encode({
            name: value[..., [component.index for component in components]]
            for name, components in name_to_components.items()
        })
        for name, increments in name_to_increments.items():
            for component, component_increments in zip(
                name_to_components[name], increments, strict=True
            ):
                encoded_value[..., component.increment_slice] = component_increments

        return encoded_value

    def __encode(
        self, name_to_value: Mapping[str, NumberArray]
    ) -> dict[str, tuple[IntegerArray, ...]]:
        """Encode values of encoded variables by increments.

        Args:
            name_to_value: The values of encoded variables,
                in the original coordinates,
                with any leading shape followed by the size of the variable,
                bound to the names of the variables.

        Returns:
            The increments of each component of the values,
            with their leading shape followed by the number of increments,
            bound to the names of the variables.

        Raises:
            ValueError: When a value is not admissible.
        """
        name_to_increments = {}
        errors = []
        for name, value in name_to_value.items():
            increments = []
            for i, component in enumerate(self._name_to_components[name]):
                component_value = value[..., i]
                values = component.values
                # An admissible value is found by `searchsorted`;
                # any other value, NaN included, is caught by the check below.
                positions = values.searchsorted(component_value).clip(
                    max=values.size - 1
                )
                outside = component_value != values[positions]
                if outside.any():
                    errors.append(
                        f"{name}: {unique(component_value[outside]).tolist()} "
                        f"not in {values.tolist()}"
                    )
                    continue

                increments.append(
                    (arange(values.size - 1) < positions[..., None]).astype(int64)
                )

            name_to_increments[name] = tuple(increments)

        if errors:
            msg = (
                f"{type(self).__name__} cannot encode values "
                f"that are not admissible: {'; '.join(errors)}."
            )
            raise ValueError(msg)

        return name_to_increments

    def decode(self, value: NumberArray) -> NumberArray:  # noqa: D102
        if not self._name_to_components:
            return value

        # Infinite increments of opposite signs would give a NaN relaxed value,
        # which has no nearest admissible value.
        if not isfinite(value[..., self.__increment_indices]).all():
            errors = []
            for name, components in self._name_to_components.items():
                increments = concatenate(
                    [value[..., component.increment_slice] for component in components],
                    axis=-1,
                )
                is_finite = isfinite(increments).all(axis=-1)
                # The mask keeps the increments of the variable
                # with a NaN or infinite component, one vector per row.
                offending_increments = increments[~is_finite]
                if offending_increments.size:
                    rows = ", ".join(str(row.tolist()) for row in offending_increments)
                    errors.append(f"{name}: {rows}")

            msg = (
                f"{type(self).__name__} cannot decode increments "
                "with a NaN or infinite component, "
                "since the increments must be finite: "
                f"{'; '.join(errors)}."
            )
            raise ValueError(msg)

        # The admissible value nearest to the relaxed one is chosen,
        # which the rounding errors of the sum of the differences do not change.
        relaxed_decoding = self.__relaxed_decoding
        leading_shape = value.shape[:-1]
        original_value = (
            value.reshape(-1, value.shape[-1]) @ relaxed_decoding.jacobian.T
            + relaxed_decoding.offset
        ).reshape(*leading_shape, self._original_space.dimension)
        for components in self._name_to_components.values():
            for component in components:
                values = component.values
                relaxed_value = original_value[..., component.index].real
                discrete_variable = component.discrete_variable
                if discrete_variable is None:
                    chosen_value = clip(rint(relaxed_value), values[0], values[-1])
                else:
                    chosen_value = discrete_variable.get_nearest_choices(relaxed_value)

                original_value[..., component.index] = chosen_value

        return original_value

    def create_constraints(self) -> tuple[LinearFunction, ...]:  # noqa: D102
        dimension = self.__encoded_dimension
        # The constraints are printed with the names of the encoded components,
        # e.g. `x_increments[0]`, rather than generic ones.
        input_names = self.encoded_space.get_indexed_variable_names()
        constraints: list[LinearFunction] = []
        for name, components in self._name_to_components.items():
            rows = []
            columns = []
            data = []
            expression_rows = []
            n_rows = 0
            for component in components:
                start = component.increment_slice.start
                for k in range(start, component.increment_slice.stop - 1):
                    rows.extend((n_rows, n_rows))
                    columns.extend((k, k + 1))
                    data.extend((-1.0, 1.0))
                    expression_rows.append(f"[{input_names[k + 1]} - {input_names[k]}]")
                    n_rows += 1

            if n_rows:
                constraints.append(
                    LinearFunction(
                        csr_array((data, (rows, columns)), shape=(n_rows, dimension)),
                        f"{self.__get_increments_name(name)}_ordering",
                        f_type=ArrayFunction.FunctionType.INEQ,
                        input_names=input_names,
                        # Without an expression,
                        # LinearFunction would write every coefficient of the matrix,
                        # zeros included,
                        # i.e. a text growing as the number of rows
                        # times the dimension of the encoded space.
                        expr="\n".join(expression_rows),
                    )
                )

        return tuple(constraints)

    def create_decoding_function(self) -> ArrayFunction:
        r"""Create the function mapping an encoded value to the relaxed original one.

        It is the differentiable map $M\beta + b$,
        before the choice of an admissible value,
        e.g. to evaluate the functions of the original space
        at a value of the encoded space
        whose increments are not binary.
        It gives back exactly an admissible value at its encoding.

        Returns:
            The function.
        """
        relaxed_decoding = self.__relaxed_decoding
        return ArrayFunction(
            relaxed_decoding.compute_output,
            "decoding",
            jac=relaxed_decoding.compute_jacobian,
            input_names=self.encoded_space.get_indexed_variable_names(),
        )
