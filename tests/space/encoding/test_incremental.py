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

"""Tests for the incremental encoding of a design space."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Final

import pytest
from numpy import array
from numpy import inf
from numpy import nan
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal

from gemseo.enum import VariableType
from gemseo.space import DesignSpace
from gemseo.space.encoding import SpaceIncrementalEncoding
from gemseo.space.encoding.incremental import _EncodedComponent
from gemseo.util.derivative.check.function import FunctionJacobianChecker
from gemseo.util.testing.helper import assert_exception

if TYPE_CHECKING:
    from gemseo.util.typing import RealArray


@pytest.fixture
def space() -> DesignSpace:
    """A design space with real, discrete and integer variables.

    The original coordinates are `[x, d, i0, i1]`,
    with `d` in `{1, 2, 4}`, `i0` in `{0, ..., 3}` and `i1` in `{1}`,
    and the encoded ones `[x, d_increments[0:2], i_increments[0:3]]`.
    """
    space = DesignSpace("space")
    space.add_real_variable("x", lower_bound=-1.0, upper_bound=1.0, value=0.5)
    space.add_discrete_variable("d", [4.0, 1.0, 2.0], value=4.0)
    space.add_integer_variable(
        "i", size=2, lower_bound=[0, 1], upper_bound=[3, 1], value=[2, 1]
    )
    return space


@pytest.fixture
def encoding(space) -> SpaceIncrementalEncoding:
    """The incremental encoding of the design space."""
    return SpaceIncrementalEncoding(space)


def test_encoded_variables(encoding) -> None:
    """Check the variables of the encoded space."""
    encoded_space = encoding.encoded_space
    assert list(encoded_space.variables) == ["x", "d_increments", "i_increments"]
    for name, size in (("d_increments", 2), ("i_increments", 3)):
        variable = encoded_space.variables[name]
        assert variable.type == VariableType.INTEGER
        assert variable.size == size
        assert_array_equal(variable.lower_bound, 0)
        assert_array_equal(variable.upper_bound, 1)


def test_encoded_current_value(encoding) -> None:
    """Check the current value of the encoded space."""
    assert_array_equal(encoding.encoded_space.get_current_value(), [0.5, 1, 1, 1, 1, 0])


def test_encoded_names(encoding) -> None:
    """Check the names of the variables replaced by increments."""
    assert encoding.encoded_names == ("d", "i")


def test_affine_map(encoding) -> None:
    """Check the matrix and the offset of the map to the relaxed original space."""
    assert_array_equal(
        encoding.matrix.toarray(),
        [
            [1, 0, 0, 0, 0, 0],
            [0, 1, 2, 0, 0, 0],
            [0, 0, 0, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
        ],
    )
    assert_array_equal(encoding.offset, [0, 1, 0, 1])


def test_read_only_offset(encoding, snapshot) -> None:
    """Check that the offset of the map cannot be changed.

    The offset is computed once and used by every decoding.
    """
    with assert_exception(ValueError, snapshot):
        encoding.offset[0] = 1.0


def test_decoding_function(encoding) -> None:
    """Check the values of the map to the relaxed original space."""
    function = encoding.create_decoding_function()
    value = array([0.5, 0.4, 0.4, 1.0, 0.6, 0.5])
    assert_allclose(function.evaluate(value), [0.5, 2.2, 2.1, 1.0], rtol=1e-15)


def test_decoding_function_jacobian(encoding) -> None:
    """Check the Jacobian of the map to the relaxed original space."""
    function = encoding.create_decoding_function()
    assert FunctionJacobianChecker(function).check(
        array([0.5, 0.4, 0.4, 1.0, 0.6, 0.5])
    )


parametrize_admissible_values: Final[pytest.MarkDecorator] = pytest.mark.parametrize(
    ("value", "encoded_value"),
    [
        ([0.5, 1.0, 0.0, 1.0], [0.5, 0, 0, 0, 0, 0]),
        ([0.5, 2.0, 1.0, 1.0], [0.5, 1, 0, 1, 0, 0]),
        ([0.5, 4.0, 3.0, 1.0], [0.5, 1, 1, 1, 1, 1]),
        (
            [[0.5, 1.0, 0.0, 1.0], [0.0, 2.0, 3.0, 1.0]],
            [[0.5, 0, 0, 0, 0, 0], [0, 1, 0, 1, 1, 1]],
        ),
    ],
    ids=["lowest_values", "middle_values", "highest_values", "batch"],
)
"""Admissible values of the original space and their binary increments.

The last case holds several values at once, one per row.
"""


@parametrize_admissible_values
def test_encode(encoding, value, encoded_value) -> None:
    """Check that an admissible value is encoded by binary increments."""
    assert_array_equal(encoding.encode(array(value)), encoded_value)


@parametrize_admissible_values
def test_decode(encoding, value, encoded_value) -> None:
    """Check that binary increments are decoded to an admissible value."""
    assert_array_equal(encoding.decode(array(encoded_value, dtype=float)), value)


@pytest.mark.parametrize(
    ("increments", "value"),
    [
        # d = 1 + 0.4 + 2 * 0.4 = 2.2.
        ([0.4, 0.4, 0, 0, 0], [2.0, 0.0]),
        # d = 1 + 0.5 + 2 * 0.5 = 2.5.
        ([0.5, 0.5, 0, 0, 0], [2.0, 0.0]),
        # d = 1.5.
        ([0.5, 0, 0, 0, 0], [1.0, 0.0]),
        # i0 = 0.5.
        ([0, 0, 0.5, 0, 0], [1.0, 0.0]),
        # i0 = 1.5.
        ([0, 0, 1, 0.5, 0], [1.0, 2.0]),
        # d = 3 and i0 = 3.2.
        ([0, 1, 1.2, 1, 1], [2.0, 3.0]),
        # d = 0 and i0 = -1.
        ([-1, 0, -1, 0, 0], [1.0, 0.0]),
    ],
    ids=[
        "nearest_choice",
        "nearer_lower_choice",
        "tie_lowest_choice",
        "half_to_even_down",
        "half_to_even_up",
        "out_of_order_tie_and_clipped_above",
        "out_of_bounds_snapped_and_clipped_below",
    ],
)
def test_decode_relaxed_increments(encoding, increments, value) -> None:
    """Check that relaxed increments are decoded to the nearest admissible value."""
    decoded_value = encoding.decode(array([0.3, *increments]))
    assert_array_equal(decoded_value, [0.3, *value, 1.0])


@pytest.mark.parametrize(
    "value",
    [
        [0.3, 0.0, 0.0, nan, 0.0, 0.0],
        [0.3, inf, 0.0, 0.0, 0.0, 0.0],
        [0.3, 0.0, 0.0, inf, -inf, 0.0],
        [
            [0.3, inf, 0.0, 0.0, 0.0, 0.0],
            [0.3, 0.0, 0.0, nan, 0.0, 0.0],
            [0.3, 0.0, 0.0, 1.0, 1.0, 0.0],
            [0.3, 0.0, 0.0, 0.0, 0.0, inf],
        ],
    ],
    ids=["nan", "infinite", "opposite_infinities", "batch"],
)
def test_decode_not_finite(encoding, value, snapshot) -> None:
    """Check that increments with a NaN or infinite component are rejected.

    Infinite increments of opposite signs give a NaN relaxed value.
    The rejection names every variable and row not finite.
    """
    with assert_exception(ValueError, snapshot):
        encoding.decode(array(value))


def test_encode_not_admissible(encoding, snapshot) -> None:
    """Check that a value that is not admissible is rejected."""
    with assert_exception(ValueError, snapshot):
        encoding.encode(array([0.3, 3.0, 0.5, 1.0]))


constraint_input_value: Final[RealArray] = array([0.3, 0.2, 0.7, 1.0, 0.4, 0.6])
"""A value of the encoded space with relaxed increments out of order."""


def test_constraints(encoding) -> None:
    """Check the names and types of the ordering constraints of the increments."""
    constraints = encoding.create_constraints()
    assert [constraint.name for constraint in constraints] == [
        "d_increments_ordering",
        "i_increments_ordering",
    ]
    d_ordering, i_ordering = constraints
    assert d_ordering.f_type == i_ordering.f_type == "ineq"


@pytest.mark.parametrize(
    ("index", "expected_repr"),
    [
        (0, "[d_increments[1] - d_increments[0]] <= 0.0"),
        (
            1,
            (
                "[i_increments[1] - i_increments[0]]\n"
                "[i_increments[2] - i_increments[1]] <= 0.0"
            ),
        ),
    ],
    ids=["d", "i"],
)
def test_constraints_repr(encoding, index, expected_repr) -> None:
    """Check that an ordering constraint is printed row by row, without its zeros."""
    assert repr(encoding.create_constraints()[index]) == expected_repr


@pytest.mark.parametrize(
    ("index", "expected_value"), [(0, [0.5]), (1, [-0.6, 0.2])], ids=["d", "i"]
)
def test_constraints_values(encoding, index, expected_value) -> None:
    """Check the values of an ordering constraint of the increments."""
    constraint = encoding.create_constraints()[index]
    assert_allclose(
        constraint.evaluate(constraint_input_value), expected_value, rtol=1e-15
    )


@pytest.mark.parametrize("index", [0, 1], ids=["d", "i"])
def test_constraints_jacobian(encoding, index) -> None:
    """Check the Jacobian of an ordering constraint of the increments."""
    constraint = encoding.create_constraints()[index]
    assert FunctionJacobianChecker(constraint).check(constraint_input_value)


@pytest.fixture
def two_value_encoding() -> SpaceIncrementalEncoding:
    """The encoding of a discrete variable with two admissible values."""
    space = DesignSpace()
    space.add_discrete_variable("d", [1.0, 2.0], value=1.0)
    return SpaceIncrementalEncoding(space)


def test_two_admissible_values_encoded(two_value_encoding) -> None:
    """Check that a variable with two admissible values is encoded."""
    assert list(two_value_encoding.encoded_space.variables) == ["d_increments"]


def test_no_ordering_constraint(two_value_encoding) -> None:
    """Check that a variable with two admissible values has no ordering constraint."""
    assert two_value_encoding.create_constraints() == ()


@pytest.mark.parametrize(
    ("options", "encoded_names"),
    [
        ({"encode_discrete": False}, ["x", "d", "i_increments"]),
        ({"encode_integer": False}, ["x", "d_increments", "i"]),
    ],
    ids=["discrete_carried_over", "integer_carried_over"],
)
def test_partial_encoding(space, options, encoded_names) -> None:
    """Check that the discrete or integer variables may be left as they are."""
    encoding = SpaceIncrementalEncoding(space, **options)
    assert list(encoding.encoded_space.variables) == encoded_names


@pytest.fixture
def identity_space() -> DesignSpace:
    """A space with nothing to encode.

    A variable whose components have a single admissible value is not encoded.
    """
    space = DesignSpace()
    space.add_real_variable("x", lower_bound=-1.0, upper_bound=1.0, value=0.5)
    space.add_discrete_variable("d", [3.0], value=3.0)
    space.add_integer_variable("i", size=2, lower_bound=1, upper_bound=1, value=1)
    return space


def test_nothing_to_encode_space(identity_space) -> None:
    """Check that the encoded space is the space when there is nothing to encode."""
    encoding = SpaceIncrementalEncoding(identity_space)
    assert encoding.encoded_space is identity_space


def test_nothing_to_encode_names(identity_space) -> None:
    """Check that no variable is encoded when there is nothing to encode."""
    assert not SpaceIncrementalEncoding(identity_space).encoded_names


@pytest.mark.parametrize("method_name", ["encode", "decode"])
def test_nothing_to_encode_identity(identity_space, method_name) -> None:
    """Check that a value is returned as it is when there is nothing to encode."""
    value = array([0.5, 3.0, 1.0, 1.0])
    encoding = SpaceIncrementalEncoding(identity_space)
    assert getattr(encoding, method_name)(value) is value


def test_nothing_to_encode_constraints(identity_space) -> None:
    """Check that there is no constraint when there is nothing to encode."""
    assert SpaceIncrementalEncoding(identity_space).create_constraints() == ()


def test_without_current_value() -> None:
    """Check that a variable without current value has increments without value."""
    space = DesignSpace()
    space.add_discrete_variable("d", [1.0, 2.0, 4.0])
    encoded_space = SpaceIncrementalEncoding(space).encoded_space
    assert not encoded_space.has_current_value


def test_infinite_bound(snapshot) -> None:
    """Check that an integer variable to encode must have finite bounds."""
    space = DesignSpace()
    space.add_integer_variable("i", lower_bound=0)
    space.add_integer_variable("j", upper_bound=0)
    with assert_exception(ValueError, snapshot):
        SpaceIncrementalEncoding(space)


@pytest.mark.parametrize(
    ("size", "upper_bound", "n_increments"),
    [(1, 3, 3), (2, 1, 2)],
    ids=["scalar", "vector"],
)
def test_max_n_admissible_values(monkeypatch, size, upper_bound, n_increments) -> None:
    """Check that a variable may have as many admissible values as the maximum.

    The admissible values are summed over the components.
    """
    monkeypatch.setattr(SpaceIncrementalEncoding, "max_n_admissible_values", 4)
    space = DesignSpace()
    space.add_integer_variable(
        "i", size=size, lower_bound=0, upper_bound=upper_bound, value=0
    )
    encoding = SpaceIncrementalEncoding(space)
    assert encoding.encoded_space.variables["i_increments"].size == n_increments


@pytest.mark.parametrize(
    ("max_n_admissible_values", "variables"),
    [
        (
            SpaceIncrementalEncoding.max_n_admissible_values,
            (("i", 2, [2, 10**8]), ("j", 1, 10**6 - 1), ("k", 1, 10**6)),
        ),
        (4, (("i", 1, 4),)),
        (4, (("i", 2, 2),)),
    ],
    ids=["default", "scalar", "vector"],
)
def test_more_than_max_n_admissible_values(
    monkeypatch, max_n_admissible_values, variables, snapshot
) -> None:
    """Check that a variable cannot have more admissible values than the maximum.

    The admissible values are summed over the components:
    each component of the vector has 3 admissible values, under the maximum,
    but the variable has 6.
    With the default maximum,
    the variables are refused before any admissible value is computed,
    and only those with more admissible values than the maximum are named.
    """
    monkeypatch.setattr(
        SpaceIncrementalEncoding, "max_n_admissible_values", max_n_admissible_values
    )
    space = DesignSpace()
    for name, size, upper_bound in variables:
        space.add_integer_variable(
            name, size=size, lower_bound=0, upper_bound=upper_bound, value=0
        )
    with assert_exception(ValueError, snapshot):
        SpaceIncrementalEncoding(space)


def test_too_large_bound(snapshot) -> None:
    """Check that an integer variable to encode must have bounds up to 2**53.

    Above, the float64 numbers do not represent every integer.
    """
    space = DesignSpace()
    space.add_integer_variable(
        "i", lower_bound=-(2**53) - 1, upper_bound=-(2**53) + 1, value=-(2**53)
    )
    space.add_integer_variable(
        "j", lower_bound=2**53, upper_bound=2**53 + 3, value=2**53
    )
    space.add_integer_variable(
        "k", lower_bound=2**53 - 3, upper_bound=2**53, value=2**53
    )
    with assert_exception(ValueError, snapshot):
        SpaceIncrementalEncoding(space)


@pytest.mark.parametrize(
    ("lower_bound", "upper_bound"),
    [(-(2**53), -(2**53) + 3), (2**53 - 3, 2**53)],
    ids=["lowest", "highest"],
)
def test_largest_exact_bounds(lower_bound, upper_bound) -> None:
    """Check the admissible values of an integer variable with bounds of 2**53."""
    space = DesignSpace()
    space.add_integer_variable(
        "i", lower_bound=lower_bound, upper_bound=upper_bound, value=lower_bound
    )
    encoding = SpaceIncrementalEncoding(space)
    (component,) = encoding._name_to_components["i"]
    assert [int(value) for value in component.values] == list(
        range(lower_bound, upper_bound + 1)
    )


def test_increments_name_taken(snapshot) -> None:
    """Check that the name of the increments cannot be a name of the space."""
    space = DesignSpace()
    space.add_discrete_variable("d", [1.0, 2.0], value=1.0)
    space.add_real_variable("d_increments", value=0.0)
    with assert_exception(ValueError, snapshot):
        SpaceIncrementalEncoding(space)


def test_components(encoding) -> None:
    """Check the components of the encoded variables."""
    components = encoding._name_to_components
    assert list(components) == ["d", "i"]
    (d,) = components["d"]
    assert isinstance(d, _EncodedComponent)
    assert d.index == 1
    assert_array_equal(d.values, [1.0, 2.0, 4.0])
    assert d.increment_slice == slice(1, 3)
    i_0, i_1 = components["i"]
    assert_array_equal(i_0.values, [0.0, 1.0, 2.0, 3.0])
    assert i_0.increment_slice == slice(3, 6)
    assert_array_equal(i_1.values, [1.0])
    assert i_1.increment_slice == slice(6, 6)


@pytest.mark.parametrize(
    ("name", "position", "differences"),
    [("d", 0, [1.0, 2.0]), ("i", 0, [1.0, 1.0, 1.0]), ("i", 1, [])],
    ids=["d", "i_0", "i_1"],
)
def test_component_differences(encoding, name, position, differences) -> None:
    """Check the differences between consecutive admissible values of a component.

    A component with a single admissible value has no difference.
    """
    component = encoding._name_to_components[name][position]
    assert_array_equal(component.differences, differences)


@pytest.mark.parametrize(
    ("name", "position", "is_integer"),
    [("d", 0, False), ("i", 0, True), ("i", 1, True)],
    ids=["d", "i_0", "i_1"],
)
def test_component_is_integer(encoding, name, position, is_integer) -> None:
    """Check whether a component is a component of an integer variable."""
    component = encoding._name_to_components[name][position]
    assert component.is_integer is is_integer


def test_decode_any_leading_shape(encoding) -> None:
    """Check the decoding of values with several leading dimensions."""
    value = array([0.3, 0.4, 0.4, 1.0, 0.6, 0.5])
    values = array([[value, value], [value, value], [value, value]])
    decoded_values = encoding.decode(values)
    assert decoded_values.shape == (3, 2, 4)
    assert_array_equal(decoded_values[2, 1], encoding.decode(value))


def test_read_only_values(encoding, snapshot) -> None:
    """Check that the admissible values of a component cannot be changed."""
    (component,) = encoding._name_to_components["d"]
    with assert_exception(ValueError, snapshot):
        component.values[0] = 0.0


def test_encoded_space_independent_of_later_changes(space, encoding) -> None:
    """Check that the encoded space is created with the encoding.

    A later change of the original space does not reach the encoded space,
    which matches the components of the encoding.
    """
    space.add_real_variable("y", lower_bound=0.0, upper_bound=1.0, value=0.5)
    space.set_current_variable("d", array([1.0]))
    encoded_space = encoding.encoded_space
    assert list(encoded_space.variables) == ["x", "d_increments", "i_increments"]
    assert_array_equal(encoded_space.get_current_value(), [0.5, 1, 1, 1, 1, 0])


uneven_choices: Final[list[float]] = [0.1, 0.37, 0.73, 1.29, 2.13, 3.71]
"""Unevenly spaced choices of a discrete variable."""


@pytest.mark.parametrize("choice", uneven_choices, ids=str)
def test_decoding_function_is_exact_at_encodings(choice) -> None:
    """Check that the decoding function gives back an admissible value exactly.

    A sum of differences between admissible values may differ from the value
    by a rounding error.
    """
    space = DesignSpace()
    space.add_discrete_variable("d", uneven_choices, value=0.1)
    encoding = SpaceIncrementalEncoding(space)
    function = encoding.create_decoding_function()
    assert function.evaluate(encoding.encode(array([choice])))[0] == choice
