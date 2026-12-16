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
"""Tests for the one-hot encoding of a design space."""

from __future__ import annotations

import operator
from pickle import dumps
from pickle import loads
from typing import TYPE_CHECKING
from typing import Final

import pytest
from numpy import array
from numpy import inf
from numpy import isnan
from numpy import nan
from numpy import zeros
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal
from scipy.sparse import csr_array

from gemseo.core.function.array_function import ArrayFunction
from gemseo.core.problem.termination_criterion import FunctionIsNan
from gemseo.enum import VariableType
from gemseo.optimization import OptimizationProblem
from gemseo.problem.mdo.sellar import SellarDesignSpace
from gemseo.space import DesignSpace
from gemseo.space.encoding import SpaceOneHotEncoding
from gemseo.util.derivative.approximation_mode import ApproximationMode
from gemseo.util.derivative.check.function import FunctionJacobianChecker
from gemseo.util.testing.helper import assert_exception

if TYPE_CHECKING:
    from collections.abc import Sequence

    from _pytest.mark.structures import ParameterSet

    from gemseo.util.typing import RealArray


@pytest.fixture
def space() -> DesignSpace:
    """A design space with real, integer, discrete and catalog variables.

    The original coordinates are `[x0, x1, i, d, c, u]`
    and the encoded ones `[x0, x1, i, d0, d1, d2, c0, c1, c2, u0, u1]`;
    `u` is a catalog variable without value.
    """
    space = DesignSpace("space")
    space.add_real_variable("x", 2, lower_bound=0.0, upper_bound=10.0, value=[2.0, 3.0])
    space.add_integer_variable("i", lower_bound=0, upper_bound=10, value=4)
    space.add_discrete_variable("d", [1, 3, 8], value=3)
    space.add_catalog_variable("c", {"density": [1.0, 2.0, 3.0]}, value=2)
    space.add_catalog_variable("u", {"density": [4.0, 5.0]})
    return space


@pytest.fixture
def encoding(space) -> SpaceOneHotEncoding:
    """The encoding."""
    return SpaceOneHotEncoding(space)


def test_encoded_space_variables(space, encoding) -> None:
    """Check the variables of the encoded space, the carried ones being shared."""
    encoded_space = encoding.encoded_space

    assert list(encoded_space) == ["x", "i", "d_weights", "c_weights", "u_weights"]
    assert encoded_space.name == "space"
    variables = encoded_space.variables
    assert [variable.type for variable in variables.values()] == [
        VariableType.REAL,
        VariableType.INTEGER,
        VariableType.INTEGER,
        VariableType.INTEGER,
        VariableType.INTEGER,
    ]
    assert [variable.size for variable in variables.values()] == [2, 1, 3, 3, 2]
    assert variables["x"] is space.variables["x"]
    assert variables["i"] is space.variables["i"]


@pytest.mark.parametrize(
    ("name", "bounds"),
    [
        pytest.param(
            "get_lower_bounds", [0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0], id="lower"
        ),
        pytest.param(
            "get_upper_bounds", [10.0, 10.0, 10, 1, 1, 1, 1, 1, 1, 1, 1], id="upper"
        ),
    ],
)
def test_encoded_space_bounds(encoding, name, bounds) -> None:
    """Check the bounds of the encoded space, those of the weights being 0 and 1."""
    encoded_space = encoding.encoded_space

    assert_array_equal(getattr(encoded_space, name)(), array(bounds))


def test_encoded_space_current_value(encoding) -> None:
    """Check that the current value of an encoded variable is its vertex."""
    current_value = encoding.encoded_space._current_value

    assert_array_equal(current_value["x"], [2.0, 3.0])
    assert_array_equal(current_value["i"], [4])
    assert_array_equal(current_value["d_weights"], [0.0, 1.0, 0.0])
    assert_array_equal(current_value["c_weights"], [0.0, 0.0, 1.0])
    assert current_value["u_weights"] is None


def test_encoded_space_leaves_the_original_space_untouched(space, encoding) -> None:
    """Check that building the encoded space leaves the original space untouched."""
    _ = encoding.encoded_space

    assert space.variables["d"].type == VariableType.DISCRETE
    assert_array_equal(space.get_current_value(["d"]), [3.0])


@pytest.mark.parametrize(
    ("encode_discrete", "encode_catalog", "encoded_names", "dimension"),
    [
        pytest.param(True, True, ("d", "c", "u"), 11, id="both"),
        pytest.param(False, True, ("c", "u"), 9, id="catalog only"),
        pytest.param(True, False, ("d",), 8, id="discrete only"),
    ],
)
def test_encoded_kinds(
    space, encode_discrete, encode_catalog, encoded_names, dimension
) -> None:
    """Check the encoded kinds of variables, either of which can be left unencoded."""
    encoding = SpaceOneHotEncoding(
        space,
        encode_discrete=encode_discrete,
        encode_catalog=encode_catalog,
    )
    assert encoding.encoded_names == encoded_names
    assert encoding.encoded_space.dimension == dimension


def _create_real_space() -> DesignSpace:
    """Create a design space with a real variable.

    Returns:
        The design space.
    """
    space = DesignSpace()
    space.add_real_variable("x", value=1.0)
    return space


def _create_categorical_space() -> DesignSpace:
    """Create a design space with a categorical variable.

    Returns:
        The design space.
    """
    space = DesignSpace()
    space.add_categorical_variable("k", ("a", "b", "c"), value="b")
    return space


def _create_catalog_space() -> DesignSpace:
    """Create a design space with a catalog variable.

    Returns:
        The design space.
    """
    space = DesignSpace()
    space.add_catalog_variable("v", {"density": [1.0, 3.0, 8.0]}, value=1)
    return space


@pytest.mark.parametrize(
    ("space", "options"),
    [
        pytest.param(_create_real_space(), {}, id="real"),
        pytest.param(_create_categorical_space(), {}, id="categorical"),
        pytest.param(
            _create_catalog_space(),
            {"encode_catalog": False},
            id="catalog not encoded",
        ),
    ],
)
def test_nothing_encoded(space, options) -> None:
    """Check that the encoded space is the original one when nothing is encoded."""
    encoding = SpaceOneHotEncoding(space, **options)

    assert encoding.encoded_names == ()
    assert encoding.encoded_space is space


@pytest.fixture
def real_space() -> DesignSpace:
    """A design space with a real variable."""
    return _create_real_space()


@pytest.mark.parametrize("name", ["encode", "decode"])
def test_identity_when_nothing_is_encoded(real_space, name) -> None:
    """Check that a map returns its argument when nothing is encoded."""
    value = array([1.0])

    assert getattr(SpaceOneHotEncoding(real_space), name)(value) is value


def test_weights_name_taken(snapshot) -> None:
    """Check that the weights cannot take the name of a variable carried over."""
    space = DesignSpace()
    space.add_discrete_variable("d", [1, 3, 8], value=3)
    space.add_real_variable("d_weights")
    with assert_exception(ValueError, snapshot):
        SpaceOneHotEncoding(space)


def test_encoded_space_of_subclass() -> None:
    """Check the encoded space of a subclass with another constructor signature."""
    space = SellarDesignSpace(n=1, add_couplings=True)
    space.add_discrete_variable("c", [1, 3, 8], value=3)
    encoded_space = SpaceOneHotEncoding(space).encoded_space

    assert type(encoded_space) is DesignSpace
    assert list(encoded_space) == [*list(space)[:-1], "c_weights"]
    assert_array_equal(encoded_space.get_current_value(["c_weights"]), [0, 1, 0])


@pytest.mark.parametrize(
    "enable", [False, True], ids=["normalization disabled", "normalization enabled"]
)
def test_encoded_space_integer_normalization(space, enable) -> None:
    """Check that the normalization of the integer variables is kept."""
    space.enable_integer_variables_normalization = enable
    encoded_space = SpaceOneHotEncoding(space).encoded_space

    assert encoded_space.enable_integer_variables_normalization is enable


@pytest.fixture
def encoding_of_changed_space() -> SpaceOneHotEncoding:
    """An encoding of a space to which a variable is added after the encoding.

    The encoding is built on `[x, d]`, with the encoded coordinates `[x, d0, d1, d2]`,
    then the discrete variable `e` is added to the space.
    """
    space = DesignSpace()
    space.add_real_variable("x", lower_bound=0.0, upper_bound=1.0, value=0.5)
    space.add_discrete_variable("d", [1.0, 2.0, 3.0], value=2.0)
    encoding = SpaceOneHotEncoding(space)
    space.add_discrete_variable("e", [1.0, 2.0], value=1.0)
    return encoding


def test_encoded_space_ignores_a_later_variable(encoding_of_changed_space) -> None:
    """Check that the encoded space ignores a variable added after the encoding."""
    encoded_space = encoding_of_changed_space.encoded_space

    assert list(encoded_space) == ["x", "d_weights"]


def test_encode_ignores_a_later_variable(encoding_of_changed_space) -> None:
    """Check that the encoding ignores a variable added after the encoding."""
    encoded_value = encoding_of_changed_space.encode(array([0.5, 2.0]))

    assert_array_equal(encoded_value, [0.5, 0, 1, 0])


def test_constraints_ignore_a_later_variable(encoding_of_changed_space) -> None:
    """Check that the constraints ignore a variable added after the encoding."""
    constraint = encoding_of_changed_space.create_constraints()[0]

    assert constraint.jac(array([0.5, 0, 1, 0])).shape == (1, 4)


_original_value: Final[list[float]] = [2.0, 3.0, 4.0, 8.0, 1.0, 0.0]
"""A value of the original space."""

_encoded_value: Final[list[float]] = [2.0, 3.0, 4.0, 0, 0, 1, 0, 1, 0, 1, 0]
"""The image of `_original_value` in the encoded space."""

_values: Final = pytest.mark.parametrize(
    ("original_value", "encoded_value"),
    [
        (_original_value, _encoded_value),
        (
            [_original_value, [0.0, 1.0, 5.0, 1.0, 2.0, 1.0]],
            [_encoded_value, [0.0, 1.0, 5.0, 1, 0, 0, 0, 0, 1, 0, 1]],
        ),
    ],
    ids=["single", "batch"],
)
"""The pairs of a value of the original space and its image in the encoded space."""


@_values
def test_encode(encoding, original_value, encoded_value) -> None:
    """Check that a value is encoded by the vertices of its choices."""
    assert_array_equal(encoding.encode(array(original_value)), encoded_value)


@_values
def test_decode(encoding, original_value, encoded_value) -> None:
    """Check that vertices are decoded as their choices."""
    assert_array_equal(encoding.decode(array(encoded_value)), original_value)


def test_decoding_is_the_largest_weight(encoding) -> None:
    """Check the decoding of weights that are not a vertex, ties included."""
    encoded_value = array([2.0, 3.0, 4.0, 0.2, 0.7, 0.6, 0.5, 0.5, 0.1, 0.0, 0.0])

    # The weights of `d` peak at the second choice,
    # those of `c` tie between the first two alternatives and `u` has only ties.
    assert_array_equal(
        encoding.decode(encoded_value),
        array([2.0, 3.0, 4.0, 3.0, 0.0, 0.0]),
    )


@pytest.mark.parametrize(
    "value",
    [
        pytest.param([2.0, 3.0, 4.0, 2.0, 1.4, 7.0], id="not choices"),
        pytest.param([2.0, 3.0, 4.0, nan, 1.0, 0.0], id="nan"),
        pytest.param(
            [[2.0, 3.0, 4.0, 8.0, 1.0, 0.0], [2.0, 3.0, 4.0, 2.0, 1.0, 0.0]],
            id="batch",
        ),
    ],
)
def test_encode_outside_domain(encoding, snapshot, value) -> None:
    """Check that a value that is not a choice cannot be encoded."""
    with assert_exception(ValueError, snapshot):
        encoding.encode(array(value))


@pytest.mark.parametrize(
    "indices",
    [
        pytest.param([4], id="discrete"),
        pytest.param([7], id="catalog"),
        pytest.param([4, 7], id="discrete and catalog"),
    ],
)
def test_decode_nan_weight(encoding, snapshot, indices) -> None:
    """Check that weights with a NaN component cannot be decoded."""
    value = array(_encoded_value)
    value[indices] = nan
    with assert_exception(ValueError, snapshot):
        encoding.decode(value)


def test_constraint_names_and_types(encoding) -> None:
    """Check the names, types and input names of the constraints.

    The constraints come in the order of the space
    and their inputs are named after the components of the encoded space.
    """
    constraints = encoding.create_constraints()

    assert [(c.name, c.f_type) for c in constraints] == [
        ("d_one_hot", ArrayFunction.FunctionType.EQ),
        ("c_one_hot", ArrayFunction.FunctionType.EQ),
        ("u_one_hot", ArrayFunction.FunctionType.EQ),
    ]
    input_names = encoding.encoded_space.get_indexed_variable_names()
    assert all(c.input_names == input_names for c in constraints)


@pytest.mark.xfail(
    strict=True,
    reason="#2150: LinearFunction prints a negative constant with two minus signs.",
)
def test_constraint_expression_names_the_weights(encoding) -> None:
    """Check that the expression of a constraint sums the weights."""
    constraint = encoding.create_constraints()[0]

    assert constraint.expr == "d_weights[0] + d_weights[1] + d_weights[2] - 1.00e+00"


@pytest.fixture
def constraint(encoding) -> ArrayFunction:
    """The constraint of the discrete variable `d`."""
    return encoding.create_constraints()[0]


def _create_encoded_value(weights: Sequence[float]) -> RealArray:
    """Create a value of the encoded space from the weights of `d`.

    Args:
        weights: The weights of `d`.

    Returns:
        The value of the encoded space,
        with the vertices of the first choices for the other encoded variables.
    """
    return array([2.0, 3.0, 4.0, *weights, 1, 0, 0, 1, 0])


@pytest.mark.parametrize(
    ("weights", "value"),
    [
        pytest.param([0, 1, 0], 0, id="one-hot"),
        pytest.param([0, 0, 0], -1, id="zero"),
        pytest.param([1, 1, 0], 1, id="two ones"),
    ],
)
def test_constraint_value(constraint, weights, value) -> None:
    """Check the value of the constraint, which reads only the weights of `d`."""
    assert_array_equal(constraint.evaluate(_create_encoded_value(weights)), [value])


def test_constraint_jacobian_is_sparse(constraint) -> None:
    """Check that the Jacobian of the constraint is a sparse array."""
    value = _create_encoded_value([0.2, 0.3, 0.5])

    assert isinstance(constraint.jac(value), csr_array)


def test_constraint_jacobian(constraint) -> None:
    """Check the Jacobian of the constraint against finite differences."""
    value = _create_encoded_value([0.2, 0.3, 0.5])

    assert FunctionJacobianChecker(constraint).check(value, atol=1e-6)


def test_name_to_weights_name(encoding) -> None:
    """Check the names of the weights."""
    assert encoding.name_to_weights_name == {
        "d": "d_weights",
        "c": "c_weights",
        "u": "u_weights",
    }


def test_weights_name_to_catalog(encoding) -> None:
    """Check the catalogs that the weights combine."""
    weights_name_to_catalog = encoding.weights_name_to_catalog

    assert list(weights_name_to_catalog) == ["d_weights", "c_weights", "u_weights"]
    assert weights_name_to_catalog["d_weights"].numerical_property_names == ("d",)
    assert (
        weights_name_to_catalog["c_weights"]
        is encoding._original_space.variables["c"].catalog
    )


@pytest.mark.parametrize("name", ["name_to_weights_name", "weights_name_to_catalog"])
def test_weights_mappings_are_built_once(encoding, name) -> None:
    """Check that an access to a mapping of the weights does not build it again."""
    assert getattr(encoding, name) is getattr(encoding, name)


@pytest.mark.parametrize("name", ["name_to_weights_name", "weights_name_to_catalog"])
def test_weights_mappings_are_read_only(encoding, name) -> None:
    """Check that a caller cannot change the mappings of the weights."""
    with pytest.raises(TypeError):
        getattr(encoding, name)["d"] = None


def test_weights_name_to_catalog_ignores_space_changes(space, encoding) -> None:
    """Check that the mapping does not follow the changes of the original space."""
    space.remove_variable("c")

    assert list(encoding.weights_name_to_catalog) == [
        "d_weights",
        "c_weights",
        "u_weights",
    ]


@pytest.mark.parametrize(
    ("weights_name", "vertex", "properties"),
    [
        pytest.param("d_weights", 1, {"d": 3.0}, id="discrete"),
        pytest.param("c_weights", 2, {"density": 3.0}, id="catalog"),
    ],
)
def test_weights_name_to_catalog_at_vertex(
    encoding, weights_name, vertex, properties
) -> None:
    """Check that the catalog combines the weights of a vertex into its choice."""
    weights = zeros(3)
    weights[vertex] = 1.0
    catalog = encoding.weights_name_to_catalog[weights_name]

    assert catalog.compute_weighted_properties(weights)[0] == pytest.approx(properties)


@pytest.mark.parametrize(
    ("get", "expected"),
    [
        pytest.param(
            operator.attrgetter("name_to_weights_name"), {}, id="name_to_weights_name"
        ),
        pytest.param(
            operator.attrgetter("weights_name_to_catalog"),
            {},
            id="weights_name_to_catalog",
        ),
        pytest.param(
            operator.methodcaller("create_constraints"), (), id="create_constraints"
        ),
        pytest.param(
            operator.methodcaller("create_observables"), (), id="create_observables"
        ),
    ],
)
def test_no_mapping_when_nothing_is_encoded(real_space, get, expected) -> None:
    """Check that nothing encoded gives no mapping, constraint or observable."""
    assert get(SpaceOneHotEncoding(real_space)) == expected


@pytest.fixture
def observable_space() -> DesignSpace:
    """A design space with a discrete variable and two catalog variables.

    The encoded space are `[x, d0, d1, d2, c0, c1, c2, m0, m1]`.
    """
    space = DesignSpace()
    space.add_real_variable("x", value=1.0)
    space.add_discrete_variable("d", [1, 3, 8], value=3)
    space.add_catalog_variable(
        "c", {"density": [1.0, 2.0, 4.0], "cost": [10.0, 20.0, 50.0]}, value=2
    )
    space.add_catalog_variable("m", {"modulus": [5.0, 7.0]}, value=0)
    return space


@pytest.fixture
def observables(observable_space) -> dict[str, ArrayFunction]:
    """The observables of the encoding of the space, by name."""
    encoding = SpaceOneHotEncoding(observable_space)
    return {observable.name: observable for observable in encoding.create_observables()}


@pytest.fixture
def problem_with_observables(observable_space) -> OptimizationProblem:
    """A problem over the encoded space, observing its observables."""
    encoding = SpaceOneHotEncoding(observable_space)
    problem = OptimizationProblem(encoding.encoded_space)
    problem.objective = ArrayFunction(operator.itemgetter(slice(1)), "f", dim=1)
    for observable in encoding.create_observables():
        problem.add_observable(observable)

    return problem


def test_observable_input_names(observable_space) -> None:
    """Check that the inputs of the observables are the encoded components."""
    encoding = SpaceOneHotEncoding(observable_space)
    observables = encoding.create_observables()
    input_names = encoding.encoded_space.get_indexed_variable_names()
    assert all(o.input_names == input_names for o in observables)


@pytest.mark.parametrize(
    ("weights", "values"),
    [
        pytest.param(
            [0, 1, 0, 0, 0, 1, 1, 0],
            {"d": 3.0, "density": 4.0, "cost": 50.0, "modulus": 5.0},
            id="vertex",
        ),
        pytest.param(
            [1, 1, 0, 1, 1, 0, 1, 3],
            {"d": 2.0, "density": 1.5, "cost": 15.0, "modulus": 6.5},
            id="interior",
        ),
    ],
)
@pytest.mark.parametrize("pickled", [False, True], ids=["original", "pickled"])
def test_observable_values(observables, weights, values, pickled) -> None:
    """Check the values of the observables, ignoring the carried components."""
    if pickled:
        observables = loads(dumps(observables))

    value = array([9.0, *weights])
    for name, expected in values.items():
        assert_allclose(
            observables[name].evaluate(value), [expected], rtol=1e-12, atol=0.0
        )


_jacobian_weights: Final[tuple[ParameterSet, ...]] = (
    pytest.param([0.2, 0.5, 0.3, 0.1, 0.6, 0.3, 0.7, 0.3], (), id="sum-is-one"),
    pytest.param([0.4, 1.0, 0.6, 2.0, 3.0, 1.0, 0.5, 0.1], (), id="sum-is-not-one"),
    # The observables are 0-homogeneous in the weights:
    # at a vertex, the derivative with respect to the active weight is zero.
    pytest.param([0, 1, 0, 0, 0, 1, 1, 0], (2, 6, 7), id="vertex"),
)
"""The weights of the encoded variables and the columns of the zero derivatives."""


@pytest.mark.parametrize("name", ["d", "density", "cost", "modulus"])
@pytest.mark.parametrize(("weights", "zero_columns"), _jacobian_weights)
def test_observable_jacobian_structure(
    observables, name, weights, zero_columns
) -> None:
    """Check the sparse structure and the zero derivatives of the observables."""
    jacobian = observables[name].jac(array([0.9, *weights]))

    assert isinstance(jacobian, csr_array)
    assert jacobian.shape == (1, 9)
    # The carried component has no influence.
    assert jacobian[0, 0] == pytest.approx(0.0)
    for column in zero_columns:
        assert jacobian[0, column] == pytest.approx(0.0)


@pytest.mark.parametrize("name", ["d", "density", "cost", "modulus"])
@pytest.mark.parametrize(
    "weights", [pytest.param(p.values[0], id=p.id) for p in _jacobian_weights]
)
@pytest.mark.parametrize("pickled", [False, True], ids=["original", "pickled"])
def test_observable_jacobians(observables, name, weights, pickled) -> None:
    """Check the Jacobians of the observables against complex step."""
    observable = observables[name]
    if pickled:
        observable = loads(dumps(observable))

    value = array([0.9, *weights])

    assert FunctionJacobianChecker(observable).check(
        value,
        atol=1e-12,
        rtol=1e-12,
        approximation_mode=ApproximationMode.COMPLEX_STEP,
        step=1e-30,
    )


_invalid_c_weights: Final[tuple[ParameterSet, ...]] = (
    pytest.param([0, 0, 0], id="zero"),
    pytest.param([-0.1, 0.5, 1], id="negative"),
    pytest.param([nan, 0.5, 1], id="nan"),
    pytest.param([inf, 0.5, 1], id="infinite"),
    pytest.param([1e308, 1e308, 1], id="sum-overflow"),
)
"""Weights of the catalog variable `c` that cannot be combined."""


@pytest.mark.parametrize("c_weights", _invalid_c_weights)
def test_observable_value_without_valid_weights(observables, c_weights) -> None:
    """Check that an observable is NaN where the weights of its variable are not."""
    value = array([0.9, 0.2, 0.5, 0.3, *c_weights, 0.7, 0.3])

    output_value = observables["density"].evaluate(value)

    assert output_value.shape == (1,)
    assert isnan(output_value).all()


@pytest.mark.parametrize("c_weights", _invalid_c_weights)
def test_observable_jacobian_without_valid_weights(observables, c_weights) -> None:
    """Check that the derivatives are NaN where the weights of the variable are not."""
    value = array([0.9, 0.2, 0.5, 0.3, *c_weights, 0.7, 0.3])

    jacobian = observables["density"].jac(value)

    assert isinstance(jacobian, csr_array)
    assert jacobian.shape == (1, 9)
    assert_array_equal(jacobian.indices, [4, 5, 6])
    assert isnan(jacobian.data).all()


@pytest.mark.parametrize("c_weights", _invalid_c_weights)
def test_other_observable_value_without_valid_weights(observables, c_weights) -> None:
    """Check that the invalid weights of a variable leave other values alone."""
    value = array([0.9, 0.2, 0.5, 0.3, *c_weights, 0.7, 0.3])

    output_value = observables["d"].evaluate(value)

    assert not isnan(output_value).any()


@pytest.mark.parametrize("c_weights", _invalid_c_weights)
def test_other_observable_jacobian_without_valid_weights(
    observables, c_weights
) -> None:
    """Check that the invalid weights of a variable leave other Jacobians alone."""
    value = array([0.9, 0.2, 0.5, 0.3, *c_weights, 0.7, 0.3])

    jacobian = observables["d"].jac(value)

    assert not isnan(jacobian.toarray()).any()


def test_observable_in_problem_without_valid_weights(problem_with_observables) -> None:
    """Check that an observable can be evaluated by a problem at null weights."""
    problem = problem_with_observables

    output_values = problem.evaluate_functions(
        zeros(problem.design_space.dimension), preprocess_input_value=False
    )[0]
    assert not isnan(output_values["f"]).any()
    for observable in problem.observables:
        assert isnan(output_values[observable.name]).all()


def test_bound_problem_stops_on_observable_without_valid_weights(
    problem_with_observables, snapshot
) -> None:
    """Check that a bound problem stops on an observable at null weights."""
    problem = problem_with_observables
    problem.bind_functions()

    with assert_exception(FunctionIsNan, snapshot):
        problem.evaluate_functions(
            zeros(problem.design_space.dimension), preprocess_input_value=False
        )


_several_values: Final[RealArray] = array([
    [0.9, 0.2, 0.5, 0.3, 0.1, 0.6, 0.3, 0.7, 0.3],
    # The weights of c cannot be combined.
    [0.9, 0.2, 0.5, 0.3, 0.0, 0.0, 0.0, 0.7, 0.3],
    [0.9, 0.2, 0.5, 0.3, 2.0, 1.0, 1.0, 0.7, 0.3],
])
"""Three values of the encoded space of `observable_space`, one per row."""


def test_observable_value_of_several_values(observables) -> None:
    """Check an observable at several values, one per row."""
    observable = observables["density"]

    output_values = observable.evaluate(_several_values)

    assert output_values.shape == (3, 1)
    for i, value in enumerate(_several_values):
        assert_array_equal(output_values[i], observable.evaluate(value))

    assert_array_equal(isnan(output_values), [[False], [True], [False]])


def test_observable_jacobian_of_several_values(observables) -> None:
    """Check the Jacobian of an observable at several values, one per row."""
    observable = observables["density"]

    jacobian = observable.jac(_several_values)

    assert isinstance(jacobian, csr_array)
    assert jacobian.shape == (3, 27)
    dense_jacobian = jacobian.toarray()
    for i, value in enumerate(_several_values):
        expected = observable.jac(value).toarray()
        assert_array_equal(dense_jacobian[i, i * 9 : (i + 1) * 9], expected[0])


def _create_space(
    name_to_property_names: dict[str, tuple[str, ...]],
    discrete_names: tuple[str, ...],
) -> DesignSpace:
    """Create a design space with catalog and discrete variables.

    Args:
        name_to_property_names: The properties of the catalog variables.
        discrete_names: The names of the discrete variables.

    Returns:
        The design space, the catalog variables first.
    """
    space = DesignSpace()
    for name, property_names in name_to_property_names.items():
        space.add_catalog_variable(
            name, {property_name: [1.0, 2.0] for property_name in property_names}
        )

    for name in discrete_names:
        space.add_discrete_variable(name, [1, 2])

    return space


@pytest.mark.parametrize(
    ("name_to_property_names", "discrete_names", "expected"),
    [
        pytest.param(
            {"c": ("density", "cost"), "m": ("modulus",)},
            ("d",),
            ["density", "cost", "modulus", "d"],
            id="unique-properties",
        ),
        pytest.param(
            {"wing": ("density", "modulus"), "fuselage": ("density",)},
            (),
            ["wing_density", "modulus", "fuselage_density"],
            id="shared-property",
        ),
        pytest.param(
            {"c": ("density", "cost")},
            ("density",),
            ["c_density", "cost", "density"],
            id="discrete-named-like-property",
        ),
        pytest.param(
            {"c": ("density", "cost"), "e": ("density",)},
            ("d",),
            ["c_density", "cost", "e_density", "d"],
            id="all",
        ),
    ],
)
def test_shared_observable_names(
    name_to_property_names, discrete_names, expected
) -> None:
    """Check the names of the observables, qualified by the variable when shared."""
    encoding = SpaceOneHotEncoding(
        _create_space(name_to_property_names, discrete_names)
    )
    observables = encoding.create_observables()
    assert [observable.name for observable in observables] == expected


@pytest.mark.parametrize(
    ("name_to_property_names", "discrete_names"),
    [
        pytest.param(
            {"c": ("density",), "e": ("density",)},
            ("c_density",),
            id="qualified-property",
        ),
        pytest.param({"c": ("density",)}, ("c_one_hot",), id="constraint"),
    ],
)
def test_observable_name_clash(
    snapshot, name_to_property_names, discrete_names
) -> None:
    """Check the error when the names of the observables are not unique."""
    encoding = SpaceOneHotEncoding(
        _create_space(name_to_property_names, discrete_names)
    )
    with assert_exception(ValueError, snapshot):
        encoding.create_observables()
