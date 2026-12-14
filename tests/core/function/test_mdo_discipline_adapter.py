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
#    INITIAL AUTHORS - initial API and implementation and/or
#                       initial documentation
#        :author: Matthias De Lozzo
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
from __future__ import annotations

import operator
import pickle
from functools import partial
from typing import TYPE_CHECKING
from typing import ClassVar
from typing import Final

import pytest
from numpy import array
from numpy import delete
from numpy import dtype
from numpy import int64
from numpy import nan
from numpy import ndarray
from numpy import zeros
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal
from numpy.testing import assert_equal
from pandas import Series

from gemseo.core.data_converter.base import BaseDataConverter
from gemseo.core.discipline import Discipline
from gemseo.core.function.discipline_adapter import DisciplineAdapter
from gemseo.core.function.discipline_adapter_generator import DisciplineAdapterGenerator
from gemseo.discipline.analytic import AnalyticDiscipline
from gemseo.discipline.auto_py import AutoPyDiscipline
from gemseo.space import Catalog
from gemseo.space.variable import CatalogVariable
from gemseo.space.variable import CategoricalVariable
from gemseo.util.constant import read_only_empty_dict
from gemseo.util.derivative.approximation_mode import ApproximationMode
from gemseo.util.derivative.approximator.factory import GradientApproximatorFactory
from gemseo.util.testing.helper import assert_exception
from tests.space.catalog._material_catalog import integer_material_catalog
from tests.space.catalog._material_catalog import material_catalog

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Sequence

    from gemseo.core.function.array_function import ArrayFunction
    from gemseo.core.grammar.properties import GrammarProperties
    from gemseo.util.typing import StrKeyMapping

input_vector = array([1.0, 1.0])


def create_disciplinary_function(
    default_input_data: GrammarProperties = read_only_empty_dict,
    name_to_size: Mapping[str, int] = read_only_empty_dict,
) -> DisciplineAdapter:
    """Create a disciplinary function.

    Args:
        default_input_data: The default inputs passed at instantiation.
        name_to_size: The input sizes passed at instantiation.
    """

    def my_func(x: float, y: float = 0.0) -> float:
        z = x + y
        return z  # noqa: RET504

    def my_jac(x: float, y: float = 0.0) -> ndarray:
        return array([[1.0, 1.0]])

    discipline = AutoPyDiscipline(my_func, py_jac=my_jac)
    discipline.add_differentiated_inputs(["x", "y"])
    discipline.add_differentiated_outputs(["z"])
    return DisciplineAdapter(
        ["x", "y"],
        ["z"],
        default_input_data or {},  # Because READ_ONLY_EMPTY_DICT cannot be pickled.
        discipline,
        name_to_size=name_to_size,
    )


@pytest.fixture
def disciplinary_function() -> DisciplineAdapter:
    """A disciplinary function."""
    return create_disciplinary_function()


def check_func_and_jac_evaluation(mdo_function: ArrayFunction) -> None:
    """Check the evaluation of the function and its Jacobian."""
    assert_equal(mdo_function.evaluate(input_vector), array([2.0]))
    assert_equal(mdo_function.jac(input_vector), array([1.0, 1.0]))


def test_error(disciplinary_function, snapshot) -> None:
    """Check that a ValueError is raised when the size of an input cannot be guessed."""
    with assert_exception(ValueError, snapshot):
        disciplinary_function.func(input_vector)


def test_error_several_inputs(snapshot) -> None:
    """Check the error message when several input sizes cannot be guessed."""

    def my_func(x: float, y: float) -> float:
        z = x + y
        return z  # noqa: RET504

    function = DisciplineAdapter(["x", "y"], ["z"], {}, AutoPyDiscipline(my_func))
    with assert_exception(ValueError, snapshot):
        function.func(input_vector)


def test_discipline_local_data(disciplinary_function) -> None:
    """Check that input sizes can be guessed from the discipline's local data."""
    disciplinary_function._DisciplineAdapter__discipline.io.input_data.update({
        "x": array([1.0])
    })
    check_func_and_jac_evaluation(disciplinary_function)


def test_discipline_default_inputs(disciplinary_function) -> None:
    """Check that input sizes can be guessed from the discipline's default inputs."""
    disciplinary_function._DisciplineAdapter__discipline.io.input_grammar.defaults.update({
        "x": array([1.0])
    })
    check_func_and_jac_evaluation(disciplinary_function)


def test_default_inputs() -> None:
    """Check that input sizes can be guessed from the function's default inputs."""
    disciplinary_function = create_disciplinary_function(
        default_input_data={"x": array([1.0])}
    )
    check_func_and_jac_evaluation(disciplinary_function)


def test_names_to_sizes() -> None:
    """Check that input sizes can be guessed from the function's input sizes."""
    disciplinary_function = create_disciplinary_function(name_to_size={"x": 1})
    check_func_and_jac_evaluation(disciplinary_function)


def test_error_differentiated_input(snapshot) -> None:
    """Check the error message when the size of a differentiated input is unknown."""

    def my_func(y: float, x: float = 0.0) -> float:
        z = x + y
        return z  # noqa: RET504

    function = DisciplineAdapter(
        ["x"],
        ["z"],
        {},
        AutoPyDiscipline(my_func),
        differentiated_input_names_substitute=["y"],
    )
    with assert_exception(ValueError, snapshot):
        function.func(array([1.0]))


class DisciplineWithNonNumericInput(Discipline):
    """A discipline with a non-numeric input that is not a function input."""

    def __init__(self) -> None:
        super().__init__()
        self.input_grammar.update_from_types({"x": list, "z": float})
        self.output_grammar.update_from_types({"f": float})
        self.io.input_grammar.defaults.update({"x": [1.0], "z": 0.5})

    def _run(self, input_data):
        x = input_data["x"][0]
        z = input_data["z"]
        return {"f": x * z}


def test_non_numeric_input_not_in_input_names() -> None:
    """Check that a non-numeric, non-differentiated input does not break the adapter.

    A discipline input whose value is not a number or an array (e.g. a `list`)
    used to make the adapter crash while computing sizes for all the discipline
    inputs, even though the adapter only needs the sizes of `input_names` and
    `differentiated_input_names_substitute`.
    """
    discipline = DisciplineWithNonNumericInput()
    function = DisciplineAdapter(["z"], ["f"], {}, discipline)
    assert_equal(function.evaluate(array([0.5])), array([0.5]))


class _DisciplineWithSummingInput(Discipline):
    """A discipline whose single input `x` defaults to a size-1 array."""

    def __init__(self) -> None:
        super().__init__()
        self.input_grammar.update_from_types({"x": ndarray})
        self.output_grammar.update_from_types({"f": float})
        self.io.input_grammar.defaults.update({"x": array([1.0])})

    def _run(self, input_data):
        return {"f": float(input_data["x"].sum())}


def test_shared_name_to_size_prevails_over_discipline_size() -> None:
    """Check that a size shared with the formulation prevails over the discipline's.

    The `name_to_size` mapping passed at instantiation may be shared with the
    formulation, which seeds it with the design variable sizes. This size must
    be used to slice the input vector, even though it differs from the size
    that would be measured from the discipline's default input value.
    """
    discipline = _DisciplineWithSummingInput()
    function = DisciplineAdapter(["x"], ["f"], {}, discipline, name_to_size={"x": 3})
    assert_equal(function.evaluate(array([1.0, 2.0, 3.0])), array([6.0]))


class _DisciplineWithSquaringInput(Discipline):
    """A discipline summing the squares of its input `x`, defaulting to a size-1 array.

    Its Jacobian is approximated by finite differences.
    """

    def __init__(self) -> None:
        super().__init__()
        self.input_grammar.update_from_types({"x": ndarray})
        self.output_grammar.update_from_types({"f": float})
        self.io.input_grammar.defaults.update({"x": array([1.0])})
        self.linearization_mode = "finite_differences"

    def _run(self, input_data):
        return {"f": float((input_data["x"] ** 2).sum())}


def test_local_data_size_prevails_over_default_size() -> None:
    """Check that an input size is measured from the local data before the defaults.

    The default input values of the discipline used to prevail over its local data
    when measuring the input sizes. An approximated Jacobian was then silently
    truncated to the size of the default value: a discipline defaulting to an `x`
    of size 1 but linearized at an `x` of size 3 returned a Jacobian of shape
    `(1, 1)` instead of `(1, 3)`. The local data is more recent than the default
    input values, hence it must prevail over them.
    """
    discipline = _DisciplineWithSquaringInput()
    discipline.add_differentiated_inputs(["x"])
    discipline.add_differentiated_outputs(["f"])
    jacobian = discipline.linearize({"x": array([1.0, 2.0, 3.0])})["f"]["x"]
    assert jacobian.shape == (1, 3)
    assert_allclose(jacobian, array([[2.0, 4.0, 6.0]]), atol=1e-6)


class _DisciplineWithTwoInputs(Discipline):
    """A discipline whose inputs `x` and `y` default to size-1 arrays.

    The output `f` weights `x` and `y` differently so that a wrong split of the
    input vector between the two gives a different value rather than the same one.
    """

    def __init__(self) -> None:
        super().__init__()
        self.input_grammar.update_from_types({"x": ndarray, "y": ndarray})
        self.output_grammar.update_from_types({"f": float})
        self.io.input_grammar.defaults.update({"x": array([1.0]), "y": array([1.0])})

    def _run(self, input_data):
        return {"f": float(input_data["x"].sum() + 10.0 * input_data["y"].sum())}


def test_default_inputs_size_prevails_over_local_data_size() -> None:
    """Check that the adapter's default input data prevails over the local data.

    The discipline's local data may be stale, e.g. left over from a previous
    evaluation at another point, and of another size than the point at which the
    adapter is now evaluated. The adapter's own `default_input_data`, passed at
    instantiation, is the most trustworthy source of sizes and must prevail over
    the discipline's local data when the two disagree on the size of an input.
    """
    discipline = _DisciplineWithTwoInputs()
    discipline.io.input_data.update({"x": array([9.0])})
    function = DisciplineAdapter(
        ["x", "y"], ["f"], {"x": array([1.0, 2.0])}, discipline
    )
    assert_equal(function.evaluate(array([1.0, 2.0, 3.0])), array([33.0]))


class MaterialDiscipline(Discipline):
    """A discipline computing `y = density[material] * x` from a material label."""

    density: ClassVar[dict[str, float]] = {
        "steel": 7.8,
        "aluminium": 2.7,
        "titanium": 4.5,
    }
    """The density of the materials."""

    def __init__(self, vectorized: bool) -> None:
        super().__init__()
        material_type = ndarray if vectorized else str
        self.io.input_grammar.update_from_types({
            "material": material_type,
            "x": ndarray,
        })
        self.io.output_grammar.update_from_types({"y": ndarray})
        self.io.input_grammar.defaults = {
            "material": array(["steel"]) if vectorized else "steel",
            "x": array([1.0]),
        }
        self.received_input_data = []

    def _run(self, input_data):
        self.received_input_data.append(dict(input_data))
        material = input_data["material"]
        if isinstance(material, str):
            return {"y": self.density[material] * input_data["x"]}

        return {"y": array([self.density[m] for m in material]) * input_data["x"]}


class OnlyMaterialDiscipline(Discipline):
    """A discipline computing `y` from a material label only."""

    def __init__(self) -> None:
        super().__init__()
        self.io.input_grammar.update_from_types({"material": str})
        self.io.output_grammar.update_from_types({"y": ndarray})
        self.io.input_grammar.defaults = {"material": "steel"}

    def _run(self, input_data):
        return {"y": array([MaterialDiscipline.density[input_data["material"]]])}


class ScalarDiscipline(Discipline):
    """A discipline whose grammar declares a Python scalar input."""

    default_grammar_type = Discipline.GrammarType.SIMPLE

    def __init__(self, type_: type) -> None:
        """
        Args:
            type_: The type of the input `n`.
        """  # noqa: D205, D212
        super().__init__()
        self.io.input_grammar.update_from_types({"x": ndarray, "n": type_})
        self.io.output_grammar.update_from_types({"y": ndarray})
        self.n = None

    def _run(self, input_data: StrKeyMapping) -> StrKeyMapping:
        self.n = input_data["n"]
        return {"y": input_data["x"] * self.n}


@pytest.mark.parametrize("type_", [int, float])
def test_integer_input_declared_as_python_scalar(type_) -> None:
    """Check that an integer input declared as a Python scalar has its declared type."""
    discipline = ScalarDiscipline(type_)
    function = DisciplineAdapter(["x", "n"], ["y"], {}, discipline, {"x": 1, "n": 1})
    # As a DOE records the type of the variables of a mixed space.
    x_vect = array([2.0, 3.0])
    x_vect.dtype = dtype(x_vect.dtype, metadata={"n": int64})
    assert_allclose(function.evaluate(x_vect), array([6.0]))
    assert discipline.n == 3
    assert type(discipline.n) is type_


class ContainerDiscipline(Discipline):
    """A discipline whose input `n` is a container built by user converters."""

    default_grammar_type = Discipline.GrammarType.SIMPLE

    def __init__(self, type_: type) -> None:
        """
        Args:
            type_: The type of the input `n`.
        """  # noqa: D205, D212
        super().__init__()
        self.io.input_grammar.update_from_types({"x": ndarray, "n": type_})
        self.io.output_grammar.update_from_types({"y": ndarray})
        self.n = None

    def _run(self, input_data: StrKeyMapping) -> StrKeyMapping:
        self.n = input_data["n"]
        return {"y": input_data["x"] * sum(self.n)}


@pytest.mark.parametrize(
    ("type_", "to_array", "to_value", "get_size"),
    [
        (Series, Series.to_numpy, Series, operator.attrgetter("size")),
        (list, array, ndarray.tolist, len),
    ],
    ids=["Series", "list"],
)
def test_integer_input_converted_by_user(
    monkeypatch, type_, to_array, to_value, get_size
) -> None:
    """Check that an integer input converted by a user converter keeps its type."""
    monkeypatch.setattr(BaseDataConverter, "value_to_array_converters", {"n": to_array})
    monkeypatch.setattr(BaseDataConverter, "array_to_value_converters", {"n": to_value})
    monkeypatch.setattr(BaseDataConverter, "value_size_getters", {"n": get_size})
    discipline = ContainerDiscipline(type_)
    function = DisciplineAdapter(["x", "n"], ["y"], {}, discipline, {"x": 1, "n": 2})
    x_vect = array([2.0, 3.0, 4.0])
    x_vect.dtype = dtype(x_vect.dtype, metadata={"n": int64})
    assert_allclose(function.evaluate(x_vect), array([14.0]))
    assert type(discipline.n) is type_
    assert_equal(array(discipline.n), array([3, 4]))
    # The user converter receives an array of the type of the variable.
    assert array(discipline.n).dtype == int64


class _CatalogDiscipline(Discipline):
    """A discipline computing `y = young_modulus * x`, maybe reading the label."""

    def __init__(
        self, property_type: type = ndarray, label_type: type | None = None
    ) -> None:
        """
        Args:
            property_type: The type of the property `young_modulus`.
            label_type: The type of the label `material`, if read.
        """  # noqa: D205, D212, D415
        super().__init__()
        types = {"young_modulus": property_type, "x": ndarray}
        defaults = {
            "young_modulus": property_type(200)
            if property_type in {float, int}
            else array([200.0]),
            "x": array([1.0]),
        }
        if label_type is not None:
            types["material"] = label_type
            defaults["material"] = "steel" if label_type is str else array(["steel"])

        self.io.input_grammar.update_from_types(types)
        self.io.output_grammar.update_from_types({"y": ndarray})
        self.io.input_grammar.defaults = defaults
        self.received_input_data = []

    def _run(self, input_data):
        self.received_input_data.append(dict(input_data))
        return {"y": input_data["young_modulus"] * input_data["x"]}


class _JSONCatalogDiscipline(_CatalogDiscipline):
    """A discipline with JSON grammars computing `y` from a catalog property."""

    default_grammar_type = Discipline.GrammarType.JSON


class _NullableJSONCatalogDiscipline(_JSONCatalogDiscipline):
    """A discipline with JSON grammars whose catalog property may hold `null`."""

    def __init__(
        self, property_type: type = ndarray, label_type: type | None = None
    ) -> None:
        """
        Args:
            property_type: The type of the property `young_modulus`.
            label_type: The type of the label `material`, if read.
        """  # noqa: D205, D212, D415
        super().__init__(property_type, label_type)
        self.io.input_grammar.update_from_schema({
            "type": "object",
            "properties": {
                "young_modulus": {
                    "type": "array",
                    "items": {"type": ["number", "null"]},
                }
            },
        })


def _create_catalog_function(
    discipline: _CatalogDiscipline,
    name_to_size: Mapping[str, int] = read_only_empty_dict,
) -> DisciplineAdapter:
    """Create a function of a catalog input and a real input.

    Args:
        discipline: The discipline.
        name_to_size: The input sizes passed at instantiation.

    Returns:
        The function.
    """
    return DisciplineAdapter(
        ["material", "x"],
        ["y"],
        {},
        discipline,
        name_to_size,
        name_to_categorical_variable={
            "material": CatalogVariable(catalog=material_catalog)
        },
    )


_material_variable: Final[CategoricalVariable] = CategoricalVariable(
    labels=("steel", "aluminium", "titanium")
)
"""A categorical variable whose labels are the materials."""


@pytest.mark.parametrize(
    ("create_discipline", "variable", "x_vect", "expected_output", "expected_inputs"),
    [
        pytest.param(
            partial(MaterialDiscipline, False),
            _material_variable,
            array([2.0, 3.0]),
            4.5 * 3.0,
            {"material": "titanium"},
            id="label",
        ),
        pytest.param(
            partial(MaterialDiscipline, False),
            _material_variable,
            # As a DOE records the type of the non-real variables of a mixed space,
            # including those that are not inputs of the function, e.g. n.
            array(
                [2.0, 3.0],
                dtype=dtype(
                    "float64", metadata={"material": int64, "x": int64, "n": int64}
                ),
            ),
            4.5 * 3.0,
            {"material": "titanium"},
            id="label-dtype-metadata",
        ),
        pytest.param(
            partial(MaterialDiscipline, False),
            _material_variable,
            array([2 + 0j, 0.5 + 1e-30j]),
            4.5 * 0.5,
            {"material": "titanium"},
            id="label-complex",
        ),
        pytest.param(
            _CatalogDiscipline,
            CatalogVariable(catalog=material_catalog),
            array([2.0, 0.5]),
            110.0 * 0.5,
            {"young_modulus": array([110.0])},
            id="properties-simple-array",
        ),
        pytest.param(
            partial(_CatalogDiscipline, float),
            CatalogVariable(catalog=material_catalog),
            array([2.0, 0.5]),
            110.0 * 0.5,
            {"young_modulus": 110.0},
            id="properties-simple-scalar",
        ),
        pytest.param(
            _JSONCatalogDiscipline,
            CatalogVariable(catalog=material_catalog),
            array([2.0, 0.5]),
            110.0 * 0.5,
            {"young_modulus": array([110.0])},
            id="properties-json-array",
        ),
        pytest.param(
            partial(_JSONCatalogDiscipline, float),
            CatalogVariable(catalog=material_catalog),
            array([2.0, 0.5]),
            110.0 * 0.5,
            {"young_modulus": 110.0},
            id="properties-json-scalar",
        ),
        pytest.param(
            partial(_CatalogDiscipline, label_type=str),
            CatalogVariable(catalog=material_catalog),
            array([2.0, 0.5]),
            110.0 * 0.5,
            {"young_modulus": array([110.0]), "material": "titanium"},
            id="label-and-properties",
        ),
        pytest.param(
            _CatalogDiscipline,
            CatalogVariable(catalog=material_catalog),
            array([2 + 0j, 0.5 + 1e-30j]),
            110.0 * 0.5,
            {"young_modulus": array([110.0])},
            id="properties-complex",
        ),
        pytest.param(
            partial(_CatalogDiscipline, float),
            CatalogVariable(catalog=integer_material_catalog),
            array([2.0, 0.5]),
            110.0 * 0.5,
            {"young_modulus": 110.0},
            id="integer-property-simple-float",
        ),
        pytest.param(
            partial(_CatalogDiscipline, int),
            CatalogVariable(catalog=integer_material_catalog),
            array([2.0, 0.5]),
            110.0 * 0.5,
            {"young_modulus": 110},
            id="integer-property-simple-int",
        ),
        pytest.param(
            partial(_JSONCatalogDiscipline, float),
            CatalogVariable(catalog=integer_material_catalog),
            array([2.0, 0.5]),
            110.0 * 0.5,
            {"young_modulus": 110.0},
            id="integer-property-json-float",
        ),
        pytest.param(
            partial(_JSONCatalogDiscipline, int),
            CatalogVariable(catalog=integer_material_catalog),
            array([2.0, 0.5]),
            110.0 * 0.5,
            {"young_modulus": 110},
            id="integer-property-json-int",
        ),
        pytest.param(
            _NullableJSONCatalogDiscipline,
            CatalogVariable(catalog=integer_material_catalog),
            array([2.0, 0.5]),
            110.0 * 0.5,
            {"young_modulus": array([110.0])},
            id="integer-property-json-nullable-float",
        ),
    ],
)
def test_categorical_input_is_decoded(
    create_discipline, variable, x_vect, expected_output, expected_inputs
) -> None:
    """Check that the discipline receives the label or the properties of the choice."""
    discipline = create_discipline()
    function = DisciplineAdapter(
        ["material", "x"],
        ["y"],
        {},
        discipline,
        name_to_categorical_variable={"material": variable},
    )
    assert_allclose(
        function.evaluate(x_vect), array([expected_output]), rtol=0.0, atol=1e-15
    )
    (input_data,) = discipline.received_input_data
    assert input_data.keys() == {"x", *expected_inputs}
    for name, value in expected_inputs.items():
        assert type(input_data[name]) is type(value)
        assert_array_equal(input_data[name], value, strict=True)


@pytest.mark.parametrize(
    ("create_discipline", "variable", "expected_output", "expected_inputs"),
    [
        pytest.param(
            partial(MaterialDiscipline, True),
            _material_variable,
            array([4.5 * 0.5, 7.8, 2.7 * 2.0]),
            {"material": array(["titanium", "steel", "aluminium"])},
            id="label",
        ),
        pytest.param(
            _CatalogDiscipline,
            CatalogVariable(catalog=material_catalog),
            array([110.0 * 0.5, 200.0, 70.0 * 2.0]),
            {"young_modulus": array([110.0, 200.0, 70.0])},
            id="properties",
        ),
        pytest.param(
            partial(_CatalogDiscipline, label_type=ndarray),
            CatalogVariable(catalog=material_catalog),
            array([110.0 * 0.5, 200.0, 70.0 * 2.0]),
            {
                "young_modulus": array([110.0, 200.0, 70.0]),
                "material": array(["titanium", "steel", "aluminium"]),
            },
            id="label-and-properties",
        ),
    ],
)
def test_categorical_input_of_several_samples_is_decoded(
    create_discipline, variable, expected_output, expected_inputs
) -> None:
    """Check that the discipline receives the decoded values of several samples."""
    discipline = create_discipline()
    function = DisciplineAdapter(
        ["material", "x"],
        ["y"],
        {},
        discipline,
        name_to_categorical_variable={"material": variable},
    )
    x_vect = array([[2.0, 0.5], [0.0, 1.0], [1.0, 2.0]])
    assert_array_equal(function.evaluate(x_vect).ravel(), expected_output)
    (input_data,) = discipline.received_input_data
    assert input_data.keys() == {"x", *expected_inputs}
    for name, value in expected_inputs.items():
        assert_equal(input_data[name], value)


def test_catalog_input_out_of_range(snapshot) -> None:
    """Check the error when the position of a catalog input is not one of a label."""
    function = _create_catalog_function(_CatalogDiscipline())
    with assert_exception(ValueError, snapshot):
        function.evaluate(array([3.0, 0.5]))


@pytest.mark.parametrize(
    ("input_names", "name_to_variable"),
    [
        pytest.param(
            ["material", "young_modulus", "x"],
            {"material": CatalogVariable(catalog=material_catalog)},
            id="variable-and-property",
        ),
        pytest.param(
            ["material", "alloy", "x"],
            {
                "material": CatalogVariable(catalog=material_catalog),
                "alloy": CatalogVariable(catalog=integer_material_catalog),
            },
            id="two-catalogs",
        ),
    ],
)
def test_input_fed_twice(input_names, name_to_variable, snapshot) -> None:
    """Check the error when a discipline input is fed by two design variables."""
    with assert_exception(ValueError, snapshot):
        DisciplineAdapter(
            input_names,
            ["y"],
            {},
            _CatalogDiscipline(),
            name_to_categorical_variable=name_to_variable,
        )


@pytest.mark.parametrize(
    ("default_input_data", "expected"),
    [
        pytest.param({}, 2, id="grammar-defaults"),
        pytest.param({"x": array([1.0, 2.0])}, 3, id="default-input-data"),
    ],
)
def test_input_dimension_without_sizes(default_input_data, expected) -> None:
    """Check the input dimension of a catalog input that is not a discipline input."""
    function = DisciplineAdapter(
        ["material", "x"],
        ["y"],
        default_input_data,
        _CatalogDiscipline(),
        name_to_categorical_variable={
            "material": CatalogVariable(catalog=material_catalog)
        },
    )
    assert function.input_dimension == expected


@pytest.mark.parametrize(
    ("kwargs", "x_vect"),
    [
        pytest.param(
            {
                "name_to_categorical_variable": {
                    "material": CatalogVariable(catalog=material_catalog)
                }
            },
            array([2.0, 0.5]),
            id="position",
        ),
        pytest.param(
            {"name_to_weighted_catalog": {"material": material_catalog}},
            array([0.0, 0.0, 1.0, 0.5]),
            id="weights",
        ),
    ],
)
def test_shared_sizes_without_catalog_input(kwargs, x_vect) -> None:
    """Check that the size of a catalog input is not written into a shared mapping."""
    name_to_size = {"x": 1}
    function = DisciplineAdapter(
        ["material", "x"], ["y"], {}, _CatalogDiscipline(), name_to_size, **kwargs
    )
    assert_allclose(
        function.evaluate(x_vect), array([110.0 * 0.5]), rtol=0.0, atol=1e-12
    )
    assert name_to_size == {"x": 1}


@pytest.mark.parametrize(
    ("create_discipline", "variable", "expected"),
    [
        pytest.param(
            OnlyMaterialDiscipline,
            CategoricalVariable(labels=("steel", "aluminium")),
            2.7,
            id="label",
        ),
        pytest.param(
            partial(AnalyticDiscipline, {"y": "young_modulus"}),
            CatalogVariable(catalog=material_catalog),
            70.0,
            id="properties",
        ),
    ],
)
def test_jacobian_wrt_categorical_inputs_only(
    create_discipline, variable, expected
) -> None:
    """Check that the Jacobian has no column when all the inputs are categorical."""
    generator = DisciplineAdapterGenerator(
        create_discipline(), {"material": 1}, {"material": variable}
    )
    function = generator.get_function(["material"], ["y"])
    assert function.differentiated_input_names_substitute == []
    assert_array_equal(function.evaluate(array([1.0])), array([expected]))
    assert function.jac(array([1.0])).shape == (0,)


def test_jacobian_wrt_catalog_input() -> None:
    """Check that the Jacobian has no column for a catalog input."""
    discipline = AnalyticDiscipline({"y": "young_modulus*x"})
    generator = DisciplineAdapterGenerator(
        discipline,
        name_to_categorical_variable={
            "material": CatalogVariable(catalog=material_catalog)
        },
    )
    function = generator.get_function(["material", "x"], ["y"])
    assert_array_equal(function.jac(array([2.0, 0.5])), array([110.0]))


@pytest.mark.parametrize(
    ("create_discipline", "kwargs"),
    [
        pytest.param(
            partial(MaterialDiscipline, False),
            {
                "name_to_categorical_variable": {
                    "material": CategoricalVariable(
                        labels=("steel", "aluminium", "titanium")
                    )
                }
            },
            id="label",
        ),
        pytest.param(
            _CatalogDiscipline,
            {
                "name_to_categorical_variable": {
                    "material": CatalogVariable(catalog=material_catalog)
                }
            },
            id="properties",
        ),
        pytest.param(
            _CatalogDiscipline,
            {"name_to_weighted_catalog": {"material": material_catalog}},
            id="weights",
        ),
    ],
)
def test_categorical_input_is_not_linear(create_discipline, kwargs) -> None:
    """Check that a function of a categorical or weights input is not linear."""
    discipline = create_discipline()
    discipline.io.set_linear_relationships()
    function = DisciplineAdapter(["material", "x"], ["y"], {}, discipline, **kwargs)
    assert not function.is_linear


_thickness_catalog: Final[Catalog] = Catalog(properties={"thickness": [1.0, 2.0, 5.0]})
"""The catalog of the values of a discrete variable."""


def _create_weighted_function(
    expressions: Mapping[str, str],
    input_names: Sequence[str],
    name_to_weighted_catalog: Mapping[str, Catalog],
    name_to_categorical_variable: Mapping[str, CatalogVariable] = read_only_empty_dict,
    differentiated_input_names_substitute: Sequence[str] = (),
) -> DisciplineAdapter:
    """Create a function of weights inputs from an analytic discipline.

    Args:
        expressions: The expressions of the outputs of the discipline.
        input_names: The names of the inputs of the function.
        name_to_weighted_catalog: The catalogs of the weights inputs.
        name_to_categorical_variable: The variables of the categorical inputs.
        differentiated_input_names_substitute: The names of the inputs
            with respect to which to differentiate the function.
            If empty, use all the inputs but the categorical ones.

    Returns:
        The function of the weights inputs.
    """
    generator = DisciplineAdapterGenerator(
        AnalyticDiscipline(expressions),
        name_to_categorical_variable=name_to_categorical_variable,
        name_to_weighted_catalog=name_to_weighted_catalog,
    )
    return generator.get_function(
        input_names,
        tuple(expressions),
        differentiated_input_names_substitute=differentiated_input_names_substitute,
    )


@pytest.mark.parametrize(
    ("approximation_mode", "step", "tolerance"),
    [
        pytest.param(
            ApproximationMode.CENTERED_DIFFERENCES, 1e-6, 1e-6, id="finite-differences"
        ),
        pytest.param(ApproximationMode.COMPLEX_STEP, 1e-30, 1e-12, id="complex-step"),
    ],
)
@pytest.mark.parametrize(
    (
        "expressions",
        "input_names",
        "name_to_weighted_catalog",
        "name_to_categorical_variable",
        "x_vect",
        "expected",
    ),
    [
        pytest.param(
            {"y": "young_modulus*x**2", "z": "x"},
            ("material_weights", "x"),
            {"material_weights": material_catalog},
            {},
            array([0.2, 0.3, 0.5, 2.0]),
            # young_modulus = 0.2*200 + 0.3*70 + 0.5*110 = 116.
            array([116.0 * 2.0**2, 2.0]),
            id="weights-first",
        ),
        pytest.param(
            {"y": "young_modulus*x**2", "z": "x"},
            ("x", "material_weights"),
            {"material_weights": material_catalog},
            {},
            array([2.0, 1.0, 1.0, 2.0]),
            # young_modulus = (200 + 70 + 2*110) / 4 = 122.5.
            array([122.5 * 2.0**2, 2.0]),
            id="weights-last-not-normalized",
        ),
        pytest.param(
            {"y": "young_modulus*thickness*x"},
            ("material_weights", "x", "thickness_weights"),
            {
                "material_weights": material_catalog,
                "thickness_weights": _thickness_catalog,
            },
            {},
            array([0.2, 0.3, 0.5, 2.0, 0.5, 0.25, 0.25]),
            # thickness = 0.5*1 + 0.25*2 + 0.25*5 = 2.25.
            array([116.0 * 2.25 * 2.0]),
            id="two-catalogs",
        ),
        pytest.param(
            {"y": "thickness**2*x"},
            ("thickness_weights", "x"),
            {"thickness_weights": _thickness_catalog},
            {},
            array([0.5, 0.25, 0.25, 2.0]),
            array([2.25**2 * 2.0]),
            id="discrete-variable",
        ),
        pytest.param(
            {"y": "young_modulus*thickness*x"},
            ("material", "thickness_weights", "x"),
            # The weights of the material are not an input of the function.
            {
                "material_weights": material_catalog,
                "thickness_weights": _thickness_catalog,
            },
            {"material": CatalogVariable(catalog=material_catalog)},
            array([2.0, 0.5, 0.25, 0.25, 2.0]),
            array([110.0 * 2.25 * 2.0]),
            id="with-position",
        ),
    ],
)
@pytest.mark.parametrize("pickled", [False, True], ids=["original", "pickled"])
def test_weighted_catalog(
    expressions,
    input_names,
    name_to_weighted_catalog,
    name_to_categorical_variable,
    x_vect,
    expected,
    approximation_mode,
    step,
    tolerance,
    pickled,
) -> None:
    """Check the values and the Jacobian of a function of weights inputs.

    The Jacobian is checked against an approximation,
    whose columns of the positions of alternatives, which have no derivative,
    are removed.
    """
    function = _create_weighted_function(
        expressions,
        input_names,
        name_to_weighted_catalog,
        name_to_categorical_variable,
    )
    if pickled:
        function = pickle.loads(pickle.dumps(function))
    assert_allclose(function.evaluate(x_vect), expected, rtol=1e-12, atol=0.0)
    approximation = (
        GradientApproximatorFactory()
        .create(approximation_mode, function.evaluate, step=step)
        .f_gradient(x_vect)
    )
    approximation = delete(
        approximation,
        [
            index
            for index, name in enumerate(input_names)
            if name in name_to_categorical_variable
        ],
        axis=-1,
    )
    assert_allclose(
        function.jac(x_vect),
        approximation,
        rtol=tolerance,
        atol=tolerance,
    )


def test_weights_jacobian_follows_substitute_order() -> None:
    """Check that the columns of the Jacobian follow the order of the substitute."""
    function = _create_weighted_function(
        {"y": "young_modulus*x**2", "z": "x"},
        ("material_weights", "x"),
        {"material_weights": material_catalog},
        {},
        ("x", "material_weights"),
    )
    x_vect = array([0.2, 0.3, 0.5, 2.0])
    approximation = (
        GradientApproximatorFactory()
        .create(ApproximationMode.COMPLEX_STEP, function.evaluate, step=1e-30)
        .f_gradient(x_vect)
    )
    assert_allclose(
        function.jac(x_vect),
        approximation[:, [3, 0, 1, 2]],
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("position", [0, 1, 2], ids=["steel", "aluminium", "titanium"])
def test_weights_of_a_vertex(position) -> None:
    """Check that the weights of a vertex give the properties of this alternative."""
    weights = zeros(3)
    weights[position] = 2.0
    function = DisciplineAdapter(
        ["material", "x"],
        ["y"],
        {},
        _CatalogDiscipline(),
        name_to_weighted_catalog={"material": material_catalog},
    )
    assert_allclose(
        function.evaluate(array([*weights, 0.5])),
        _create_catalog_function(_CatalogDiscipline()).evaluate(array([position, 0.5])),
        rtol=1e-12,
        atol=0.0,
    )


@pytest.mark.parametrize(
    "x_vect",
    [
        pytest.param(array([-1.0, 1.0, 1.0, 0.5]), id="negative"),
        pytest.param(array([0.0, 0.0, 0.0, 0.5]), id="zero-sum"),
        pytest.param(array([nan, 1.0, 1.0, 0.5]), id="not-finite"),
        pytest.param(array([[0.0, 0.0, 1.0, 0.5]]), id="several-samples"),
    ],
)
def test_wrong_weights(x_vect, snapshot) -> None:
    """Check the error when the weights cannot be combined."""
    function = DisciplineAdapter(
        ["material", "x"],
        ["y"],
        {},
        _CatalogDiscipline(),
        name_to_weighted_catalog={"material": material_catalog},
    )
    with assert_exception(ValueError, snapshot):
        function.evaluate(x_vect)


def test_weights_feeding_nothing(snapshot) -> None:
    """Check that weights feeding no discipline input are not weights inputs.

    Their size is then unknown.
    """
    function = DisciplineAdapter(
        ["material", "x"],
        ["y"],
        {},
        _CatalogDiscipline(),
        name_to_weighted_catalog={"material": Catalog(properties={"density": [7.8]})},
    )
    with assert_exception(ValueError, snapshot):
        function.evaluate(array([1.0, 0.5]))
