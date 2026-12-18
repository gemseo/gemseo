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
"""Tests for VariableRenamer."""

from __future__ import annotations

import math
import re
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from numpy import array
from numpy.testing import assert_equal

from gemseo.core.discipline import Discipline
from gemseo.core.discipline.data_processor import NameMapping
from gemseo.discipline.analytic import AnalyticDiscipline
from gemseo.discipline.auto_py import AutoPyDiscipline
from gemseo.util.discipline import DisciplineVariableProperties
from gemseo.util.discipline import VariableRenamer
from gemseo.util.discipline import VariableTranslation
from gemseo.util.discipline import get_discipline_variable_properties
from gemseo.util.discipline import rename_discipline_variables
from gemseo.util.discipline import update_default_input_values
from gemseo.util.testing.helper import assert_exception

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Mapping

    from gemseo.util.typing import StrKeyMapping


def _build_namemapping_input(
    original_dict: Mapping[str, str],
    index: int,
) -> tuple[Mapping[str, str], Mapping[str, str]]:
    """Build the two mappings of a `NameMapping`.

    Args:
        original_dict: The mapping to place.
        index: `0` to place it as the input mapping, `1` as the output mapping.

    Returns:
        The input mapping and the output mapping.
    """
    lst = [{}, {}]
    lst[index] = original_dict
    return tuple(lst)


@pytest.fixture(scope="module")
def translations() -> tuple[
    VariableTranslation, VariableTranslation, VariableTranslation
]:
    """Three translations."""
    return (
        VariableTranslation(
            discipline_name="A",
            is_input=True,
            variable_name="a",
            new_variable_name="x",
        ),
        VariableTranslation(
            discipline_name="B",
            is_input=False,
            variable_name="b",
            new_variable_name="y",
        ),
        VariableTranslation(
            discipline_name="A",
            is_input=False,
            variable_name="c",
            new_variable_name="z",
        ),
    )


@pytest.fixture(scope="module")
def translators() -> dict[str, tuple[dict[str, str], dict[str, str]]]:
    """The translators."""
    return {"A": ({"a": "x"}, {"c": "z"}), "B": ({}, {"b": "y"})}


@pytest.fixture
def disciplines() -> tuple[
    AnalyticDiscipline, AnalyticDiscipline, AnalyticDiscipline, AnalyticDiscipline
]:
    """Four analytic disciplines."""
    return (
        AnalyticDiscipline({"c": "2*a"}, name="A"),
        AnalyticDiscipline({"t": "3*g"}, name="C"),
        AnalyticDiscipline({"c": "4*a"}, name="A"),
        AnalyticDiscipline({"b": "5*j"}, name="B"),
    )


def test_variable_translation():
    """Check VariableTranslation."""
    for is_input in [True, False]:
        translation = VariableTranslation(
            discipline_name="a",
            is_input=is_input,
            variable_name="b",
            new_variable_name="c",
        )
        assert translation._fields == (
            "discipline_name",
            "is_input",
            "variable_name",
            "new_variable_name",
        )
        assert translation.discipline_name == "a"
        assert translation.is_input == is_input
        assert translation.variable_name == "b"
        assert translation.new_variable_name == "c"
        assert str(translation) == repr(translation) == f"'a'.{is_input}.'b'='c'"


def test_variable_renamer(
    translations: tuple[VariableTranslation, VariableTranslation, VariableTranslation],
    translators: dict[str, tuple[dict[str, str], dict[str, str]]],
):
    """Check VariableRenamer."""
    renamer = VariableRenamer.from_translations(*translations)
    assert renamer.translations == translations
    assert renamer.translators == translators
    expected = """
+-----------------+-----------+---------------+-------------------+
| Discipline name | Is input? | Variable name | New variable name |
+-----------------+-----------+---------------+-------------------+
|        A        |    True   |       a       |         x         |
|        B        |   False   |       b       |         y         |
|        A        |   False   |       c       |         z         |
+-----------------+-----------+---------------+-------------------+
"""  # noqa: E501

    assert repr(renamer) == expected[1:-1]
    expected = """
<div style='margin: 1em;'><table>
    <thead>
        <tr>
            <th>Discipline name</th>
            <th>Is input?</th>
            <th>Variable name</th>
            <th>New variable name</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>A</td>
            <td>True</td>
            <td>a</td>
            <td>x</td>
        </tr>
        <tr>
            <td>B</td>
            <td>False</td>
            <td>b</td>
            <td>y</td>
        </tr>
        <tr>
            <td>A</td>
            <td>False</td>
            <td>c</td>
            <td>z</td>
        </tr>
    </tbody>
</table></div>
"""
    assert renamer._repr_html_() == expected[1:-1]


def test_variable_renamer_from_translations_and_tuples(
    translations: tuple[VariableTranslation, VariableTranslation, VariableTranslation],
    translators: dict[str, tuple[dict[str, str], dict[str, str]]],
):
    """Check VariableRenamer from translations and tuples."""
    renamer = VariableRenamer.from_translations(
        ("A", True, "a", "x"),
        VariableTranslation(
            discipline_name="B",
            is_input=False,
            variable_name="b",
            new_variable_name="y",
        ),
        ("A", False, "c", "z"),
    )
    assert renamer.translations == translations
    assert renamer.translators == translators


def test_variable_renamer_from_dictionary(
    translators: dict[str, tuple[dict[str, str], dict[str, str]]],
):
    """Check VariableRenamer from dictionary."""
    renamer = VariableRenamer.from_dictionary({
        "A": ({"a": "x"}, {"c": "z"}),
        "B": ({}, {"b": "y"}),
    })
    translations = (
        VariableTranslation(
            discipline_name="A",
            is_input=True,
            variable_name="a",
            new_variable_name="x",
        ),
        VariableTranslation(
            discipline_name="A",
            is_input=False,
            variable_name="c",
            new_variable_name="z",
        ),
        VariableTranslation(
            discipline_name="B",
            is_input=False,
            variable_name="b",
            new_variable_name="y",
        ),
    )
    assert renamer.translations == translations
    assert renamer.translators == translators


@pytest.mark.parametrize(
    ("sep", "file_name"),
    [({}, "translations.csv"), ({"sep": ";"}, "translations_sep.csv")],
)
def test_variable_renamer_from_csv(
    sep,
    file_name,
    translations: tuple[VariableTranslation, VariableTranslation, VariableTranslation],
    translators: dict[str, tuple[dict[str, str], dict[str, str]]],
):
    """Check VariableRenamer from a CSV file."""
    file_path = Path(__file__).parent / "data" / file_name
    renamer = VariableRenamer.from_csv(file_path, **sep)
    assert renamer.translations == translations
    assert renamer.translators == translators


def test_variable_renamer_from_spread_sheet(
    translations: tuple[VariableTranslation, VariableTranslation, VariableTranslation],
    translators: dict[str, tuple[dict[str, str], dict[str, str]]],
):
    """Check VariableRenamer from a spreadsheet file."""
    file_path = Path(__file__).parent / "data" / "translations.xlsx"
    renamer = VariableRenamer.from_spreadsheet(file_path)
    assert renamer.translations == translations
    assert renamer.translators == translators


@pytest.mark.parametrize(
    "translation",
    [
        ("A", "out", "a", "x"),
        ("A", "", "a", "x"),
        ("A", 1, "a", "x"),
        ("A", None, "a", "x"),
        VariableTranslation(
            discipline_name="A",
            is_input="out",
            variable_name="a",
            new_variable_name="x",
        ),
    ],
    ids=["tuple_str", "tuple_empty", "tuple_int", "tuple_none", "variable_translation"],
)
def test_add_translation_is_input_not_bool(translation, snapshot):
    """Check the error raised when `is_input` is neither `True` nor `False`."""
    with assert_exception(TypeError, snapshot):
        VariableRenamer.from_translations(translation)


@pytest.mark.parametrize(
    ("file_name", "create_renamer"),
    [
        ("translations_is_input_not_bool.csv", VariableRenamer.from_csv),
        ("translations_is_input_not_bool.xlsx", VariableRenamer.from_spreadsheet),
    ],
)
def test_renaming_from_file_is_input_not_bool(file_name, create_renamer, snapshot):
    """Check the error raised when `is_input` is misspelled in a renaming file."""
    file_path = Path(__file__).parent / "data" / file_name
    with assert_exception(TypeError, snapshot):
        create_renamer(file_path)


def test_rename_twice_log(caplog: pytest.LogCaptureFixture):
    """Check the message logged when renaming a variable twice with same name."""
    translations = (
        VariableTranslation(
            discipline_name="A",
            is_input=True,
            variable_name="a",
            new_variable_name="x",
        ),
        VariableTranslation(
            discipline_name="A",
            is_input=True,
            variable_name="a",
            new_variable_name="x",
        ),
    )
    VariableRenamer.from_translations(*translations)
    assert caplog.record_tuples[0] == (
        "gemseo.util.discipline",
        30,
        (
            "In discipline 'A', "
            "the variable 'a' cannot be renamed to 'x' "
            "because it has already been renamed to 'x'."
        ),
    )


def test_rename_twice_error(snapshot):
    """Check the error message raised when renaming a variable twice with diff name."""
    translations = (
        VariableTranslation(
            discipline_name="A",
            is_input=True,
            variable_name="a",
            new_variable_name="x",
        ),
        VariableTranslation(
            discipline_name="A",
            is_input=True,
            variable_name="a",
            new_variable_name="y",
        ),
    )
    re.escape(
        "In discipline 'A', "
        "the variable 'a' cannot be renamed to 'y' "
        "because it has already been renamed to 'x'."
    )
    with assert_exception(ValueError, snapshot):
        VariableRenamer.from_translations(*translations)


def test_add_translations_by_variable():
    """Check the method add_translations_by_variable."""
    renamer = VariableRenamer()
    renamer.add_translations_by_variable("x", {"A": ["a", True], "B": ["b", False]})
    renamer.add_translations_by_variable("z", {"C": ["c", True]})
    assert renamer.translations == (
        VariableTranslation(
            discipline_name="A",
            is_input=True,
            variable_name="a",
            new_variable_name="x",
        ),
        VariableTranslation(
            discipline_name="B",
            is_input=False,
            variable_name="b",
            new_variable_name="x",
        ),
        VariableTranslation(
            discipline_name="C",
            is_input=True,
            variable_name="c",
            new_variable_name="z",
        ),
    )
    assert renamer.translators == {
        "A": ({"a": "x"}, {}),
        "B": ({}, {"b": "x"}),
        "C": ({"c": "z"}, {}),
    }


def test_add_translations_by_discipline():
    """Check the method add_translations_by_discipline."""
    renamer = VariableRenamer()
    renamer.add_translations_by_discipline("A", {"a": "x"}, {"b": "x"})
    renamer.add_translations_by_discipline("C", {"c": "z"}, {})
    assert renamer.translations == (
        VariableTranslation(
            discipline_name="A",
            is_input=True,
            variable_name="a",
            new_variable_name="x",
        ),
        VariableTranslation(
            discipline_name="A",
            is_input=False,
            variable_name="b",
            new_variable_name="x",
        ),
        VariableTranslation(
            discipline_name="C",
            is_input=True,
            variable_name="c",
            new_variable_name="z",
        ),
    )
    assert renamer.translators == {"A": ({"a": "x"}, {"b": "x"}), "C": ({"c": "z"}, {})}


def test_rename_discipline_variables(
    disciplines: tuple[
        AnalyticDiscipline, AnalyticDiscipline, AnalyticDiscipline, AnalyticDiscipline
    ],
    translators: dict[str, tuple[dict[str, str], dict[str, str]]],
    caplog: pytest.LogCaptureFixture,
):
    """Check rename_discipline_variables.

    Translators: {"A": ({"a": "x"}, {"c": "z"}), "B": ({}, {"b": "y"})}

    Disciplines:
        - AnalyticDiscipline({"c": "2*a"}, name="A"): rename a to x and c to z
        - AnalyticDiscipline({"t": "3*g"}, name="C"): no renaming
        - AnalyticDiscipline({"c": "4*a"}, name="A"): rename a to x and c to z
        - AnalyticDiscipline({"b": "5*j"}, name="B"): rename b to y
    """
    rename_discipline_variables(disciplines, translators)
    disc_a, disc_c, other_disc_a, disc_b = disciplines
    assert_equal(disc_a.execute({"x": array([3.0])})["z"], array([6.0]))
    assert_equal(disc_c.execute({"g": array([3.0])})["t"], array([9.0]))
    assert_equal(other_disc_a.execute({"x": array([3.0])})["z"], array([12.0]))
    assert_equal(disc_b.execute({"j": array([3.0])})["y"], array([15.0]))
    assert caplog.record_tuples[0] == (
        "gemseo.util.discipline",
        30,
        "The discipline 'C' has no translator.",
    )


@pytest.mark.parametrize(
    ("translators", "error"),
    [
        pytest.param({"A": ({"a": "b"}, {})}, ValueError, id="kept-name"),
        pytest.param({"A": ({"a": "x", "b": "x"}, {})}, ValueError, id="same-new-name"),
        pytest.param(
            {
                "A": ({"a": "b", "foo": "q"}, {"c": "d:e"}),
                "B": ({"u": "z", "bar": "v"}, {}),
            },
            ValueError,
            id="several",
        ),
        pytest.param(
            {"A": ({"a": "x"}, {}), "B": {"u": "v"}}, TypeError, id="not-a-pair"
        ),
        pytest.param(
            {"A": {"a": "x"}, "B": ({}, {}, {})}, TypeError, id="several-not-pairs"
        ),
        pytest.param({"A": 3}, TypeError, id="no-length"),
        pytest.param({"A": (["a"], [])}, TypeError, id="pair-of-lists"),
        pytest.param({"A": ({"a": 1}, {})}, TypeError, id="new-name-not-a-string"),
    ],
)
def test_rename_discipline_variables_error(
    translators: Mapping[str, tuple[Mapping[str, str], Mapping[str, str]]],
    error: type[Exception],
    snapshot,
):
    """Check that rename_discipline_variables renames nothing when it raises."""
    disciplines = (
        AnalyticDiscipline({"c": "a+2*b"}, name="A"),
        AnalyticDiscipline({"w": "3*u"}, name="B"),
    )
    with assert_exception(error, snapshot):
        rename_discipline_variables(disciplines, translators)

    assert [
        (
            list(discipline.io.input_grammar),
            list(discipline.io.output_grammar),
            discipline.io.data_processor,
        )
        for discipline in disciplines
    ] == [(["a", "b"], ["c"], None), (["u"], ["w"], None)]


def test_rename_discipline_variables_shared_grammar(snapshot):
    """Check that two translators cannot rename the same grammar."""
    disc_1 = AnalyticDiscipline({"c": "a"}, name="D1")
    disc_2 = AnalyticDiscipline({"e": "a"}, name="D2")
    disc_2.io.input_grammar = disc_1.io.input_grammar
    with assert_exception(ValueError, snapshot):
        rename_discipline_variables(
            (disc_1, disc_2), {"D1": ({"a": "x"}, {}), "D2": ({"a": "y"}, {})}
        )

    assert [
        (list(discipline.io.input_grammar), discipline.io.data_processor)
        for discipline in (disc_1, disc_2)
    ] == [(["a"], None), (["a"], None)]


def test_rename_discipline_variables_shared_grammar_renamed_once():
    """Check that a translator can rename a grammar shared with another discipline."""
    disc_1 = AnalyticDiscipline({"c": "a"}, name="D1")
    disc_2 = AnalyticDiscipline({"e": "a"}, name="D2")
    disc_2.io.input_grammar = disc_1.io.input_grammar
    rename_discipline_variables(
        (disc_1, disc_2), {"D1": ({"a": "x"}, {}), "D2": ({}, {"e": "z"})}
    )
    assert (
        tuple(disc_2.io.input_grammar),
        tuple(disc_2.io.output_grammar),
    ) == (("x",), ("z",))


@pytest.mark.parametrize(
    ("input_names", "new_input_names"),
    [
        pytest.param({"a": "b", "b": "a"}, ("b", "a"), id="swap"),
        pytest.param({"a": "b", "b": "d"}, ("b", "d"), id="chain"),
    ],
)
def test_rename_discipline_variables_permutation(
    input_names: Mapping[str, str], new_input_names: tuple[str, str]
):
    """Check rename_discipline_variables when a new name is a renamed name."""
    discipline = AnalyticDiscipline({"c": "a+2*b"}, name="A")
    rename_discipline_variables((discipline,), {"A": (input_names, {})})
    new_a, new_b = new_input_names
    input_data = {new_a: array([1.0]), new_b: array([2.0])}
    jacobian = discipline.linearize(input_data, compute_all_jacobians=True)
    assert_equal(discipline.io.output_data["c"], array([5.0]))
    assert_equal(jacobian["c"][new_a], array([[1.0]]))
    assert_equal(jacobian["c"][new_b], array([[2.0]]))


def test_rename_discipline_variables_type_and_value_errors(snapshot):
    """Check that a TypeError of rename_discipline_variables notes the ValueError."""
    disciplines = (
        AnalyticDiscipline({"c": "a"}, name="A"),
        AnalyticDiscipline({"w": "u"}, name="B"),
    )
    translators = {"A": ({"foo": "x"}, {}), "B": {"u": "v"}}
    with assert_exception(TypeError, snapshot) as exception_info:
        rename_discipline_variables(disciplines, translators)

    assert exception_info.value.__notes__ == [
        (
            "The translators cannot be applied:\n"
            "- The discipline 'A' has no input variable 'foo'."
        )
    ]


def test_rename_discipline_variables_same_discipline_twice():
    """Check that a discipline passed twice is renamed once."""
    discipline = AnalyticDiscipline({"c": "a+2*b"}, name="A")
    rename_discipline_variables((discipline, discipline), {"A": ({"a": "x"}, {})})
    output_data = discipline.execute({"x": array([1.0]), "b": array([2.0])})
    assert_equal(output_data["c"], array([5.0]))


def test_rename_discipline_variables_unused_translator(
    caplog: pytest.LogCaptureFixture,
):
    """Check the warning logged for a translator matching no discipline."""
    discipline = AnalyticDiscipline({"c": "a"}, name="A")
    rename_discipline_variables(
        (discipline,), {"A": ({"a": "x"}, {}), "B": ({"a": "y"}, {})}
    )
    assert caplog.record_tuples == [
        (
            "gemseo.util.discipline",
            30,
            (
                "The translator of the discipline 'B' is not used "
                "because no discipline has this name."
            ),
        )
    ]


@pytest.mark.parametrize("in_", ["x", "y"])
@pytest.mark.parametrize("out", ["x", "y"])
@pytest.mark.parametrize(("new_in", "new_out"), [("a", "a"), ("a", "b")])
def test_rename_discipline_variables_shared_names(in_, out, new_in, new_out):
    """Check rename_discipline_variables when input and output names coincide."""
    discipline = AnalyticDiscipline({out: f"2*{in_}"}, name="Discipline")
    translator = ({in_: new_in}, {out: new_out})
    rename_discipline_variables((discipline,), {"Discipline": translator})
    discipline.execute({new_in: array([3.0])})
    assert_equal(discipline.io.input_data[new_in], array([3.0]))
    assert_equal(discipline.io.output_data[new_out], array([6.0]))


class _Doubling(Discipline):
    """A discipline computing c = 2a, with a constant Jacobian."""

    def __init__(self) -> None:  # noqa: D107
        super().__init__(name="A")
        self.io.input_grammar.update_from_names(["a"])
        self.io.output_grammar.update_from_names(["c"])
        self.io.input_grammar.defaults = {"a": array([2.0])}

    def _run(self, input_data: StrKeyMapping) -> StrKeyMapping:
        return {"c": 2 * input_data["a"]}

    def _compute_jacobian(
        self, input_names: Iterable[str] = (), output_names: Iterable[str] = ()
    ) -> None:
        self._init_jacobian()
        self.jac["c"]["a"] = array([[2.0]])


class _Squaring(_Doubling):
    """A discipline computing c = a², with a Jacobian reading the data."""

    def _run(self, input_data: StrKeyMapping) -> StrKeyMapping:
        return {"c": input_data["a"] ** 2}

    def _compute_jacobian(
        self, input_names: Iterable[str] = (), output_names: Iterable[str] = ()
    ) -> None:
        self._init_jacobian(input_names, output_names)
        dc_da = 2 * self.io.output_data["c"] / self.io.input_data["a"]
        self.jac["c"]["a"] = dc_da[:, None]


class _SquaringWithJacobianInRun(_Squaring):
    """A discipline computing c = a² and its Jacobian when executing."""

    def _run(self, input_data: StrKeyMapping) -> StrKeyMapping:
        a = input_data["a"]
        self.jac = {"c": {"a": 2 * a[:, None]}}
        self._has_jacobian = True
        return {"c": a**2}


@pytest.mark.parametrize(
    ("create_discipline", "linearization_mode", "compute_all_jacobians", "expected"),
    [
        pytest.param(_Doubling, "auto", True, 2.0, id="constant"),
        pytest.param(_Squaring, "auto", True, 6.0, id="data"),
        pytest.param(
            partial(AnalyticDiscipline, {"c": "a**2"}, name="A"),
            "auto",
            True,
            6.0,
            id="analytic",
        ),
        pytest.param(_Squaring, "hybrid_finite_differences", True, 6.0, id="hybrid"),
        pytest.param(_Doubling, "auto", False, 2.0, id="differentiated_variables"),
        pytest.param(
            _SquaringWithJacobianInRun, "auto", True, 6.0, id="jacobian_in_run"
        ),
    ],
)
def test_linearize_renamed_discipline(
    create_discipline: Callable[[], Discipline],
    linearization_mode: str,
    compute_all_jacobians: bool,
    expected: float,
):
    """Check that a renamed discipline computes its Jacobian with the new names."""
    discipline = create_discipline()
    rename_discipline_variables((discipline,), {"A": ({"a": "x"}, {"c": "z"})})
    discipline.linearization_mode = linearization_mode
    if not compute_all_jacobians:
        discipline.add_differentiated_inputs(["x"])
        discipline.add_differentiated_outputs(["z"])

    jacobian = discipline.linearize(
        {"x": array([3.0])}, compute_all_jacobians=compute_all_jacobians
    )
    assert jacobian.keys() == {"z"}
    assert jacobian["z"].keys() == {"x"}
    assert_equal(jacobian["z"]["x"], array([[expected]]))


class _Weighting(Discipline):
    """A discipline computing c = 2a + 3b, with a Jacobian with respect to b only."""

    def __init__(self) -> None:  # noqa: D107
        super().__init__(name="A")
        self.io.input_grammar.update_from_names(["a", "b"])
        self.io.output_grammar.update_from_names(["c"])

    def _run(self, input_data: StrKeyMapping) -> StrKeyMapping:
        return {"c": 2 * input_data["a"] + 3 * input_data["b"]}

    def _compute_jacobian(
        self, input_names: Iterable[str] = (), output_names: Iterable[str] = ()
    ) -> None:
        self.jac = {"c": {"b": array([[3.0]])}}


class _QuadraticAndLinear(Discipline):
    """A discipline computing c = a² + 3b, with a Jacobian reading the grammar."""

    def __init__(self) -> None:  # noqa: D107
        super().__init__(name="A")
        self.io.input_grammar.update_from_names(["a", "b"])
        self.io.output_grammar.update_from_names(["c"])

    def _run(self, input_data: StrKeyMapping) -> StrKeyMapping:
        return {"c": input_data["a"] ** 2 + 3 * input_data["b"]}

    def _compute_jacobian(
        self, input_names: Iterable[str] = (), output_names: Iterable[str] = ()
    ) -> None:
        name_to_derivative = {"a": 2 * self.io.input_data["a"], "b": array([3.0])}
        self.jac = {
            "c": {
                name: name_to_derivative[name][:, None]
                for name in self.io.input_grammar
            }
        }


def test_linearize_renamed_discipline_with_namespace():
    """Check the linearization of a renamed discipline with a namespace."""
    discipline = _Weighting()
    rename_discipline_variables((discipline,), {"A": ({"a": "y"}, {})})
    discipline.add_namespace_to_input("y", "ns")
    discipline.add_differentiated_inputs(["b"])
    discipline.add_differentiated_outputs(["c"])
    jacobian = discipline.linearize({"ns:y": array([5.0]), "b": array([7.0])})
    assert jacobian.keys() == {"c"}
    assert jacobian["c"].keys() == {"b"}
    assert_equal(jacobian["c"]["b"], array([[3.0]]))


def _compute_square_root(a=1.0):
    """Compute the square root of a float.

    Args:
        a: The float.

    Returns:
        The square root.
    """
    c = math.sqrt(a)
    return c  # noqa: RET504


def test_rename_discipline_variables_keeps_data_processor():
    """Check that renaming keeps the data processor of the discipline."""
    discipline = AutoPyDiscipline(_compute_square_root)
    rename_discipline_variables(
        (discipline,), {"_compute_square_root": ({"a": "x"}, {"c": "z"})}
    )
    assert_equal(discipline.execute({"x": array([4.0])})["z"], array([2.0]))


@pytest.mark.parametrize(
    ("first_translator", "second_translator", "input_names", "output_name"),
    [
        pytest.param(
            ({"a": "x"}, {"c": "z"}),
            ({"x": "y"}, {}),
            ("y", "b"),
            "z",
            id="renamed_variable",
        ),
        pytest.param(
            ({"a": "x"}, {}), ({}, {"c": "z"}), ("x", "b"), "z", id="other_variable"
        ),
        pytest.param(
            ({"a": "x"}, {}),
            ({"b": "a"}, {}),
            ("x", "a"),
            "c",
            id="new_name_is_former_name",
        ),
    ],
)
def test_rename_discipline_variables_twice(
    first_translator: tuple[dict[str, str], dict[str, str]],
    second_translator: tuple[dict[str, str], dict[str, str]],
    input_names: tuple[str, str],
    output_name: str,
):
    """Check that a discipline can be renamed twice."""
    discipline = _QuadraticAndLinear()
    rename_discipline_variables((discipline,), {"A": first_translator})
    rename_discipline_variables((discipline,), {"A": second_translator})
    name_of_a, name_of_b = input_names
    jacobian = discipline.linearize(
        {name_of_a: array([5.0]), name_of_b: array([7.0])}, compute_all_jacobians=True
    )
    assert_equal(discipline.io.output_data[output_name], array([46.0]))
    assert jacobian.keys() == {output_name}
    assert jacobian[output_name].keys() == {name_of_a, name_of_b}
    assert_equal(jacobian[output_name][name_of_a], array([[10.0]]))
    assert_equal(jacobian[output_name][name_of_b], array([[3.0]]))


def test_get_discipline_variable_properties():
    """Check get_discipline_variable_properties."""
    discipline = AnalyticDiscipline({"foo": "foo"})
    grammars = [discipline.io.input_grammar, discipline.io.output_grammar]
    description = "The description of foo."
    for index, grammar in enumerate(grammars):
        grammar.descriptions["foo"] = description
        name_to_properties = get_discipline_variable_properties(discipline)[index]
        assert name_to_properties["foo"] == DisciplineVariableProperties(
            current_name="foo",
            original_name="foo",
            current_name_without_namespace="foo",
            description=description,
        )
        grammar.rename_element("foo", "bar")
        discipline.io.data_processor = NameMapping(
            *_build_namemapping_input({"bar": "foo"}, index)
        )
        name_to_properties = get_discipline_variable_properties(discipline)[index]
        assert name_to_properties["bar"] == DisciplineVariableProperties(
            current_name="bar",
            original_name="foo",
            current_name_without_namespace="bar",
            description=description,
        )
        grammar.rename_element("bar", "baz")
        discipline.io.data_processor = NameMapping(
            *_build_namemapping_input({"baz": "foo"}, index)
        )
        name_to_properties = get_discipline_variable_properties(discipline)[index]
        assert name_to_properties["baz"] == DisciplineVariableProperties(
            current_name="baz",
            original_name="foo",
            current_name_without_namespace="baz",
            description=description,
        )
        grammar.add_namespace("baz", "ns")
        name_to_properties = get_discipline_variable_properties(discipline)[index]
        assert name_to_properties["ns:baz"] == DisciplineVariableProperties(
            current_name="ns:baz",
            original_name="foo",
            current_name_without_namespace="baz",
            description=description,
        )
        del grammar.descriptions["ns:baz"]
        name_to_properties = get_discipline_variable_properties(discipline)[index]
        assert name_to_properties["ns:baz"] == DisciplineVariableProperties(
            current_name="ns:baz",
            original_name="foo",
            current_name_without_namespace="baz",
            description="",
        )


def test_update_default_input_values():
    """Check that update_default_input_values works correctly."""
    discipline_1 = AnalyticDiscipline({"y1": "a+b"})
    discipline_2 = AnalyticDiscipline({"y2": "a+b+c"})
    update_default_input_values([discipline_1, discipline_2], {"a": 1.0, "c": 2.0})
    assert discipline_1.io.input_grammar.defaults == {"a": 1.0, "b": 0.0}
    assert discipline_2.io.input_grammar.defaults == {"a": 1.0, "b": 0.0, "c": 2.0}
