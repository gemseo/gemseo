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
"""Tests for the adapter of an evaluation scenario."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from numpy import allclose
from numpy import array
from numpy import float64
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal
from pandas import DataFrame

from gemseo.core.discipline import Discipline
from gemseo.discipline import AnalyticDiscipline
from gemseo.doe import CustomDOE_Settings
from gemseo.scenario import EvaluationScenario
from gemseo.scenario.adapter.evaluation import EvaluationScenarioAdapter
from gemseo.space import Catalog
from gemseo.space import DesignSpace
from gemseo.util.testing.helper import assert_exception
from tests.space.catalog._material_catalog import material_catalog

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gemseo.util.typing import StrKeyMapping


@pytest.mark.parametrize("evaluation_scenario", [1, 2], indirect=True)
def test_evaluation_scenario(evaluation_scenario) -> None:
    """Check that an evaluation scenario adapter can wrap an evaluation scenario.

    Args:
        evaluation_scenario: Fixture that returns an evaluation scenario.
    """
    adapter = EvaluationScenarioAdapter(
        evaluation_scenario, input_names=["z"], output_names=["y", "x"]
    )
    # The outputs are those of the last design point evaluated by the DOE,
    # i.e. x=1 here, and not those of an optimum.
    output_data = adapter.execute({"z": array([2.0])})
    assert allclose(output_data["x"], array([1.0]))
    assert allclose(output_data["y"], array([3.0]))


def test_evaluation_scenario_adapter_has_no_multipliers(evaluation_scenario) -> None:
    """Check that an evaluation scenario adapter cannot output multipliers.

    Args:
        evaluation_scenario: Fixture that returns an evaluation scenario.
    """
    with pytest.raises(TypeError, match="output_multipliers"):
        EvaluationScenarioAdapter(
            evaluation_scenario,
            input_names=["z"],
            output_names=["y"],
            output_multipliers=True,
        )


def test_evaluation_scenario_linearization(evaluation_scenario, snapshot) -> None:
    """Check the error raised when linearizing an evaluation scenario adapter.

    Args:
        evaluation_scenario: Fixture that returns an evaluation scenario.
        snapshot: Fixture to compare the error message with a snapshot.
    """
    adapter = EvaluationScenarioAdapter(
        evaluation_scenario, input_names=["z"], output_names=["y"]
    )
    with assert_exception(NotImplementedError, snapshot):
        adapter.linearize({"z": array([2.0])}, compute_all_jacobians=True)


class DisciplineWithStringInput(Discipline):
    """A discipline computing y=x from x and a string input."""

    default_grammar_type = Discipline.GrammarType.SIMPLE

    def __init__(self) -> None:
        super().__init__(name="d")
        self.io.input_grammar.update_from_names(["x"])
        self.io.input_grammar.update_from_types({"label": str})
        self.io.output_grammar.update_from_names(["y"])
        self.io.input_grammar.defaults["label"] = "foo"

    def _run(self, input_data: StrKeyMapping) -> StrKeyMapping | None:
        return {"y": input_data["x"]}


def test_string_input_data_history() -> None:
    """Check that the input values of a string input are recorded."""
    design_space = DesignSpace()
    design_space.add_variable("x", lower_bound=0.0, upper_bound=1.0, value=0.5)
    scenario = EvaluationScenario([DisciplineWithStringInput()], design_space)
    scenario.add_observable("y")
    scenario.set_algorithm(CustomDOE_Settings(samples=array([[0.0], [1.0]])))
    adapter = EvaluationScenarioAdapter(
        scenario, input_names=["label"], output_names=["y"], keep_databases=True
    )

    adapter.execute({"label": "bar"})

    assert adapter.input_data_history == [{"label": "bar"}]


def test_database_file_mtimes(tmp_wd) -> None:
    """Check that the modification times of the exported files are recorded."""
    design_space = DesignSpace()
    design_space.add_variable("x", lower_bound=0.0, upper_bound=1.0, value=0.5)
    scenario = EvaluationScenario([DisciplineWithStringInput()], design_space)
    scenario.add_observable("y")
    scenario.set_algorithm(CustomDOE_Settings(samples=array([[0.0], [1.0]])))
    adapter = EvaluationScenarioAdapter(
        scenario, input_names=["label"], output_names=["y"], save_databases=True
    )

    adapter.execute({"label": "bar"})
    adapter.execute({"label": "baz"})

    assert len(adapter.database_file_paths) == 2
    assert adapter.database_file_mtimes == [
        path.stat().st_mtime_ns for path in adapter.database_file_paths
    ]


class DisciplineWithMaterial(Discipline):
    """A discipline computing y=x*density from a material label and x."""

    default_grammar_type = Discipline.GrammarType.SIMPLE

    def __init__(self) -> None:
        super().__init__(name="d")
        self.io.input_grammar.update_from_names(["x"])
        self.io.input_grammar.update_from_types({"material": str})
        self.io.output_grammar.update_from_names(["y"])
        self.io.input_grammar.defaults["material"] = "steel"
        self.io.input_grammar.defaults["x"] = array([1.0])

    def _run(self, input_data: StrKeyMapping) -> StrKeyMapping | None:
        density = {"steel": 7.8, "aluminium": 2.7}[input_data["material"]]
        return {"y": density * input_data["x"]}


@pytest.mark.parametrize(
    ("method", "domain"),
    [
        ("add_categorical_variable", ("steel", "aluminium")),
        (
            "add_catalog_variable",
            DataFrame({"density": [7.8, 2.7]}, index=["steel", "aluminium"]),
        ),
    ],
)
@pytest.mark.usefixtures("custom_doe_handling_catalog_variables")
def test_set_x0_and_bounds_with_a_categorical_variable(method, domain) -> None:
    """Check that the adapter handles a categorical design variable.

    A catalog variable is a categorical variable;
    the DOE is made to handle it, as no GEMSEO driver does yet.
    """
    design_space = DesignSpace()
    getattr(design_space, method)("material", domain)
    design_space.add_real_variable("x", lower_bound=0.0, upper_bound=1.0, value=0.5)
    scenario = EvaluationScenario([DisciplineWithMaterial()], design_space)
    scenario.add_observable("y")
    scenario.set_algorithm(CustomDOE_Settings(samples=array([[0.0, 0.5], [1.0, 0.5]])))
    adapter = EvaluationScenarioAdapter(
        scenario,
        input_names=["x", "material"],
        output_names=["y"],
        set_x0_before_exec=True,
        set_bounds_before_exec=True,
    )

    adapter.execute({
        "x": array([0.25]),
        "x_lower_bnd": array([0.0]),
        "x_upper_bnd": array([0.5]),
        "material": "aluminium",
    })

    assert_allclose(design_space.get_lower_bounds(["x"]), array([0.0]))
    assert_allclose(design_space.get_upper_bounds(["x"]), array([0.5]))


def test_categorical_design_variable_as_output() -> None:
    """Check that the adapter outputs the label of a categorical design variable."""
    design_space = DesignSpace()
    design_space.add_categorical_variable("material", ("steel", "aluminium"))
    design_space.add_real_variable("x", lower_bound=0.0, upper_bound=1.0, value=0.5)
    scenario = EvaluationScenario([DisciplineWithMaterial()], design_space)
    scenario.add_observable("y")
    scenario.set_algorithm(CustomDOE_Settings(samples=array([[1.0, 0.5]])))
    adapter = EvaluationScenarioAdapter(scenario, (), ["y", "material"])

    adapter.execute()

    assert adapter.io.output_data["material"] == "aluminium"


def _create_catalog_adapter(
    young_moduli: Sequence[float] = (200.0, 70.0, 110.0),
) -> EvaluationScenarioAdapter:
    """Create an adapter with a catalog variable as input.

    Args:
        young_moduli: The Young moduli of the alternatives of the catalog.

    Returns:
        The adapter.
    """
    catalog = Catalog(
        properties={
            "young_modulus": young_moduli,
            "density": material_catalog.properties["density"],
        },
        labels=material_catalog.labels,
    )
    design_space = DesignSpace()
    design_space.add_catalog_variable("material", catalog, value=0)
    design_space.add_real_variable("x", lower_bound=0.0, upper_bound=1.0, value=0.5)
    scenario = EvaluationScenario(
        [AnalyticDiscipline({"y": "density*x"})], design_space
    )
    scenario.add_observable("y")
    scenario.set_algorithm(CustomDOE_Settings(samples=array([[1.0, 0.5]])))
    return EvaluationScenarioAdapter(
        scenario,
        ("x", "material"),
        ["y", "material", "density", "young_modulus"],
        set_x0_before_exec=True,
    )


def test_catalog_variable_input_grammar() -> None:
    """Check the input grammar of an adapter with a catalog variable as input."""
    adapter = _create_catalog_adapter()

    input_grammar = adapter.io.input_grammar
    assert set(input_grammar) == {"x", "material"}
    assert input_grammar["material"] is str
    default_label = input_grammar.defaults["material"]
    assert isinstance(default_label, str)
    assert default_label == "steel"


@pytest.mark.parametrize(
    "young_moduli",
    [
        pytest.param((200.0, 70.0, 110.0), id="float"),
        pytest.param((200, 70, 110), id="integer"),
    ],
)
@pytest.mark.usefixtures("custom_doe_handling_catalog_variables")
def test_catalog_variable_execution(young_moduli) -> None:
    """Check a catalog variable feeding the disciplines through its properties."""
    adapter = _create_catalog_adapter(young_moduli)

    output_data = adapter.execute()

    assert output_data["material"] == "aluminium"
    assert_allclose(output_data["y"], array([1.35]), rtol=1e-12)
    assert_array_equal(output_data["density"], array([2.7]))
    assert_array_equal(output_data["young_modulus"], array([70.0]))
    assert output_data["young_modulus"].dtype == float64


def test_property_of_several_catalog_variables_as_output(snapshot) -> None:
    """Check the error when an output is a property of several catalog variables."""
    design_space = DesignSpace()
    design_space.add_catalog_variable(
        "skin",
        Catalog(
            properties={"density": (7.8, 2.7), "young_modulus": (200.0, 70.0)},
            labels=("steel", "aluminium"),
        ),
    )
    design_space.add_catalog_variable(
        "spar",
        Catalog(
            properties={"density": (1.5, 1.8), "cost": (3.0, 5.0)},
            labels=("carbon", "glass"),
        ),
    )
    scenario = EvaluationScenario(
        [AnalyticDiscipline({"y": "young_modulus+cost"})], design_space
    )
    scenario.add_observable("y")

    with assert_exception(ValueError, snapshot):
        EvaluationScenarioAdapter(scenario, (), ["y", "density"])
