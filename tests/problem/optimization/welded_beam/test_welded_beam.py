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
"""Tests for the welded beam problem."""

from __future__ import annotations

import pickle
from typing import TYPE_CHECKING

import pytest
from numpy import array
from numpy.testing import assert_allclose
from numpy.testing import assert_equal

from gemseo.doe import CustomDOE_Settings
from gemseo.enum import ApproximationMode
from gemseo.enum import ConstraintType
from gemseo.formulation import DisciplinaryOpt_Settings
from gemseo.optimization import IncrementalPenaltyOptimization_Settings
from gemseo.optimization import JoinesHouckAdditivePenalty_Settings
from gemseo.optimization import SinePenaltyOptimization_Settings
from gemseo.optimization import SLSQP_Settings
from gemseo.problem.optimization.welded_beam import WeldedBeam
from gemseo.problem.optimization.welded_beam import Welding
from gemseo.problem.optimization.welded_beam import create_design_space
from gemseo.problem.optimization.welded_beam._data import catalog
from gemseo.problem.optimization.welded_beam._data import get_properties
from gemseo.scenario import EvaluationScenario
from gemseo.scenario import MDOScenario
from gemseo.util.derivative.check.discipline import DisciplineJacobianChecker
from gemseo.util.testing.helper import assert_exception

if TYPE_CHECKING:
    from gemseo.space import DesignSpace
    from gemseo.util.typing import RealArray

constraint_names = (
    "shear_stress",
    "bending_stress",
    "thickness_difference",
    "buckling",
    "deflection",
)

dimension_names = ("weld_thickness", "weld_length", "bar_height", "bar_thickness")

# The optimum of each welding, reached with steel, as (h, l, t, b) and f.
optima = {
    Welding.TWO_SIDED: ((0.25, 4.40085668, 8.25, 0.25), 2.129332),
    Welding.FOUR_SIDED: ((0.1875, 1.78210225, 8.25, 0.25), 1.955301),
}


numeric_input_names = (*dimension_names, *catalog.properties)


def create_input_data(
    h: float,
    length: float,
    t: float,
    b: float,
    material: str = "steel",
    welding: Welding = Welding.TWO_SIDED,
) -> dict[str, RealArray | str]:
    """Create input data of the welded beam.

    Args:
        h: The weld thickness.
        length: The weld length.
        t: The bar height.
        b: The bar thickness.
        material: The label of the material.
        welding: The welding of the beam to its support.

    Returns:
        The input data.
    """
    return (
        {
            name: array([value])
            for name, value in zip(dimension_names, (h, length, t, b), strict=True)
        }
        | get_properties(material)
        | {"welding": welding}
    )


def test_design_space():
    """Check the design space."""
    design_space = create_design_space()
    variables = design_space.variables
    assert {name: variable.type for name, variable in variables.items()} == {
        "material": "catalog",
        "welding": "categorical",
        "weld_thickness": "discrete",
        "weld_length": "real",
        "bar_height": "discrete",
        "bar_thickness": "discrete",
    }
    assert variables["material"].catalog is catalog
    assert variables["welding"].labels == tuple(Welding)
    for name in ("weld_thickness", "bar_thickness"):
        assert_equal(variables[name].choices, 0.0625 * array(range(1, 33)))
    assert_equal(variables["bar_height"].choices, 0.0625 * array(range(32, 321)))
    assert_equal(variables["weld_length"].lower_bound, (0.1,))
    assert_equal(variables["weld_length"].upper_bound, (10.0,))
    current_value = design_space.get_current_value(as_dict=True)
    expected_value = {
        "material": array([0]),
        "welding": array([0]),
        "weld_thickness": array([0.5]),
        "weld_length": array([5.0]),
        "bar_height": array([10.0]),
        "bar_thickness": array([0.5]),
    }
    assert current_value.keys() == expected_value.keys()
    for name, value in expected_value.items():
        assert_equal(current_value[name], value)


@pytest.mark.parametrize(
    ("welding", "dimensions", "expected"),
    [
        pytest.param(
            Welding.TWO_SIDED,
            optima[Welding.TWO_SIDED][0],
            (optima[Welding.TWO_SIDED][1], 0.0, -0.012672, 0.0, -0.067008, -0.937449),
            id="two-sided",
        ),
        pytest.param(
            Welding.FOUR_SIDED,
            optima[Welding.FOUR_SIDED][0],
            (
                optima[Welding.FOUR_SIDED][1],
                0.0,
                -0.012672,
                -0.0625,
                -0.067008,
                -0.937449,
            ),
            id="four-sided",
        ),
        pytest.param(
            Welding.FOUR_SIDED,
            (0.3, 9.0, 3.0, 1.2),
            (5.175756, -0.490301, 0.555556, -0.9, -50.202181, -0.728988),
            id="four-sided-l>t",
        ),
    ],
)
def test_execute(welding, dimensions, expected):
    """Check the outputs at the optimum of each welding and with a long weld."""
    output_data = WeldedBeam().execute(create_input_data(*dimensions, welding=welding))
    assert_allclose(
        [output_data[name][0] for name in ("cost", *constraint_names)],
        expected,
        atol=1e-6,
    )


def test_invalid_welding(snapshot):
    """Check that an invalid welding raises an error."""
    with assert_exception(ValueError, snapshot):
        WeldedBeam().execute({"welding": "four-sided"})


@pytest.mark.parametrize("welding", tuple(Welding))
@pytest.mark.parametrize(
    "input_data",
    [
        pytest.param({}, id="l<t"),
        pytest.param(create_input_data(0.3, 3.0, 3.0, 1.2, "cast_iron"), id="l=t"),
        pytest.param(create_input_data(0.3, 9.0, 3.0, 1.2, "cast_iron"), id="l>t"),
    ],
)
def test_jacobian(welding, input_data):
    """Check the analytic Jacobian, with a weld length below, at and above the height.

    At the tie, the complex step does not change the real part of the radii,
    so it differentiates the expressions for a weld length smaller than the height,
    as the analytic Jacobian does.
    """
    assert DisciplineJacobianChecker(WeldedBeam()).check(
        input_data | {"welding": welding},
        inputs=numeric_input_names,
        approximation_mode=ApproximationMode.COMPLEX_STEP,
        step=1e-30,
    )


@pytest.mark.parametrize("welding", tuple(Welding))
def test_pickle(welding):
    """Check that a pickled welded beam computes the same outputs and Jacobian."""
    discipline = WeldedBeam()
    unpickled_discipline = pickle.loads(pickle.dumps(discipline))
    input_data = create_input_data(0.3, 9.0, 3.0, 1.2, "cast_iron", welding)
    for disc in (discipline, unpickled_discipline):
        disc.execute(input_data)
        disc.linearize(input_data, compute_all_jacobians=True)

    assert_equal(
        dict(unpickled_discipline.io.output_data), dict(discipline.io.output_data)
    )
    assert_equal(unpickled_discipline.jac, discipline.jac)


def test_doe_on_the_catalog_variable():
    """Check that a DOE explores the materials and weldings of the design space.

    The discipline is fed with the properties of the material of each sample
    and the database holds the labels of the materials.
    """
    labels = catalog.labels
    weldings = tuple(Welding)
    dimensions = (
        (0.5, 5.0, 10.0, 0.5),
        (0.3125, 9.0, 3.0, 1.1875),
        (0.25, 4.4, 8.25, 0.25),
    )
    samples = array([
        [
            position,
            position % len(weldings),
            *dimensions[position % len(dimensions)],
        ]
        for position in range(len(labels))
    ])
    scenario = EvaluationScenario(
        [WeldedBeam()],
        create_design_space(),
        formulation_settings=DisciplinaryOpt_Settings(),
    )
    output_names = ("cost", *constraint_names)
    for name in output_names:
        scenario.add_observable(name)

    scenario.execute(CustomDOE_Settings(samples=samples))

    dataset = scenario.to_dataset()
    materials = dataset.get_view(variable_names="material").to_numpy().ravel()
    assert materials.tolist() == list(labels)
    discipline = WeldedBeam()
    for position, label in enumerate(labels):
        expected = discipline.execute(
            create_input_data(
                *dimensions[position % len(dimensions)],
                label,
                weldings[position % len(weldings)],
            )
        )
        for name in output_names:
            assert_allclose(
                dataset.get_view(variable_names=name).to_numpy()[position],
                expected[name],
                rtol=1e-6,
            )


def create_scenario(discipline: WeldedBeam, design_space: DesignSpace) -> MDOScenario:
    """Create a scenario minimizing the cost of the welded beam.

    Args:
        discipline: The welded beam.
        design_space: The design space.

    Returns:
        The scenario.
    """
    scenario = MDOScenario(
        [discipline], design_space, formulation_settings=DisciplinaryOpt_Settings()
    )
    scenario.add_objective("cost")
    for name in constraint_names:
        scenario.add_constraint(name, ConstraintType.INEQ)

    return scenario


@pytest.mark.parametrize("welding", tuple(Welding))
def test_optimum(welding):
    """Check the optimum of each welding.

    Only the weld length is optimized.
    The material is steel
    and the other dimensions are set to their optimal values.
    """
    (h, length, t, b), cost = optima[welding]
    discipline = WeldedBeam()
    discipline.io.input_grammar.defaults.update(
        create_input_data(h, length, t, b, welding=welding)
    )
    design_space = create_design_space().filter("weld_length")
    scenario = create_scenario(discipline, design_space)
    scenario.execute(SLSQP_Settings(max_iter=100))
    result = scenario.optimization_result
    assert result.f_opt == pytest.approx(cost, rel=1e-6)
    assert_allclose(result.x_opt, (length,), rtol=1e-6)


def test_relaxation():
    """Check that the driver can relax the discrete dimensions.

    The material is steel and the four dimensions are optimized
    as continuous variables.
    The result is feasible, no worse than the discrete optimum
    and equal to the continuous optimum.
    """
    design_space = create_design_space().filter(dimension_names)
    scenario = create_scenario(WeldedBeam(), design_space)
    scenario.execute(SLSQP_Settings(max_iter=200, relax_discrete_variables=True))
    result = scenario.optimization_result
    assert result.is_feasible
    assert result.f_opt <= optima[Welding.TWO_SIDED][1]
    assert result.f_opt == pytest.approx(2.101324, rel=1e-5)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("settings", "bar_height", "cost"),
    [
        pytest.param(
            SinePenaltyOptimization_Settings(
                strategy_settings=JoinesHouckAdditivePenalty_Settings(
                    C=0.5, alpha=2.0, tolerance=1e-6
                ),
                variable_strategy_settings={
                    "bar_height": JoinesHouckAdditivePenalty_Settings(
                        C=0.05, alpha=2.0, tolerance=1e-6
                    )
                },
                max_iter=60,
                sub_algorithm_settings=SLSQP_Settings(max_iter=200, log_problem=False),
                reoptimize_continuous_variables=True,
            ),
            8.25,
            optima[Welding.TWO_SIDED][1],
            id="sine",
        ),
        pytest.param(
            IncrementalPenaltyOptimization_Settings(
                strategy_settings=JoinesHouckAdditivePenalty_Settings(tolerance=1e-6),
                max_iter=10,
                xtol_abs=None,
                sub_algorithm_settings=SLSQP_Settings(max_iter=200, log_problem=False),
            ),
            8.3125,
            2.161438,
            id="incremental",
        ),
    ],
)
def test_penalty_drivers(settings, bar_height, cost):
    """Check the solutions of the penalty drivers quoted by their tutorial.

    The settings are the ones of the tutorial
    solving the welded beam with continuation methods:
    `SinePenaltyOptimization` reaches the optimum
    whereas `IncrementalPenaltyOptimization` stops at a larger bar height.
    """
    design_space = create_design_space().filter(dimension_names)
    scenario = create_scenario(WeldedBeam(), design_space)
    scenario.execute(settings)
    result = scenario.optimization_result
    x_opt = result.x_opt_as_dict
    assert_equal(
        [x_opt[name][0] for name in ("weld_thickness", "bar_height", "bar_thickness")],
        [0.25, bar_height, 0.25],
    )
    # The weld length of IncrementalPenaltyOptimization comes from a sub-problem
    # solved within the tolerance of SLSQP,
    # so its cost changes with the platform by about 1e-5.
    assert result.f_opt == pytest.approx(cost, rel=1e-4)


def test_categorical_welding():
    """Check that a DOE can sample the categorical variable welding.

    The discipline receives the label of the welding.
    """
    design_space = create_design_space().filter("welding")
    scenario = EvaluationScenario([WeldedBeam()], design_space)
    scenario.add_observable("cost")
    scenario.execute(CustomDOE_Settings(samples=array([[0.0], [1.0]])))
    costs = scenario.formulation.problem.database.get_function_history("cost")
    expected_costs = [
        WeldedBeam().execute({"welding": welding})["cost"][0] for welding in Welding
    ]
    assert_equal(costs.ravel(), expected_costs)
