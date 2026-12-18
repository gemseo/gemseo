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
#    INITIAL AUTHORS - API and implementation and/or documentation
#        :author: Francois Gallard
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from numpy import array
from numpy import isfinite
from numpy import ndarray
from numpy.testing import assert_equal

from gemseo.core.discipline import Discipline
from gemseo.core.function.array_function import ArrayFunction
from gemseo.core.function.consistency_constraint import ConsistencyConstraint
from gemseo.discipline import AnalyticDiscipline
from gemseo.doe.custom_doe.settings.custom_doe_settings import CustomDOE_Settings
from gemseo.formulation.idf import IDF
from gemseo.formulation.idf_settings import IDF_Settings
from gemseo.optimization.problem import OptimizationProblem
from gemseo.problem.mdo.sobieski.discipline import SobieskiAerodynamics
from gemseo.problem.mdo.sobieski.discipline import SobieskiMission
from gemseo.problem.mdo.sobieski.discipline import SobieskiPropulsion
from gemseo.problem.mdo.sobieski.discipline import SobieskiStructure
from gemseo.problem.mdo.sobieski.standalone.design_space import SobieskiDesignSpace
from gemseo.problem.mdo.sobieski.standalone.problem import SobieskiProblem
from gemseo.scenario.evaluation import EvaluationScenario
from gemseo.space import DesignSpace
from gemseo.space.random import RandomSpace
from gemseo.uncertainty.distribution.scipy.normal_settings import (
    SPNormalDistribution_Settings,
)
from gemseo.uncertainty.distribution.scipy.uniform_settings import (
    SPUniformDistribution_Settings,
)
from gemseo.util.derivative.check.function import FunctionJacobianChecker
from gemseo.util.testing.disciplines_creator import create_disciplines_from_desc
from gemseo.util.testing.helper import assert_exception
from tests.space.catalog._material_catalog import integer_material_catalog
from tests.space.catalog._material_catalog import material_catalog

if TYPE_CHECKING:
    from gemseo.util.typing import StrKeyMapping


def test_build_func_from_disc() -> None:
    """"""
    pb = SobieskiProblem("complex128")
    disciplines = [
        SobieskiMission("complex128"),
        SobieskiAerodynamics("complex128"),
        SobieskiPropulsion("complex128"),
        SobieskiStructure("complex128"),
    ]
    problem = OptimizationProblem(pb.design_space)
    idf = IDF(problem, disciplines)
    problem.objective = idf.create_objective(["y_4"])
    assert idf.all_couplings == idf.coupling_structure.all_couplings

    x_names = tuple(idf.problem.input_space.variables)
    x_dict = pb.get_default_inputs(x_names)
    x_vect = np.concatenate([x_dict[k] for k in x_names])

    for c_name in ["g_1", "g_2", "g_3"]:
        constraint = idf.create_constraint(
            [c_name], constraint_type=ArrayFunction.ConstraintType.INEQ
        )
        problem.add_constraint(constraint)
    opt = idf.problem
    checker = FunctionJacobianChecker(opt.objective)
    assert checker.check(
        x_vect,
        atol=1e-4,
        rtol=1e-4,
        approximation_mode="complex_step",
        step=1e-30,
    )
    for cst in opt.constraints:
        checker = FunctionJacobianChecker(cst)
        assert checker.check(
            x_vect,
            atol=1e-4,
            rtol=1e-4,
            approximation_mode="complex_step",
            step=1e-30,
        )

    for func_name in list(pb.get_default_inputs().keys()):
        if func_name.startswith("Y"):
            func = idf._build_func_from_outputs([func_name])
            checker = FunctionJacobianChecker(func)
            assert checker.check(
                x_vect,
                atol=1e-4,
                rtol=1e-4,
                approximation_mode="complex_step",
                step=1e-30,
            )

    for coupl in idf.coupling_structure.strong_couplings:
        func = ConsistencyConstraint([coupl], idf)
        checker = FunctionJacobianChecker(func)
        assert checker.check(
            x_vect,
            atol=1e-4,
            rtol=1e-4,
            approximation_mode="complex_step",
            step=1e-30,
        )


@pytest.mark.parametrize(
    ("options", "expected_feasible"),
    [
        # Without weak coupling targets
        (
            {
                "linearize": False,
                "dtype": "complex128",
                "normalize_cstr": True,
                "eq_tolerance": 1e-4,
                "ineq_tolerance": 1e-4,
                "max_iter": 50,
                "include_weak_coupling_targets": False,
            },
            True,
        ),
        (
            {
                "linearize": True,
                "dtype": "float64",
                "normalize_cstr": True,
                "eq_tolerance": 1e-3,
                "ineq_tolerance": 1e-3,
                "max_iter": 50,
                "include_weak_coupling_targets": False,
            },
            True,
        ),
        # With weak coupling targets
        (
            {
                "linearize": False,
                "dtype": "complex128",
                "normalize_cstr": True,
                "eq_tolerance": 1e-4,
                "ineq_tolerance": 1e-4,
                "n_processes": 1,
                "max_iter": 50,
            },
            True,
        ),
        (
            {
                "linearize": True,
                "dtype": "float64",
                "normalize_cstr": False,
                "n_processes": 2,
                "max_iter": 50,
            },
            True,
        ),
        (
            {
                "linearize": True,
                "dtype": "float64",
                "normalize_cstr": True,
                "n_processes": 1,
                "max_iter": 50,
            },
            True,
        ),
        (
            {
                "linearize": True,
                "dtype": "float64",
                "normalize_cstr": True,
                "n_processes": 2,
                "use_threading": True,
                "max_iter": 50,
            },
            True,
        ),
        (
            {
                "linearize": True,
                "dtype": "float64",
                "normalize_cstr": True,
                "n_processes": 2,
                "use_threading": False,
                "max_iter": 2,
            },
            False,
        ),
    ],
)
def test_idf_execution(
    options,
    expected_feasible,
    generate_idf_scenario,
    caplog,
) -> None:
    """Test the IDF formulation with an MDOScenario.

    Args:
        options: The options for the generate_idf_scenario fixture.
        expected_feasible: Whether the optimization result is expected to be feasible.
        generate_idf_scenario: Fixture that returns an MDOScenario with an IDF
            formulation with custom arguments.
        caplog: Fixture to access and control log capturing.
    """
    obj_opt, is_feasible = generate_idf_scenario(
        "SLSQP",
        **options,
    )

    if options["max_iter"] == 50:
        # IDF Scenario objective function is normalized by 0.001
        assert 3962.0 < obj_opt * 1000.0 < 3965.0

    assert is_feasible == expected_feasible

    include_weak_coupling_targets = options.get("include_weak_coupling_targets", True)
    if include_weak_coupling_targets and (n_processes := options["n_processes"]) > 1:
        assert (
            f"IDF formulation: running in parallel on {n_processes} processes."
            in caplog.text
        )


def test_fail_idf_no_coupl(generate_idf_scenario, snapshot) -> None:
    """Test an exception when the coupling variables are not in the Design Space.

    Args:
        generate_idf_scenario: Fixture that returns an MDOScenario with an IDF
            formulation with custom arguments.
    """
    with assert_exception(ValueError, snapshot):
        generate_idf_scenario(
            "SLSQP",
            linearize=False,
            dtype="float64",
            normalize_cstr=True,
            remove_coupl_from_ds=True,
        )


def test_idf_start_equilibrium() -> None:
    """Initial value of coupling variables set at equilibrium."""
    disciplines = [
        SobieskiStructure(),
        SobieskiPropulsion(),
        SobieskiAerodynamics(),
        SobieskiMission(),
    ]
    design_space = SobieskiDesignSpace()
    problem = OptimizationProblem(design_space)
    idf = IDF(problem, disciplines, IDF_Settings(start_at_equilibrium=True))
    problem.objective = idf.create_objective(["y_4"])
    coupling_names = [
        "y_12",
        "y_14",
        "y_21",
        "y_23",
        "y_24",
        "y_31",
        "y_32",
        "y_34",
    ]
    current_couplings = idf.input_space.get_current_value(as_dict=True)
    ref_couplings = SobieskiProblem().get_default_inputs_equilibrium()
    for coupling_name in coupling_names:
        residual = np.linalg.norm(
            current_couplings[coupling_name] - ref_couplings[coupling_name]
        ) / np.linalg.norm(ref_couplings[coupling_name])
        assert residual < 1e-3


def test_idf_start_at_equilibrium_with_a_catalog_variable() -> None:
    """Check that the initial MDA reads the properties of the current alternative."""
    disciplines = [
        AnalyticDiscipline({"y_1": "young_modulus*x"}),
        AnalyticDiscipline({"y_2": "density*y_1"}),
    ]
    design_space = DesignSpace()
    design_space.add_catalog_variable("material", material_catalog, value="aluminium")
    design_space.add_real_variable("x", value=2.0)
    design_space.add_real_variable("y_1", lower_bound=0.0, upper_bound=1e3, value=0.0)
    # In parallel, the top-level discipline is a chain
    # and the disciplines keep their default inputs.
    IDF(
        OptimizationProblem(design_space),
        disciplines,
        IDF_Settings(start_at_equilibrium=True, n_processes=2, use_threading=True),
    )
    assert_equal(design_space.get_current_value(as_dict=True)["y_1"], array([140.0]))


class _LabelDiscipline(Discipline):
    """A discipline computing `y_1` from the label and a property of a material."""

    def __init__(self) -> None:  # noqa: D107
        super().__init__()
        self.io.input_grammar.update_from_types({
            "material": str,
            "young_modulus": float,
        })
        self.io.output_grammar.update_from_types({"y_1": ndarray})
        self.io.input_grammar.defaults = {"material": "steel", "young_modulus": 1.0}

    def _run(self, input_data: StrKeyMapping) -> StrKeyMapping:
        is_aluminium = input_data["material"] == "aluminium"
        return {"y_1": array([input_data["young_modulus"] if is_aluminium else 0.0])}


@pytest.fixture(
    params=[
        pytest.param(material_catalog, id="float-property"),
        pytest.param(integer_material_catalog, id="integer-property"),
    ]
)
def idf_with_a_label_input(request) -> tuple[DesignSpace, _LabelDiscipline]:
    """An IDF starting at equilibrium with a discipline reading a label.

    Returns:
        The design space of the IDF and the discipline reading a label.
    """
    discipline = _LabelDiscipline()
    design_space = DesignSpace()
    design_space.add_catalog_variable("material", request.param, value="aluminium")
    design_space.add_real_variable("y_1", lower_bound=0.0, upper_bound=1e3, value=0.0)
    IDF(
        OptimizationProblem(design_space),
        [discipline, AnalyticDiscipline({"y_2": "y_1"})],
        IDF_Settings(start_at_equilibrium=True),
    )
    return design_space, discipline


def test_idf_start_at_equilibrium_with_a_label_input(idf_with_a_label_input) -> None:
    """Check that the initial MDA reads the label and the property of a material."""
    design_space, _ = idf_with_a_label_input
    assert_equal(design_space.get_current_value(as_dict=True)["y_1"], array([70.0]))


def test_idf_default_inputs_with_a_label_input(idf_with_a_label_input) -> None:
    """Check that the default input values set from the design space are valid."""
    _, discipline = idf_with_a_label_input
    input_grammar = discipline.io.input_grammar
    input_grammar.validate(input_grammar.defaults)


def test_idf_evaluation_problem() -> None:
    """Check that the consistency constraints are observables
    when IDF uses an EvaluationProblem rather than an OptimizationProblem."""
    disciplines = [
        SobieskiStructure(),
        SobieskiPropulsion(),
        SobieskiAerodynamics(),
        SobieskiMission(),
    ]
    design_space = SobieskiDesignSpace()
    scenario = EvaluationScenario(
        disciplines, design_space, formulation_settings=IDF_Settings()
    )
    names = [
        "consistency_y_12_y_14",
        "consistency_y_31_y_32_y_34",
        "consistency_y_21_y_23_y_24",
    ]
    assert scenario.formulation.problem.observables.get_names() == names
    assert scenario.formulation.problem.function_names == names


def _create_coupled_disciplines() -> list[Discipline]:
    """Create two strongly coupled disciplines.

    Returns:
        The disciplines, whose strong couplings are ``"y_1"`` and ``"y_2"``.
    """
    return create_disciplines_from_desc({
        "disc_1": (["x", "y_2"], ["y_1"]),
        "disc_2": (["y_1"], ["y_2"]),
    })


def test_idf_on_a_random_space(to_random_space) -> None:
    """Check that an IDF process samples a random space."""
    disciplines = [
        SobieskiStructure(),
        SobieskiPropulsion(),
        SobieskiAerodynamics(),
        SobieskiMission(),
    ]
    input_space = to_random_space(SobieskiDesignSpace())
    scenario = EvaluationScenario(
        disciplines, input_space, formulation_settings=IDF_Settings()
    )
    scenario.add_observable("y_4")

    assert scenario.input_space is input_space
    assert scenario.formulation.problem.observables.get_names() == [
        "consistency_y_12_y_14",
        "consistency_y_31_y_32_y_34",
        "consistency_y_21_y_23_y_24",
        "y_4",
    ]

    samples = input_space.convert_dict_to_array(input_space.reference_value)
    scenario.execute(CustomDOE_Settings(samples=samples[np.newaxis]))

    dataset = scenario.to_dataset()
    assert len(dataset) == 1
    assert isfinite(dataset.get_view(variable_names="y_4").to_numpy()).all()


def test_idf_normalization_of_an_unbounded_coupling(snapshot) -> None:
    """Check the error raised when a coupling target has a non-finite bound range."""
    input_space = RandomSpace()
    input_space.add_variable(
        "x", SPUniformDistribution_Settings(minimum=0.0, maximum=1.0)
    )
    for name in ["y_1", "y_2"]:
        input_space.add_variable(name, SPNormalDistribution_Settings())

    with assert_exception(ValueError, snapshot):
        EvaluationScenario(
            _create_coupled_disciplines(),
            input_space,
            formulation_settings=IDF_Settings(),
        )


def test_idf_start_at_equilibrium_with_a_non_design_space(snapshot) -> None:
    """Check the error raised when starting at equilibrium without a design space."""
    input_space = RandomSpace()
    for name in ["x", "y_1", "y_2"]:
        input_space.add_variable(
            name, SPUniformDistribution_Settings(minimum=0.0, maximum=1.0)
        )

    with assert_exception(ValueError, snapshot):
        EvaluationScenario(
            _create_coupled_disciplines(),
            input_space,
            formulation_settings=IDF_Settings(start_at_equilibrium=True),
        )


def test_idf_requires_an_unsolved_state_in_the_input_space(snapshot) -> None:
    """Check that an unsolved state variable is a target required by IDF."""
    discipline = AnalyticDiscipline({"w": "w", "r": "w**2 - x"})
    discipline.io.residual_to_state_variable = {"r": "w"}
    design_space = DesignSpace()
    design_space.add_variable("x", lower_bound=1.0, upper_bound=5.0, value=4.0)

    with assert_exception(ValueError, snapshot):
        EvaluationScenario(
            [discipline, AnalyticDiscipline({"f": "x**2"})],
            design_space,
            formulation_settings=IDF_Settings(include_weak_coupling_targets=False),
        )
