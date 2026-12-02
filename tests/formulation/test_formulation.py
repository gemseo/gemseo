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
#        :author: Francois Gallard
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
from __future__ import annotations

import math
from functools import partial
from typing import Final

import numpy as np
import pytest
from numpy import array
from numpy import nan
from numpy.linalg import norm
from numpy.testing import assert_array_equal

from gemseo.core.discipline import Discipline
from gemseo.core.function.array_function import ArrayFunction
from gemseo.discipline.analytic import AnalyticDiscipline
from gemseo.discipline.chain.chain import DisciplineChain
from gemseo.formulation.core.base_mdo import BaseMDOFormulation
from gemseo.formulation.core.base_settings import BaseFormulationSettings
from gemseo.formulation.disciplinary_opt import DisciplinaryOpt
from gemseo.formulation.idf import IDF
from gemseo.formulation.idf_settings import IDF_Settings
from gemseo.formulation.mdf import MDF
from gemseo.optimization.problem import OptimizationProblem
from gemseo.problem.mdo.sobieski.discipline import SobieskiMission
from gemseo.problem.mdo.sobieski.standalone.design_space import SobieskiDesignSpace
from gemseo.problem.mdo.sobieski.standalone.problem import SobieskiProblem
from gemseo.scenario.evaluation import EvaluationScenario
from gemseo.scenario.mdo import MDOScenario
from gemseo.space import Catalog
from gemseo.space.design import DesignSpace
from gemseo.util.data_conversion import concatenate_dict_of_arrays_to_array
from gemseo.util.discipline import get_all_inputs
from gemseo.util.discipline import get_sub_disciplines
from gemseo.util.testing.helper import assert_exception
from gemseo.util.testing.helper import concretize_classes
from tests.space.catalog._material_catalog import material_catalog


class NewMDOFormulationSettings(BaseFormulationSettings): ...


class NewMDOFormulation(BaseMDOFormulation):
    settings_class = NewMDOFormulationSettings

    def get_top_level_disciplines(
        self, include_sub_formulations: bool = False
    ) -> tuple[Discipline, ...]:
        return self.disciplines


class _NameFilteringFormulation(NewMDOFormulation):
    """A formulation keeping the variables named like inputs, as a plugin could."""

    def _create_multidisciplinary_process(self) -> None:
        pass

    def _update_input_space(self) -> None:
        self.input_space.filter(
            set(get_all_inputs(self.disciplines)).intersection(self.input_space)
        )


@pytest.fixture(scope="module")
def patch_mdo_formulation():
    with concretize_classes(NewMDOFormulation):
        yield


def test_cstrs(patch_mdo_formulation) -> None:
    """"""
    sm = SobieskiMission()
    ds = SobieskiDesignSpace()
    prob = OptimizationProblem(ds)
    f = DisciplinaryOpt(prob, [sm])
    prob.objective = f.create_objective(["y_4"])
    assert not prob.constraints
    constraint = f.create_constraint(["y_4"], constraint_name="toto")
    prob.add_constraint(constraint)
    assert f.problem.constraints[-1].name == "toto"


#     def test_disciplines_runinputs(self):
#         sm = SobieskiMission()
#         rid = SobieskiProblem().get_default_inputs(sm.io.input_grammar)
#         f = BaseMDOFormulation('CustomFormulation', [sm], rid, "y_4", ["x_shared"])
#         inpt = f.get_discipline_run_inputs(sm)
#         for k in sm.io.input_grammar:
#             assert(k in inpt)
#         for k in inpt:
#             assert(k in sm.io.input_grammar)
#
#         gt_rid = f.get_reference_input_data()
#         for k in rid:
#             assert k in gt_rid
#
#         self.assertRaises(Exception, BaseMDOFormulation, [], rid,
#                           "y_4", ["x_shared"])
#         self.assertRaises(Exception, BaseMDOFormulation, None, rid,
#                           "y_4", ["x_shared"])
#
#         self.assertRaises(Exception, f.get_discipline_run_inputs, None)


def test_jac_sign(patch_mdo_formulation) -> None:
    """Check the evaluation and linearization of the sinus ArrayFunction."""
    # TODO: this test should be removed as it does not check BaseMDOFormulation.
    sm = SobieskiMission()
    design_space = DesignSpace()
    design_space.add_real_variable("x_shared")
    problem = OptimizationProblem(design_space)
    f = NewMDOFormulation(problem, [sm])
    problem.objective = f.create_objective(["y_4"])

    g = ArrayFunction(
        math.sin,
        name="G",
        f_type=ArrayFunction.ConstraintType.INEQ,
        jac=math.cos,
        expr="sin(x)",
        input_names=["x", "y"],
    )
    f.problem.objective = g

    obj = f.problem.objective
    assert obj.evaluate(math.pi / 2) == pytest.approx(1.0, 1.0e-9)
    assert obj.jac(0.0) == pytest.approx(1.0, 1.0e-9)


# =========================================================================
#     def test_add_user_defined_constraint(self):
#         sm = SobieskiMission()
#         design_space = DesignSpace()
#         design_space.add_real_variable("x_shared", 1)
#
#         f = BaseMDOFormulation([sm], "y_4", design_space)
#         _, add_to = f.add_constraint(
#             'y_4', constraint_type="ineq", constraint_name="InEq")
#         assert add_to
# =========================================================================


def test_get_values_array_from_dict() -> None:
    """"""
    a = concatenate_dict_of_arrays_to_array({}, [])
    assert isinstance(a, type(np.array([])))


def test_x_mask(patch_mdo_formulation) -> None:
    """"""
    sm = SobieskiMission()
    rid = SobieskiProblem().get_default_inputs(sm.io.input_grammar)
    dvs = ["x_shared", "y_14"]

    design_space = DesignSpace()
    design_space.add_real_variable("x_shared", 4)
    design_space.add_real_variable("y_14", 4)

    problem = OptimizationProblem(design_space)
    f = NewMDOFormulation(problem, [sm])
    problem.objective = f.create_objective(["y_4"])

    x = np.concatenate([rid[n] for n in dvs])
    c = f.mask_x_swap_order(dvs, x, dvs)
    expected = np.array([
        0.05,
        4.5e04,
        1.6,
        5.5,
        55.0,
        1000.0,
        50606.9741711000024,
        7306.20262123999964,
    ])
    assert norm(c - expected) < 1e-14
    x_values_dict = f._get_dv_indices(dvs)
    assert x_values_dict == {"x_shared": (0, 4, 4), "y_14": (4, 8, 4)}

    with pytest.raises(KeyError):
        f.mask_x_swap_order([*dvs, "toto"], x)

    ff = f.mask_x_swap_order(
        ["x_shared"],
        x_vect=np.zeros(19),
        all_data_names=design_space,
    )
    assert (ff == np.zeros(4)).all()

    design_space.remove_variable("x_shared")
    design_space.add_real_variable("x_shared", 10)
    with pytest.raises(IndexError):
        f.mask_x_swap_order(dvs, x)


def test_remove_sub_scenario_dv_from_ds(patch_mdo_formulation) -> None:
    ds2 = DesignSpace()
    ds2.add_real_variable("y_14")
    ds2.add_real_variable("x")
    ds1 = DesignSpace()
    ds1.add_real_variable("x")
    sm = SobieskiMission()
    s1 = MDOScenario([sm], ds1, formulation_settings=IDF_Settings())
    s1.add_objective("y_4")
    problem = OptimizationProblem(ds2)
    f2 = NewMDOFormulation(problem, [sm, s1])
    problem.objective = f2.create_objective(["y_4"])
    assert "x" in f2.input_space
    f2._remove_sub_scenario_variables_from_space()
    assert "x" not in f2.input_space


def test_remove_unused_variable_logger(patch_mdo_formulation, caplog) -> None:
    """Check that a message is logged when an unused variable is removed.

    Args:
        caplog: Fixture to access and control log capturing.
    """
    y1 = AnalyticDiscipline({"y1": "x1+y2"})
    y2 = AnalyticDiscipline({"y2": "x2+y1"})
    y3 = AnalyticDiscipline({"toto": "x3+y1+y2"})
    design_space = DesignSpace()
    design_space.add_real_variable("x1")
    design_space.add_real_variable("x2")
    design_space.add_real_variable("y1")
    design_space.add_real_variable("toto")
    problem = OptimizationProblem(design_space)
    formulation = MDF(problem, [y1, y2, y3])
    problem.objective = formulation.create_objective(["y2"])
    formulation._remove_unused_variables()
    assert (
        "Variable toto was removed from the input space, it is not an input of "
        "any "
        "discipline." in caplog.text
    )


@pytest.mark.parametrize(
    ("recursive", "expected"), [(False, {"d1", "chain2"}), (True, {"d1", "d2", "d3"})]
)
def test_get_sub_disciplines_recursive(
    patch_mdo_formulation, recursive, expected
) -> None:
    """Test the recursive option of get_sub_disciplines.

    Args:
        recursive: Whether to list sub-disciplines recursively.
        expected: The expected disciplines.
    """
    with concretize_classes(Discipline):
        d1 = Discipline("d1")
        d2 = Discipline("d2")
        d3 = Discipline("d3")
    d1.io.output_grammar.update_from_names(["foo"])
    chain1 = DisciplineChain([d3], "chain1")
    chain2 = DisciplineChain([d2, chain1], "chain2")
    chain3 = DisciplineChain([d1, chain2], "chain3")
    design_space = DesignSpace()
    problem = OptimizationProblem(design_space)
    formulation = NewMDOFormulation(problem, [chain3])
    problem.objective = formulation.create_objective(["foo"])

    classes = [
        discipline.name
        for discipline in get_sub_disciplines(
            formulation.disciplines, recursive=recursive
        )
    ]

    assert set(classes) == expected


@pytest.mark.parametrize("recursive", [False, True])
def test_get_sub_disciplines_duplicates(recursive) -> None:
    """Check that a discipline shared by two processes is returned once.

    Args:
        recursive: Whether to list the disciplines recursively.
    """
    with concretize_classes(Discipline):
        d1 = Discipline("d1")
        d2 = Discipline("d2")

    chain1 = DisciplineChain([d1, d2], "chain1")
    chain2 = DisciplineChain([d2, d1], "chain2")

    disciplines = get_sub_disciplines([chain1, chain2], recursive=recursive)

    assert disciplines == [d1, d2]


def test_get_sub_disciplines_formulation(patch_mdo_formulation) -> None:
    """Check that a formulation is flattened into its disciplines."""
    with concretize_classes(Discipline):
        d1 = Discipline("d1")
    d1.io.output_grammar.update_from_names(["foo"])
    problem = OptimizationProblem(DesignSpace())
    formulation = NewMDOFormulation(problem, [d1])
    problem.objective = formulation.create_objective(["foo"])

    assert get_sub_disciplines([formulation]) == [d1]


def test_get_sub_disciplines_evaluation_scenario() -> None:
    """Check that an evaluation scenario is flattened into its disciplines."""
    discipline = AnalyticDiscipline({"y": "x"})
    design_space = DesignSpace()
    design_space.add_real_variable("x")
    scenario = EvaluationScenario([discipline], design_space)

    assert get_sub_disciplines([scenario]) == [discipline]


@pytest.fixture(
    params=[
        pytest.param(MDF, id="MDF"),
        pytest.param(DisciplinaryOpt, id="DisciplinaryOpt"),
        pytest.param(IDF, id="IDF"),
    ]
)
def catalog_formulation(request) -> BaseMDOFormulation:
    """A formulation whose catalog variable `material` feeds two disciplines.

    The first discipline computes `y_1 = young_modulus * x`
    and the second one `y_2 = density * x`.

    Returns:
        The formulation.
    """
    design_space = DesignSpace()
    design_space.add_catalog_variable("material", material_catalog, value="aluminium")
    design_space.add_real_variable("x", value=2.0)
    return request.param(
        OptimizationProblem(design_space),
        [
            AnalyticDiscipline({"y_1": "young_modulus*x"}, name="d1"),
            AnalyticDiscipline({"y_2": "density*x"}, name="d2"),
        ],
    )


def test_catalog_variable_in_input_space(catalog_formulation) -> None:
    """Check that a catalog variable feeding disciplines stays in the input space."""
    assert list(catalog_formulation.input_space.variables) == ["material", "x"]


def test_catalog_variable_design_variable_of_discipline(catalog_formulation) -> None:
    """Check that a catalog variable is a design variable of a discipline it feeds."""
    discipline = catalog_formulation.disciplines[0]
    assert catalog_formulation.get_x_names_of_disc(discipline) == ["material", "x"]


def test_catalog_variable_default_inputs(catalog_formulation) -> None:
    """Check that the properties of the current alternative are default inputs."""
    defaults = {
        name: value
        for discipline in catalog_formulation.get_top_level_disciplines()
        for name, value in discipline.io.input_grammar.defaults.items()
    }
    assert_array_equal(defaults["young_modulus"], array([70.0]))
    assert_array_equal(defaults["density"], array([2.7]))


_parametrize_alternatives: Final[pytest.MarkDecorator] = pytest.mark.parametrize(
    ("position", "young_modulus", "density"),
    [
        (position, *values)
        for position, values in enumerate(
            zip(*material_catalog.properties.values(), strict=True)
        )
    ],
    ids=list(material_catalog.labels),
)
"""Parametrize a test with the position and the properties of each alternative."""


@_parametrize_alternatives
def test_catalog_variable_function_values(
    catalog_formulation, position, young_modulus, density
) -> None:
    """Check that the functions read the properties of the chosen alternative."""
    function_1 = catalog_formulation.create_function(["y_1"])
    function_2 = catalog_formulation.create_function(["y_2"])
    x_vect = array([position, 2.0])
    assert_array_equal(function_1.evaluate(x_vect), array([2.0 * young_modulus]))
    assert_array_equal(function_2.evaluate(x_vect), array([2.0 * density]))


@_parametrize_alternatives
def test_catalog_variable_function_jacobians(
    catalog_formulation, position, young_modulus, density
) -> None:
    """Check that the Jacobians of the functions are null wrt a catalog variable."""
    function_1 = catalog_formulation.create_function(["y_1"])
    function_2 = catalog_formulation.create_function(["y_2"])
    x_vect = array([position, 2.0])
    assert_array_equal(function_1.jac(x_vect), array([0.0, young_modulus]))
    assert_array_equal(function_2.jac(x_vect), array([0.0, density]))


@pytest.mark.parametrize(
    ("formulation_class", "logged"),
    [
        pytest.param(MDF, True, id="MDF"),
        pytest.param(DisciplinaryOpt, False, id="DisciplinaryOpt"),
    ],
)
def test_catalog_variable_feeding_no_discipline(
    formulation_class, logged, caplog
) -> None:
    """Check that a catalog variable feeding no discipline is removed."""
    design_space = DesignSpace()
    design_space.add_catalog_variable("material", material_catalog, value="aluminium")
    design_space.add_real_variable("x")
    formulation = formulation_class(
        OptimizationProblem(design_space), [AnalyticDiscipline({"y": "x"})]
    )

    assert list(formulation.input_space.variables) == ["x"]
    assert (
        "Variable material was removed from the input space, "
        "it is not an input of any discipline." in caplog.messages
    ) is logged


_catalog_with_property_material: Final[Catalog] = Catalog(
    properties={"material": [1.0, 2.0, 3.0], "young_modulus": [200.0, 70.0, 110.0]},
    labels=("steel", "aluminium", "titanium"),
)
"""A catalog whose property `material` is named like its catalog variable."""

_catalog_with_unfed_properties: Final[Catalog] = Catalog(
    properties={
        "young_modulus": [200.0, 70.0, 110.0],
        "density": [7.8, 2.7, nan],
        "supplier": ["a", "b", "c"],
    },
    labels=("steel", "aluminium", "titanium"),
)
"""A catalog whose properties `density` and `supplier` cannot feed an input."""


@pytest.mark.parametrize(
    ("formulation_class", "catalog", "real_names", "expressions"),
    [
        pytest.param(
            MDF,
            material_catalog,
            ("x",),
            ({"density": "x+0.1*y"}, {"y": "young_modulus*density"}),
            id="property-and-output",
        ),
        pytest.param(
            IDF,
            material_catalog,
            ("x", "density"),
            ({"density": "x"}, {"y": "young_modulus*density"}),
            id="property-and-target",
        ),
        pytest.param(
            _NameFilteringFormulation,
            material_catalog,
            (),
            ({"y": "young_modulus"},),
            id="removed-variable",
        ),
        pytest.param(
            DisciplinaryOpt,
            _catalog_with_property_material,
            (),
            ({"y": "material*young_modulus"},),
            id="property-named-like-variable",
        ),
        pytest.param(
            partial(
                IDF,
                settings=IDF_Settings(
                    start_at_equilibrium=True, normalize_constraints=False
                ),
            ),
            _catalog_with_property_material,
            ("x", "y_1", "y_2"),
            (
                {"y_1": "material*young_modulus*x+0.1*y_2"},
                {"y_2": "0.5*y_1"},
            ),
            id="property-named-like-variable-at-equilibrium",
        ),
        pytest.param(
            DisciplinaryOpt,
            _catalog_with_unfed_properties,
            ("x",),
            ({"y": "density*x"},),
            id="non-finite-property",
        ),
        pytest.param(
            DisciplinaryOpt,
            _catalog_with_unfed_properties,
            (),
            ({"y": "young_modulus*supplier"},),
            id="string-property",
        ),
    ],
)
def test_catalog_variable_errors(
    formulation_class, catalog, real_names, expressions, snapshot
) -> None:
    """Check the errors raised when a catalog variable feeds disciplines ambiguously."""
    design_space = DesignSpace()
    design_space.add_catalog_variable("material", catalog, value=0)

    for name in real_names:
        design_space.add_real_variable(name, value=1.0)

    disciplines = [
        AnalyticDiscipline(expression, name=f"d{index}")
        for index, expression in enumerate(expressions)
    ]
    with assert_exception(ValueError, snapshot):
        formulation_class(OptimizationProblem(design_space), disciplines)
