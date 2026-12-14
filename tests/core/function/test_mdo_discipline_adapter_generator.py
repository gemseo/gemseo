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

from typing import TYPE_CHECKING
from typing import Final

import numpy as np
import pytest
from numpy import array
from numpy import ones
from numpy.testing import assert_equal

from gemseo.core.function.discipline_adapter_generator import DisciplineAdapterGenerator
from gemseo.core.function.function_from_discipline import FunctionFromDiscipline
from gemseo.discipline.analytic import AnalyticDiscipline
from gemseo.discipline.auto_py import AutoPyDiscipline
from gemseo.formulation.disciplinary_opt import DisciplinaryOpt
from gemseo.optimization.problem import OptimizationProblem
from gemseo.problem.mdo.sobieski.discipline import SobieskiMission
from gemseo.space import Catalog
from gemseo.space.design import DesignSpace
from gemseo.space.variable import CatalogVariable
from gemseo.util.data_conversion import concatenate_dict_of_arrays_to_array
from gemseo.util.derivative.check.function import FunctionJacobianChecker
from gemseo.util.testing.helper import assert_exception

if TYPE_CHECKING:
    from collections.abc import Iterable


def test_get_values_array_from_dict() -> None:
    """"""
    x = np.zeros(2)
    data_dict = {"x": x}
    out_x = concatenate_dict_of_arrays_to_array(data_dict, ["x"])
    assert (out_x == x).all()
    out_x = concatenate_dict_of_arrays_to_array(data_dict, [])
    assert out_x.size == 0


def test_get_function(snapshot) -> None:
    """"""
    sr = SobieskiMission()
    gen = DisciplineAdapterGenerator(sr)
    gen.get_function(None, None)
    args = [["x_shared"], ["y_4"]]
    gen.get_function(*args)
    args = [["toto"], ["y_4"]]
    with assert_exception(ValueError, snapshot):
        gen.get_function(*args)
    args = [["x_shared"], ["toto"]]
    with assert_exception(ValueError, snapshot):
        gen.get_function(*args)


def test_instanciation() -> None:
    """"""
    DisciplineAdapterGenerator(None)


def test_range_discipline() -> None:
    """"""
    sr = SobieskiMission()
    gen = DisciplineAdapterGenerator(sr)
    range_f_z = gen.get_function(["x_shared"], ["y_4"])
    x_shared = sr.io.input_grammar.defaults["x_shared"]
    range_ = range_f_z.evaluate(x_shared).real
    range_f_z2 = gen.get_function(["x_shared"], ["y_4"])
    range2 = range_f_z2.evaluate(x_shared).real

    assert range_ == range2


def test_grad_ko() -> None:
    """"""
    sr = SobieskiMission()
    gen = DisciplineAdapterGenerator(sr)
    range_f_z = gen.get_function(["x_shared"], ["y_4"])
    x_shared = sr.io.input_grammar.defaults["x_shared"]
    checker = FunctionJacobianChecker(range_f_z)
    assert checker.check(x_shared, atol=1e-4, rtol=1e-4, step=1e-5)
    assert not checker.check(x_shared, atol=1e-20, rtol=1e-20, step=1e-5)


def test_wrong_default_inputs() -> None:
    sr = SobieskiMission()
    sr.io.input_grammar.defaults = {"y_34": array([1])}
    gen = DisciplineAdapterGenerator(sr)
    range_f_z = gen.get_function(["x_shared"], ["y_4"])
    with pytest.raises(ValueError):
        range_f_z.evaluate(array([1.0]))


def test_wrong_jac() -> None:
    class SM(SobieskiMission):
        def _compute_jacobian(
            self, input_names: Iterable[str] = (), output_names: Iterable[str] = ()
        ) -> None:
            super()._compute_jacobian(input_names, output_names)
            self.jac["y_4"]["x_shared"] = self.jac["y_4"]["x_shared"][:, :1]

    sr = SM()
    gen = DisciplineAdapterGenerator(sr)
    range_f_z = gen.get_function(["x_shared"], ["y_4"])
    with pytest.raises(ValueError):
        range_f_z.jac(sr.io.input_grammar.defaults["x_shared"])


def test_wrong_jac2() -> None:
    class SM(SobieskiMission):
        def _compute_jacobian(
            self,
            input_names: Iterable[str] = (),
            output_names: Iterable[str] = (),
        ) -> None:
            super()._compute_jacobian(input_names, output_names)
            self.jac["y_4"]["x_shared"] = ones((1, 20))

    sr = SM()
    gen = DisciplineAdapterGenerator(sr)
    range_f_z = gen.get_function(["x_shared"], ["y_4"])
    with pytest.raises(ValueError):
        range_f_z.jac(sr.io.input_grammar.defaults["x_shared"])


@pytest.mark.parametrize(
    ("input_names", "expected_output_value"),
    [
        ((), array(8)),
        (["a", "b"], array(8)),
        (["a"], array(2)),
        (["b"], array(6)),
    ],
)
def test_function_from_discipline_input_names(input_names, expected_output_value):
    """Check the input_names argument of FunctionFromDiscipline."""
    discipline = AnalyticDiscipline({"y": "2*a+3*b"})
    design_space = DesignSpace()
    design_space.add_real_variable("a")
    design_space.add_real_variable("b")
    evaluation_problem = OptimizationProblem(design_space)
    formulation = DisciplinaryOpt(evaluation_problem, [discipline])
    evaluation_problem.objective = formulation.create_objective(["y"])
    function = FunctionFromDiscipline(["y"], formulation, input_names=input_names)
    assert_equal(function.evaluate(array([1, 2])), expected_output_value)


def _create_catalog_generator(*property_names: str) -> DisciplineAdapterGenerator:
    """Create a generator for a discipline of a property of a catalog.

    Args:
        *property_names: The names of the properties of the catalog.

    Returns:
        The generator of the functions of the discipline.
    """
    catalog = Catalog(properties={name: [200.0, 70.0] for name in property_names})
    return DisciplineAdapterGenerator(
        AnalyticDiscipline({"y": "young_modulus*x"}),
        name_to_categorical_variable={"material": CatalogVariable(catalog=catalog)},
    )


def test_get_function_of_catalog_input() -> None:
    """Check that a catalog input feeding a discipline is not differentiated."""
    generator = _create_catalog_generator("young_modulus", "density")
    function = generator.get_function(["material", "x"], ["y"])
    assert function.differentiated_input_names_substitute == ["x"]
    assert generator.discipline._differentiated_input_names == ["x"]


@pytest.mark.parametrize(
    ("property_name", "input_name"),
    [
        pytest.param("young_modulus", "toto", id="unknown-name"),
        pytest.param("density", "material", id="catalog-feeding-nothing"),
    ],
)
def test_get_function_of_wrong_catalog_input(
    property_name, input_name, snapshot
) -> None:
    """Check that an input name must be a discipline input or a feeding catalog."""
    generator = _create_catalog_generator(property_name)
    with assert_exception(ValueError, snapshot):
        generator.get_function([input_name, "x"], ["y"])


_young_modulus_catalog: Final[Catalog] = Catalog(
    properties={"young_modulus": [200.0, 70.0]}
)
"""A catalog feeding the disciplines."""


@pytest.mark.parametrize(
    ("input_names", "differentiated_input_names", "expected", "expected_discipline"),
    [
        pytest.param(
            ["material_weights", "x"],
            (),
            ["material_weights", "x"],
            ["x", "young_modulus"],
            id="default",
        ),
        pytest.param(
            ["material_weights", "x"],
            ["material_weights"],
            ["material_weights"],
            ["young_modulus"],
            id="weights",
        ),
        pytest.param(["x"], (), ["x"], ["x"], id="no-weights-input"),
    ],
)
def test_get_function_of_weights_input(
    input_names, differentiated_input_names, expected, expected_discipline
) -> None:
    """Check that the discipline is differentiated with respect to the properties."""
    generator = DisciplineAdapterGenerator(
        AnalyticDiscipline({"y": "young_modulus*x"}),
        name_to_weighted_catalog={"material_weights": _young_modulus_catalog},
    )
    function = generator.get_function(
        input_names,
        ["y"],
        differentiated_input_names_substitute=differentiated_input_names,
    )
    assert function.differentiated_input_names_substitute == expected
    assert sorted(generator.discipline._differentiated_input_names) == (
        expected_discipline
    )


def _compute_y(young_modulus: float = 200.0, x: float = 1.0, n: int = 1) -> float:
    """Compute an output from a continuous property and a discrete one.

    Args:
        young_modulus: The continuous property.
        x: The design variable.
        n: The discrete property.

    Returns:
        The output.
    """
    y = young_modulus * x * n
    return y  # noqa: RET504


@pytest.mark.parametrize(
    ("input_names", "name_to_weighted_catalog", "name_to_categorical_variable"),
    [
        pytest.param(["x"], {"x": _young_modulus_catalog}, {}, id="discipline-input"),
        pytest.param(
            ["material_weights"],
            {"material_weights": Catalog(properties={"density": [7.8, 2.7]})},
            {},
            id="feeding-nothing",
        ),
        pytest.param(
            ["material_weights"],
            {"material_weights": Catalog(properties={"n": [1, 2]})},
            {},
            id="not-continuous",
        ),
        pytest.param(
            ["material_weights", "young_modulus"],
            {"material_weights": _young_modulus_catalog},
            {},
            id="fed-by-input",
        ),
        pytest.param(
            ["material_weights", "material"],
            {"material_weights": _young_modulus_catalog},
            {"material": CatalogVariable(catalog=_young_modulus_catalog)},
            id="fed-by-position",
        ),
        pytest.param(
            ["material_weights", "other_weights"],
            {
                "material_weights": _young_modulus_catalog,
                "other_weights": _young_modulus_catalog,
            },
            {},
            id="fed-by-weights",
        ),
        pytest.param(
            ["material_weights"],
            {"material_weights": _young_modulus_catalog},
            {"material_weights": CatalogVariable(catalog=_young_modulus_catalog)},
            id="also-categorical",
        ),
    ],
)
def test_get_function_of_wrong_weights_input(
    input_names, name_to_weighted_catalog, name_to_categorical_variable, snapshot
) -> None:
    """Check that a weights input must feed continuous inputs no other input feeds."""
    generator = DisciplineAdapterGenerator(
        AutoPyDiscipline(_compute_y),
        name_to_categorical_variable=name_to_categorical_variable,
        name_to_weighted_catalog=name_to_weighted_catalog,
    )
    with assert_exception(ValueError, snapshot):
        generator.get_function(input_names, ["y"])
