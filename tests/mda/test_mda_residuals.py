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
# Copyright 2022 IRT Saint Exupéry, https://www.irt-saintexupery.com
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

import logging
from typing import TYPE_CHECKING

import pytest
from numpy import array
from numpy.testing import assert_allclose

from gemseo import create_discipline
from gemseo import create_mda
from gemseo.core.coupling_structure import CouplingStructure
from gemseo.discipline import AnalyticDiscipline
from gemseo.mda import MDAChain
from gemseo.mda import MDAChain_Settings
from gemseo.mda import MDANewtonRaphson
from gemseo.mda import MDANewtonRaphson_Settings
from gemseo.mda.jacobian_assembly import JacobianAssembly
from gemseo.util.derivative.check.mda import MDAJacobianChecker

if TYPE_CHECKING:
    from numpy import ndarray

    from gemseo.core.discipline import Discipline


parametrize_mode = pytest.mark.parametrize(
    "mode",
    [
        JacobianAssembly.MDADerivationMode.ADJOINT,
        JacobianAssembly.MDADerivationMode.DIRECT,
    ],
)


def disc_1_expr(
    w1: float = 0.0, y2: float = 2.0, x: float = 3.0
) -> tuple[float, float, float]:
    """A linear function with residuals. First toy discipline.

    Args:
        w1: The initial state value.
        y2: The input coupling value.
        x: The design variables.

    Returns:
        The couplings1, state1 and residuals1
    """
    w1 = (3 * x - y2) / 7.0
    y1 = 5 * w1 + x + 3 * y2
    r1 = y2 - 3 * x + 7 * w1
    return y1, w1, r1


def disc_1_expr_jac(w1: float = 0.0, y2: float = 2.0, x: float = 3.0) -> ndarray:
    """The Jacobian of linear function with residuals. First toy discipline.

    Args:
        w1: The initial state value.
        y2: The input coupling value.
        x: The design variables.

    Returns:
        The couplings1, state1 and residuals1 Jacobian.
    """
    d_y_w_r_d_w_y_x = array([
        [5.0, 3.0, 1.0],
        [0.0, -1.0 / 7, 3.0 / 7],
        [7, 1, -3],
    ])
    return d_y_w_r_d_w_y_x  # noqa: RET504


def disc_2_expr(
    w2: float = 3.0, y1: float = 1.0, x: float = 2.0
) -> tuple[float, float, float]:
    """A linear function with residuals. Second toy discipline.

    Args:
        w2: The initial state value.
        y1: The input coupling value.
        x: The design variables.

    Returns:
        The couplings2, state2 and radius2
    """
    w2 = (2 * x - y1) / 5.0
    y2 = 13 * w2 + x + 2 * y1

    r2 = y1 - 2 * x + 5 * w2
    return y2, w2, r2


def disc_2_expr_jac(w2: float = 3.0, y1: float = 1.0, x: float = 2.0) -> ndarray:
    """The Jacobian of linear function with residuals. Second toy discipline.

    Args:
        w2: The initial state value.
        y1: The input coupling value.
        x: The design variables.

    Returns:
        The couplings2, state2 and residuals2 Jacobian.
    """
    d_y_w_r_d_w_y_x = array([
        [13.0, 2.0, 1.0],
        [0.0, -1.0 / 5.0, 2 / 5],
        [5, 1, -2],
    ])
    return d_y_w_r_d_w_y_x  # noqa: RET504


def disc_3_expr(
    y1: float = 1.0, y2: float = 2.0, x: float = 2.0, w1: float = 1.0
) -> float:
    """A linear objective function. Third toy discipline.

    Args:
        y1: The first input coupling value.
        y2: The second input coupling value.
        x: The design variables.
        w1: The state value of the first discipline.

    Returns:
        The objective function.
    """
    obj = y1 + 2 * y2 + 11 * x + 3 * w1
    return obj  # noqa: RET504


def disc_3_expr_jac(
    y1: float = 1.0, y2: float = 2.0, x: float = 2.0, w1: float = 1.0
) -> ndarray:
    """A linear objective function. Third toy discipline.

    Args:
        y1: The first input coupling value.
        y2: The second input coupling value.
        x: The design variables.
        w1: The state value of the first discipline.

    Returns:
        The objective function Jacobian.
    """
    d_obj_d_y1_y2_x_w1 = array([[1.0, 2.0, 11.0, 3.0]])
    return d_obj_d_y1_y2_x_w1  # noqa: RET504


@pytest.fixture
def res_disciplines() -> list[Discipline]:
    """Create the three disciplines required to make a MDA with residual variables.

    Returns:
        The disciplines instances.
    """
    d1 = create_discipline(
        "AutoPyDiscipline", py_func=disc_1_expr, py_jac=disc_1_expr_jac
    )
    d1.io.residual_to_state_variable = {"r1": "w1"}
    d1.io.state_equations_are_solved = True
    d2 = create_discipline(
        "AutoPyDiscipline", py_func=disc_2_expr, py_jac=disc_2_expr_jac
    )
    d2.io.residual_to_state_variable = {"r2": "w2"}
    d2.io.state_equations_are_solved = True
    d3 = create_discipline(
        "AutoPyDiscipline", py_func=disc_3_expr, py_jac=disc_3_expr_jac
    )

    return [d1, d2, d3]


def test_residuals_mda(res_disciplines) -> None:
    """Test MDA execution with residuals variables in disciplines."""
    coupling_structure = CouplingStructure(res_disciplines)
    for disc in res_disciplines:
        assert not coupling_structure.is_self_coupled(disc)
    mda = create_mda("MDAChain", disciplines=res_disciplines)
    out = mda.execute()
    assert out["r1"] < 1e-13
    assert out["r2"] < 1e-13

    for disc in res_disciplines:
        disc.linearize(compute_all_jacobians=True)

    assembly = JacobianAssembly(CouplingStructure(res_disciplines))
    assembly.compute_sizes(
        ["obj"],
        variables=["x"],
        couplings=["y1", "y2", "w1", "w2"],
        residual_variables={"r1": "w1", "r2": "w2"},
    )
    for var in ["y1", "y2", "w1", "w2", "obj", "x", "r1", "r2"]:
        assert assembly.sizes[var] == 1


@parametrize_mode
@pytest.mark.parametrize(
    "matrix_type",
    JacobianAssembly.JacobianType,
)
def test_adjoint(res_disciplines, mode, matrix_type) -> None:
    """Test the coupled adjoint with residual variables in disciplines."""
    mda = create_mda("MDAChain", disciplines=res_disciplines)
    mda.linearization_mode = mode
    mda.matrix_type = matrix_type
    assert MDAJacobianChecker(mda).check(inputs=["x"], outputs=["obj"])


@pytest.fixture
def unsolved_state_discipline() -> AnalyticDiscipline:
    """Create a discipline that does not solve its state equation ``w**2 = x``.

    Returns:
        The discipline echoing its state guess, whose residual an MDA drives to zero.
    """
    discipline = AnalyticDiscipline({"w": "w", "r": "w**2 - x"})
    discipline.default_input_data.update({"w": array([1.0]), "x": array([4.0])})
    discipline.io.residual_to_state_variable = {"r": "w"}
    return discipline


@pytest.mark.parametrize(
    ("state_equations_are_solved", "expected"),
    [(False, True), (True, False)],
    ids=["unsolved", "solved"],
)
def test_is_self_coupled_with_a_state(
    unsolved_state_discipline, state_equations_are_solved, expected
) -> None:
    """Check that only an unsolved state variable is a self-coupling."""
    unsolved_state_discipline.io.state_equations_are_solved = state_equations_are_solved

    assert CouplingStructure.is_self_coupled(unsolved_state_discipline) is expected


@pytest.fixture
def newton_mda(unsolved_state_discipline) -> MDANewtonRaphson:
    """Create a Newton MDA over the discipline not solving its state equation.

    Returns:
        The MDA.
    """
    return MDANewtonRaphson(
        [unsolved_state_discipline], MDANewtonRaphson_Settings(tolerance=1e-13)
    )


@pytest.fixture
def chain_through_a_state(unsolved_state_discipline) -> MDAChain:
    """Create an MDA chain over a state and a function of this state.

    Returns:
        The MDA.
    """
    state_user = AnalyticDiscipline({"obj_w": "3*w + 5*x"})
    state_user.default_input_data["x"] = array([4.0])
    return MDAChain(
        [unsolved_state_discipline, state_user],
        MDAChain_Settings(
            inner_mda_settings=MDANewtonRaphson_Settings(), tolerance=1e-13
        ),
    )


@pytest.mark.parametrize(
    ("mda_name", "output_name", "expected"),
    [("newton_mda", "r", 0.0), ("chain_through_a_state", "obj_w", 26.0)],
    ids=["newton", "chain"],
)
def test_mda_solves_an_unsolved_state(request, mda_name, output_name, expected) -> None:
    """Check that an MDA solves an unsolved state and evaluates an output of it.

    The state equation ``w**2 = x`` gives ``w = 2`` at ``x = 4``,
    so that the residual ``r`` is zero and ``obj_w = 3*w + 5*x = 26``.
    """
    mda = request.getfixturevalue(mda_name)

    out = mda.execute()

    assert_allclose(out["w"], array([2.0]), rtol=0.0, atol=1e-12)
    assert_allclose(out[output_name], array([expected]), rtol=0.0, atol=1e-11)


@parametrize_mode
@pytest.mark.parametrize(
    ("mda_name", "output_name", "expected"),
    [("newton_mda", "w", 0.25), ("chain_through_a_state", "obj_w", 5.75)],
    ids=["newton", "chain"],
)
def test_mda_differentiates_an_unsolved_state(
    request, mda_name, output_name, expected, mode
) -> None:
    """Check that an MDA differentiates an output depending on an unsolved state.

    The state ``w = sqrt(x)`` gives ``dw/dx = 1 / (2 sqrt(x)) = 0.25``
    and ``d obj_w / dx = 3 dw/dx + 5 = 5.75`` at ``x = 4``.
    """
    mda = request.getfixturevalue(mda_name)
    mda.linearization_mode = mode
    mda.add_differentiated_inputs(["x"])
    mda.add_differentiated_outputs([output_name])

    jac = mda.linearize()

    assert_allclose(jac[output_name]["x"], array([[expected]]), rtol=0.0, atol=1e-10)
    assert MDAJacobianChecker(mda).check(inputs=["x"], outputs=[output_name])


def test_no_self_coupling_warning_for_an_unsolved_state(
    unsolved_state_discipline, caplog
) -> None:
    """Check that an unsolved state variable triggers no self-coupling warning."""
    coupled = AnalyticDiscipline({"x": "0.5*w + 3"})

    MDANewtonRaphson([unsolved_state_discipline, coupled])

    messages = ("Self coupling variables", "contain self-couplings")
    assert not [
        message
        for _, level, message in caplog.record_tuples
        if level == logging.WARNING and any(text in message for text in messages)
    ]
