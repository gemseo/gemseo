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

"""Tests for the walk through the functions a function is built from."""

from __future__ import annotations

import operator
from copy import deepcopy
from pickle import dumps
from pickle import loads

import pytest
from numpy import array

from gemseo.core.function._tree import _get_leaves
from gemseo.core.function._tree import _get_nodes
from gemseo.core.function.array_function import ArrayFunction
from gemseo.core.function.concatenate import Concatenate
from gemseo.core.function.consistency_constraint import ConsistencyConstraint
from gemseo.core.function.function_from_discipline import FunctionFromDiscipline
from gemseo.discipline.analytic import AnalyticDiscipline
from gemseo.formulation.idf import IDF
from gemseo.optimization.problem import OptimizationProblem
from gemseo.space.design import DesignSpace


def _identity(x):
    return x


class _Leaf(ArrayFunction):
    """A function that is not built from other functions."""

    _operands = ()

    def __init__(self, name: str) -> None:
        super().__init__(_identity, name, dim=1)


@pytest.fixture
def f() -> ArrayFunction:
    """A leaf."""
    return _Leaf("f")


@pytest.fixture
def g() -> ArrayFunction:
    """A leaf."""
    return _Leaf("g")


@pytest.fixture
def unknown() -> ArrayFunction:
    """A function whose structure is unknown."""
    return ArrayFunction(_identity, "unknown", dim=1)


@pytest.fixture(scope="module")
def idf() -> IDF:
    """An IDF formulation of two coupled disciplines."""
    design_space = DesignSpace()
    for name in ("x", "y1", "y2"):
        design_space.add_variable(name, lower_bound=0.0, upper_bound=1.0, value=0.5)
    problem = OptimizationProblem(design_space)
    formulation = IDF(
        problem,
        [
            AnalyticDiscipline({"y1": "x+y2"}, name="d1"),
            AnalyticDiscipline({"y2": "0.5*y1"}, name="d2"),
        ],
    )
    problem.objective = formulation.create_objective(["y1"])
    return formulation


@pytest.mark.parametrize(
    ("build", "expected"),
    [
        pytest.param(lambda f, g: -f, ("f",), id="neg"),
        pytest.param(operator.add, ("f", "g"), id="add-function"),
        pytest.param(lambda f, g: f + 1.0, ("f",), id="add-number"),
        pytest.param(operator.sub, ("f", "g"), id="sub-function"),
        pytest.param(lambda f, g: f - 1.0, ("f",), id="sub-number"),
        pytest.param(operator.mul, ("f", "g"), id="mul-function"),
        pytest.param(lambda f, g: f * 2.0, ("f",), id="mul-number"),
        pytest.param(lambda f, g: f * array([2.0]), ("f",), id="mul-array"),
        pytest.param(operator.truediv, ("f", "g"), id="div-function"),
        pytest.param(lambda f, g: f / 2.0, ("f",), id="div-number"),
        pytest.param(lambda f, g: f.offset(1.0), ("f",), id="offset"),
        pytest.param(lambda f, g: Concatenate([g, f]), ("g", "f"), id="concatenate"),
        pytest.param(
            lambda f, g: Concatenate(function for function in (g, f)),
            ("g", "f"),
            id="concatenate-generator",
        ),
        pytest.param(lambda f, g: f, (), id="leaf"),
    ],
)
def test_operands(f, g, build, expected) -> None:
    """Check the operands of the functions."""
    operands = build(f, g)._operands
    assert isinstance(operands, tuple)
    assert len(operands) == len(expected)
    assert all(
        operand is {"f": f, "g": g}[name]
        for operand, name in zip(operands, expected, strict=True)
    )


def test_operands_unknown() -> None:
    """Check that the structure of a function is unknown by default."""
    assert ArrayFunction(_identity, "h")._operands is None


def test_operands_of_function_from_discipline(idf) -> None:
    """Check that a function evaluating a discipline is a leaf."""
    assert FunctionFromDiscipline(["y1"], idf)._operands == ()


def test_operands_of_consistency_constraint(idf) -> None:
    """Check that a consistency constraint is built from its coupling function."""
    constraint = ConsistencyConstraint(["y1"], idf)
    assert len(constraint._operands) == 1
    assert constraint._operands[0] is constraint.coupling_function


def test_get_nodes(f, g) -> None:
    """Check the nodes of a nested tree, a function coming before its operands."""
    sum_ = f + g
    negation = -sum_
    scaled = g * 2.0
    function = Concatenate([negation, scaled])
    nodes = _get_nodes(function)
    expected = (function, negation, sum_, f, g, scaled)
    assert len(nodes) == len(expected)
    assert all(a is b for a, b in zip(nodes, expected, strict=True))


@pytest.mark.parametrize(
    ("build", "expected"),
    [
        pytest.param(lambda f, g: f, ("f",), id="leaf"),
        pytest.param(lambda f, g: -(f + g) * 2.0, ("f", "g"), id="nested"),
        pytest.param(lambda f, g: Concatenate([g, -f, g / f]), ("g", "f"), id="order"),
        pytest.param(lambda f, g: f + f * f, ("f",), id="shared-leaf"),
    ],
)
def test_get_leaves(f, g, build, expected) -> None:
    """Check the leaves of a tree."""
    leaves = _get_leaves(build(f, g))
    assert [leaf.name for leaf in leaves] == list(expected)


@pytest.mark.parametrize("walk", [_get_nodes, _get_leaves], ids=["nodes", "leaves"])
@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda f, u: u, id="unknown"),
        pytest.param(lambda f, u: -(f + u), id="nested-unknown"),
    ],
)
def test_walk_unknown(f, unknown, build, walk) -> None:
    """Check that a tree with a function of unknown structure cannot be walked."""
    assert walk(build(f, unknown)) is None


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda f, g, idf: f + 1.0, id="operation"),
        pytest.param(lambda f, g, idf: -f, id="neg"),
        pytest.param(lambda f, g, idf: Concatenate([f, g]), id="concatenate"),
        pytest.param(
            lambda f, g, idf: FunctionFromDiscipline(["y1"], idf),
            id="function-from-discipline",
        ),
    ],
)
def test_replace_func(f, g, idf, build) -> None:
    """Check that replacing the callable of a built function makes it unknown."""
    function = build(f, g, idf)
    function.func = _identity
    assert function._operands is None
    assert function.func is _identity


@pytest.mark.parametrize(
    "copy", [lambda x: loads(dumps(x)), deepcopy], ids=["pickle", "deepcopy"]
)
def test_get_leaves_after_copy(f, g, copy) -> None:
    """Check that a pickled or copied tree can still be walked."""
    function = copy(Concatenate([-(f + g), g * 2.0]))
    assert [leaf.name for leaf in _get_leaves(function)] == ["f", "g"]
