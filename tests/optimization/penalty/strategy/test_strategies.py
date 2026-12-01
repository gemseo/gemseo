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
"""Tests of the additive penalty strategies."""

from __future__ import annotations

import pytest
from numpy import array
from numpy.testing import assert_allclose

from gemseo.core.function.array_function import ArrayFunction
from gemseo.core.problem.database import Database
from gemseo.optimization.penalty.strategy.factory import additive_penalty_factory
from gemseo.optimization.penalty.strategy.joines_houck_additive import (
    JoinesHouckAdditivePenalty,
)
from gemseo.optimization.penalty.strategy.settings.joines_houck_additive import (
    JoinesHouckAdditivePenalty_Settings,
)
from gemseo.optimization.penalty.strategy.settings.static_additive import (
    StaticAdditivePenalty_Settings,
)
from gemseo.optimization.penalty.strategy.static_additive import StaticAdditivePenalty
from gemseo.util.derivative.approximation_mode import ApproximationMode
from gemseo.util.derivative.check.function import FunctionJacobianChecker
from gemseo.util.testing.helper import assert_exception


def create_penalties(*names: str) -> list[ArrayFunction]:
    """Create penalties.

    Args:
        *names: The names of the penalties.

    Returns:
        The penalties.
    """
    return [ArrayFunction(lambda x: x**2, name=name) for name in names]


def _compute_coefficients(strategy, coefficients, iteration):
    """Compute the coefficients of the next sub-problem with dummy values.

    Args:
        strategy: The strategy.
        coefficients: The coefficients of the last sub-problem.
        iteration: The number of the outer iteration that has just ended.

    Returns:
        The coefficients of the next sub-problem.
    """
    return strategy.compute_coefficients(
        {name: array([1.0]) for name in coefficients},
        array([0.0]),
        coefficients,
        iteration,
        Database(),
    )


@pytest.mark.parametrize(
    ("strategy_class", "settings", "expected_coefficients"),
    [
        pytest.param(
            StaticAdditivePenalty,
            StaticAdditivePenalty_Settings(coefficient=3.0),
            [3.0, 3.0, 3.0, 3.0],
            id="static",
        ),
        pytest.param(
            JoinesHouckAdditivePenalty,
            JoinesHouckAdditivePenalty_Settings(C=1.0, alpha=2.0),
            [0.0, 1.0, 4.0, 9.0],
            id="joines_houck",
        ),
        pytest.param(
            JoinesHouckAdditivePenalty,
            JoinesHouckAdditivePenalty_Settings(C=0.5, alpha=1.5),
            [0.0, 0.5**1.5, 1.0, 1.5**1.5],
            id="joines_houck_other_c_and_alpha",
        ),
    ],
)
def test_coefficients(strategy_class, settings, expected_coefficients) -> None:
    """Check the coefficients of the sub-problems, the same for all the penalties.

    Joines and Houck do not penalize the first sub-problem.
    """
    strategy = strategy_class(create_penalties("p", "q"), settings)
    coefficients = strategy.get_initial_coefficients()
    history = [coefficients]
    for iteration in range(1, 4):
        coefficients = _compute_coefficients(strategy, coefficients, iteration)
        history.append(coefficients)

    for name in ("p", "q"):
        assert_allclose([c[name] for c in history], expected_coefficients)


parametrize_strategy_class = pytest.mark.parametrize(
    "strategy_class",
    [StaticAdditivePenalty, JoinesHouckAdditivePenalty],
    ids=["static", "joines_houck"],
)
"""Run a test with each strategy class."""


@pytest.mark.parametrize(
    ("strategy_class", "expected"),
    [(StaticAdditivePenalty, True), (JoinesHouckAdditivePenalty, False)],
    ids=["static", "joines_houck"],
)
def test_convergence_without_tolerance(strategy_class, expected) -> None:
    """Check that the convergence without tolerance depends on the strategy."""
    strategy = strategy_class(create_penalties("p"), strategy_class.settings_class())
    assert strategy.has_converged({"p": array([1e6])}) is expected


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ({"p": array([0.1]), "q": array([0.05, 0.1])}, True),
        ({"p": array([0.1]), "q": array([0.05, 0.2])}, False),
        ({"p": array([0.3]), "q": array([0.0, 0.0])}, False),
    ],
    ids=["all_below", "one_component_above", "one_penalty_above"],
)
@parametrize_strategy_class
def test_convergence_with_tolerance(strategy_class, values, expected) -> None:
    """Check that a strategy has converged when every penalty is below the tolerance."""
    strategy = strategy_class(
        create_penalties("p", "q"), strategy_class.settings_class(tolerance=0.1)
    )
    assert strategy.has_converged(values) is expected


def test_create_weighted_penalty() -> None:
    """Check the value and the Jacobian of the term added to the objective."""
    p = ArrayFunction(lambda x: x**2, name="p", jac=lambda x: 2 * x)
    q = ArrayFunction(lambda x: 3 * x, name="q", jac=lambda x: array([3.0]))
    strategy = StaticAdditivePenalty((p, q), StaticAdditivePenalty_Settings())
    term = strategy.create_weighted_penalty(
        {"p": p, "q": q}, {"p": array(2.0), "q": array(0.5)}
    )
    x = array([1.5])
    assert_allclose(term.evaluate(x), 2.0 * 1.5**2 + 0.5 * 3 * 1.5)
    assert_allclose(term.jac(x), [[2.0 * 2 * 1.5 + 0.5 * 3]])
    assert FunctionJacobianChecker(term).check(
        x, approximation_mode=ApproximationMode.COMPLEX_STEP
    )


@pytest.mark.parametrize(
    "settings",
    [
        StaticAdditivePenalty_Settings(),
        JoinesHouckAdditivePenalty_Settings(),
    ],
    ids=["static", "joines_houck"],
)
def test_factory(settings, reset_factory) -> None:
    """Check that the factory creates a strategy from its settings."""
    strategy = additive_penalty_factory.create_from_settings(
        settings, create_penalties("p")
    )
    assert type(strategy).__name__ == settings.target_class_name
    assert strategy.settings is settings
    assert strategy.get_initial_coefficients().keys() == {"p"}


@parametrize_strategy_class
def test_penalties_of_other_strategies(strategy_class) -> None:
    """Check that a strategy ignores the penalties handled by other strategies."""
    strategy = strategy_class(
        create_penalties("p"), strategy_class.settings_class(tolerance=0.1)
    )
    values = {"p": array([0.0]), "q": array([1.0])}
    coefficients = strategy.compute_coefficients(
        values, array([0.0]), {"p": array(1.0), "q": array(2.0)}, 1, Database()
    )
    assert coefficients.keys() == {"p"}
    assert strategy.has_converged(values)


def test_create_weighted_penalty_of_many_penalties() -> None:
    """Check that the weighted penalty handles many penalties without recursion."""
    names = [f"p{i}" for i in range(2000)]
    penalties = {
        name: ArrayFunction(lambda x: x**2, name=name, jac=lambda x: 2 * x)
        for name in names
    }
    strategy = StaticAdditivePenalty(
        list(penalties.values()), StaticAdditivePenalty_Settings()
    )
    term = strategy.create_weighted_penalty(penalties, dict.fromkeys(names, array(0.5)))
    x = array([1.5])
    assert_allclose(term.evaluate(x), 2000 * 0.5 * 1.5**2)
    assert_allclose(term.jac(x), [[2000 * 0.5 * 2 * 1.5]])


def test_no_penalty(snapshot) -> None:
    """Check that a strategy needs at least one penalty."""
    with assert_exception(ValueError, snapshot):
        StaticAdditivePenalty((), StaticAdditivePenalty_Settings())
