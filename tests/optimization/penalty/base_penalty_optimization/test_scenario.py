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
"""Tests of a penalty driver used by a scenario."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Final

import pytest
from numpy import array
from numpy.testing import assert_allclose

from gemseo.discipline import AnalyticDiscipline
from gemseo.formulation import BiLevel_Settings
from gemseo.optimization import COBYQA_Settings
from gemseo.optimization import SLSQP_Settings
from gemseo.scenario import MDOScenario
from gemseo.scenario import MDOScenarioAdapter
from gemseo.space import DesignSpace

from .helper import get_last_outer_iterate

data: Final[Path] = Path(__file__).parents[1] / "data"
"""The directory of the penalty driver available through the factory."""


@pytest.fixture
def square_penalty_optimization_settings(monkeypatch, reset_factory):
    """The settings class of a penalty driver available through the factory.

    The driver penalizes the square norm of the design vector.
    Its module is removed from `sys.modules` at teardown,
    so that the test leaves no module imported from the test data.
    """
    monkeypatch.setenv("GEMSEO_PATH", str(data))
    monkeypatch.syspath_prepend(data)
    from square_penalty_optimization import SquarePenaltyOptimization_Settings

    yield SquarePenaltyOptimization_Settings
    sys.modules.pop("square_penalty_optimization", None)


def test_bilevel(square_penalty_optimization_settings) -> None:
    r"""Check a BiLevel scenario whose system level uses a penalty driver.

    The sub-scenario minimizes $(y - x)^2 + (x - 1.3)^2$ over $y$,
    so its optimum is $y = x$.
    The new-iteration listeners of the BiLevel formulation
    record the local optimum and the sub-scenario at each outer iterate,
    which must therefore be evaluated before it is recorded.
    The sub-driver stops after few evaluations,
    so the last point it evaluates is not its solution.
    """
    design_space = DesignSpace()
    design_space.add_variable("x", lower_bound=0.0, upper_bound=2.0, value=0.2)
    design_space.add_variable("y", lower_bound=0.0, upper_bound=2.0, value=0.2)
    sub_scenario = MDOScenario(
        [AnalyticDiscipline({"f": "(y - x)**2 + (x - 1.3)**2"})],
        design_space.filter(["y"], copy=True),
        name="SubScenario",
    )
    sub_scenario.add_objective("f")
    sub_scenario.set_algorithm(SLSQP_Settings(max_iter=50))
    scenario = MDOScenario(
        [sub_scenario],
        design_space.filter(["x"]),
        formulation_settings=BiLevel_Settings(),
    )
    scenario.add_objective("f")
    scenario.set_algorithm(
        square_penalty_optimization_settings(
            sub_algorithm_settings=COBYQA_Settings(max_iter=4), max_iter=3
        )
    )
    scenario.execute()
    result = scenario.get_result()
    x_opt = result.design_variable_name_to_value["x"]
    assert_allclose(result.design_variable_name_to_value["y"], x_opt, atol=1e-6)


def test_adapter_with_an_earlier_solution(square_penalty_optimization_settings) -> None:
    r"""Check an adapter whose penalty driver returns an earlier outer iterate.

    The sub-scenario minimizes $(y - n)^2 + (n - 3.4)^2$ over $y$
    and the system level penalizes $n^2$,
    so that the last outer iterates are smaller than the solution $n = 3$,
    the rounded unpenalized solution.
    The adapter outputs the optimal objective of this solution
    and the disciplines hold its data.
    """
    design_space = DesignSpace()
    design_space.add_variable(
        "n", type_="integer", lower_bound=0, upper_bound=10, value=1
    )
    design_space.add_variable("y", lower_bound=0.0, upper_bound=10.0, value=0.2)
    discipline = AnalyticDiscipline({"f": "(y - n)**2 + (n - 3.4)**2"})
    sub_scenario = MDOScenario(
        [discipline], design_space.filter(["y"], copy=True), name="SubScenario"
    )
    sub_scenario.add_objective("f")
    sub_scenario.set_algorithm(SLSQP_Settings(max_iter=50))
    scenario = MDOScenario(
        [sub_scenario],
        design_space.filter(["n"]),
        formulation_settings=BiLevel_Settings(),
    )
    scenario.add_objective("f")
    scenario.set_algorithm(
        square_penalty_optimization_settings(
            sub_algorithm_settings=COBYQA_Settings(max_iter=60),
            max_iter=2,
            relax_integer_variables=True,
        )
    )
    adapter = MDOScenarioAdapter(
        scenario, ["n"], ["f", "y"], output_optimal_objective=True
    )
    output_data = adapter.execute({"n": array([1])})
    problem = scenario.formulation.problem
    assert_allclose(problem.solution.x_opt, 3.0)
    assert_allclose(get_last_outer_iterate(problem), 2.0)
    assert_allclose(output_data["f"], 0.16)
    assert_allclose(output_data["y"], 3.0, atol=1e-6)
    assert_allclose(discipline.io.input_data["n"], 3.0)
