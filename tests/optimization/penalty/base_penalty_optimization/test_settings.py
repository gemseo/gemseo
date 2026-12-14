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
"""Tests of the settings of a penalty driver and its sub-driver."""

from __future__ import annotations

import pytest
from numpy.testing import assert_allclose

from gemseo.optimization import COBYQA_Settings
from gemseo.optimization import SLSQP_Settings
from gemseo.optimization import StaticAdditivePenalty_Settings
from gemseo.optimization.penalty.settings.base_penalty_optimization import (
    BasePenaltyOptimizationSettings,
)
from gemseo.problem.optimization.power_2 import Power2

from .helper import PenaltyOptimizationForTest
from .helper import assert_run_refused
from .helper import create_integer_problem
from .helper import create_problem
from .helper import create_settings


def test_sub_algorithm_use_database_ignored(caplog, recorder) -> None:
    """Check that the sub-driver uses a database, with a warning."""
    problem = create_problem()
    PenaltyOptimizationForTest().execute(
        problem, settings=create_settings(sub_settings={"use_database": False})
    )
    assert (
        "The setting use_database of the sub-driver is ignored by "
        "PenaltyOptimizationForTest, which needs the database of each sub-problem "
        "to read its solution."
    ) in caplog.messages
    assert len(recorder.sub_problems[0].database) > 0


def test_default_settings_values() -> None:
    """Check that the settings default to at most 20 sub-problems solved by SLSQP."""
    settings = BasePenaltyOptimizationSettings()
    assert settings.max_iter == 20
    assert isinstance(settings.sub_algorithm_settings, SLSQP_Settings)


def test_default_settings() -> None:
    """Check that the driver runs with its default settings and no penalty."""
    problem = Power2()
    result = PenaltyOptimizationForTest().execute(problem)
    assert result.is_feasible
    assert result.optimizer_name == "PenaltyOptimizationForTest"


def test_variable_strategy_settings_unknown_names(snapshot) -> None:
    """Check that a run is refused when a named variable has no penalty.

    The base class checks the names of `variable_strategy_settings`
    against the ones its derived class binds the penalties to.
    """
    problem = create_problem()
    settings = create_settings(
        variable_strategy_settings=dict.fromkeys(
            ("P", "x", "z"), StaticAdditivePenalty_Settings()
        )
    )
    assert_run_refused(PenaltyOptimizationForTest(), problem, settings, snapshot)


def test_scaling_threshold(snapshot) -> None:
    """Check that scaling_threshold is not supported.

    The run is refused before it starts,
    so the database of the problem stays empty
    and does not mark the relaxed variables.
    """
    problem = create_integer_problem()
    settings = create_settings(scaling_threshold=1e-3, relax_integer_variables=True)
    assert_run_refused(PenaltyOptimizationForTest(), problem, settings, snapshot)
    assert not problem.database.relaxed_variable_names


@pytest.mark.parametrize(
    ("settings", "warned"),
    [
        ({}, False),
        ({"normalize_design_space": False}, False),
        ({"normalize_design_space": True}, True),
    ],
)
def test_normalize_design_space_ignored(settings, warned, caplog, recorder) -> None:
    """Check the warning when normalize_design_space is set to True.

    The sub-problems are built on a space that is not normalized,
    since the original functions of the problem take the coordinates the user
    declared.
    """
    problem = create_problem()
    PenaltyOptimizationForTest().execute(problem, settings=create_settings(**settings))
    space = recorder.sub_problems[0].design_space
    assert_allclose(space.get_lower_bounds(), -2.0)
    assert_allclose(space.get_upper_bounds(), 2.0)
    message = (
        "The setting normalize_design_space is ignored by PenaltyOptimizationForTest, "
        "whose sub-driver normalizes according to its own settings."
    )
    assert (message in caplog.messages) is warned


def test_gradient_free_sub_driver(recorder) -> None:
    """Check a sub-driver without gradient."""
    problem = create_problem()
    PenaltyOptimizationForTest().execute(
        problem,
        settings=create_settings(
            sub_algorithm_settings=COBYQA_Settings(max_iter=60), max_iter=3
        ),
    )
    assert_allclose(recorder.solutions, [1.0, 0.5, 0.2], atol=1e-4)
