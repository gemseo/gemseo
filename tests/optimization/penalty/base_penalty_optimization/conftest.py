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
"""Fixtures for the tests of the base class of the penalty drivers."""

from __future__ import annotations

import pytest

from gemseo.optimization.factory import optimization_library_factory
from gemseo.optimization.penalty.strategy.base_additive import BaseAdditivePenalty
from gemseo.optimization.penalty.strategy.joines_houck_additive import (
    JoinesHouckAdditivePenalty,
)
from gemseo.optimization.penalty.strategy.static_additive import StaticAdditivePenalty
from gemseo.optimization.result import OptimizationResult
from gemseo.optimization.scipy_local.scipy_local import ScipyOpt

from .helper import Recorder


@pytest.fixture
def recorder(monkeypatch) -> Recorder:
    """Record the run of a penalty driver.

    The public methods the driver calls are spied on during the test only,
    so that the driver keeps no state:
    the execute method of the factory of the optimization libraries
    for the sub-problems,
    create_weighted_penalty of the strategies for their coefficients
    and compute_coefficients of the strategies for the database of the driver.
    """
    recorder = Recorder()
    depth = 0
    execute = optimization_library_factory.execute

    def spy_execute(problem, *args, **kwargs):
        # A meta sub-driver, such as MultiStart, executes sub-optimizations
        # which are not the sub-problems of the driver.
        nonlocal depth
        if not depth:
            recorder.coefficient_history.append(dict(recorder.coefficients))
            recorder.sub_problems.append(problem)

        depth += 1
        try:
            return execute(problem, *args, **kwargs)
        finally:
            depth -= 1

    monkeypatch.setattr(optimization_library_factory, "execute", spy_execute)

    create_weighted_penalty = BaseAdditivePenalty.create_weighted_penalty

    def spy_create_weighted_penalty(self, penalties, coefficients):
        recorder.coefficients = dict(coefficients)
        return create_weighted_penalty(self, penalties, coefficients)

    monkeypatch.setattr(
        BaseAdditivePenalty, "create_weighted_penalty", spy_create_weighted_penalty
    )

    def spy_compute_coefficients(strategy_class):
        compute_coefficients = strategy_class.compute_coefficients

        def spy(self, *args, **kwargs):
            recorder.database = kwargs["database"] if "database" in kwargs else args[-1]
            return compute_coefficients(self, *args, **kwargs)

        monkeypatch.setattr(strategy_class, "compute_coefficients", spy)

    spy_compute_coefficients(JoinesHouckAdditivePenalty)
    spy_compute_coefficients(StaticAdditivePenalty)
    return recorder


@pytest.fixture
def sub_driver_without_solution(monkeypatch) -> None:
    """Make the SciPy sub-driver solve the sub-problem and return no solution."""
    execute = ScipyOpt.execute

    def execute_without_solution(self, problem, **settings):
        execute(self, problem, **settings)
        return OptimizationResult()

    monkeypatch.setattr(ScipyOpt, "execute", execute_without_solution)
