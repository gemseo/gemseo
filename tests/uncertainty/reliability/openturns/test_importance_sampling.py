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
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pytest
from openturns import ProbabilitySimulationResult
from openturns import ResourceMap
from openturns import SimulationResult
from pydantic import ValidationError

from gemseo.uncertainty.reliability import OT_SORM_Settings
from gemseo.uncertainty.reliability.factory import reliability_algorithm_factory
from gemseo.uncertainty.reliability.openturns.form_settings import OT_FORM_Settings
from gemseo.uncertainty.reliability.openturns.is_form import OT_IS_FORM
from gemseo.uncertainty.reliability.openturns.is_form_settings import (
    OT_IS_FORM_Settings,
)
from gemseo.uncertainty.reliability.openturns.is_na_settings import OT_IS_NA_Settings
from gemseo.uncertainty.reliability.openturns.is_spce_settings import (
    OT_IS_SPCE_Settings,
)
from gemseo.uncertainty.reliability.openturns.multi_form_settings import (
    OT_MultiFORM_Settings,
)
from gemseo.uncertainty.reliability.openturns.optimizer import OTCobyla
from gemseo.uncertainty.reliability.openturns.system_form_settings import (
    OT_SystemFORM_Settings,
)
from gemseo.uncertainty.reliability.problem import ReliabilityProblem
from gemseo.util.testing.helper import assert_exception

if TYPE_CHECKING:
    from gemseo.core.function.array_function import ArrayFunction
    from gemseo.space.random import RandomSpace
    from gemseo.uncertainty.reliability.openturns.base_form_settings import (
        BaseOTFORMSettings,
    )


@pytest.mark.parametrize(
    "settings",
    [
        None,
        OT_IS_NA_Settings(maximum_outer_sampling=900),
        OT_IS_NA_Settings(maximum_outer_sampling=900, quantile_level=0.2),
        OT_IS_SPCE_Settings(maximum_outer_sampling=900),
        OT_IS_SPCE_Settings(maximum_outer_sampling=900, quantile_level=0.2),
        OT_IS_FORM_Settings(
            maximum_outer_sampling=900,
            maximum_standard_deviation=0.01,
            maximum_coefficient_of_variation=0.01,
            form_settings=OT_FORM_Settings(
                optimizer=OTCobyla(maximum_constraint_error=1e-3)
            ),
        ),
        OT_IS_FORM_Settings(
            maximum_outer_sampling=900,
            maximum_standard_deviation=0.01,
            maximum_coefficient_of_variation=0.01,
            form_settings=OT_FORM_Settings(
                optimizer=OTCobyla(maximum_constraint_error=1e-3)
            ),
            control=True,
        ),
    ],
    ids=[
        "default",
        "NA",
        "NA-quantile",
        "SPCE",
        "SPCE-quantile",
        "IS_FORM",
        "IS_FORM-control",
    ],
)
@pytest.mark.parametrize(
    ("greater", "expected"), [(None, 0.25), (True, 0.25), (False, 0.75)]
)
def test_importance_sampling(
    function, unbounded_random_space, settings, greater, expected
):
    """Test for importance sampling algorithms."""
    class_name = "OT_IS_NA" if settings is None else settings.target_class_name
    algo = reliability_algorithm_factory.create(class_name)

    kwargs = {}
    if settings is not None:
        kwargs["settings"] = settings

    problem = ReliabilityProblem(unbounded_random_space)
    f = problem.get_event_variables(function)
    problem.add_event(
        f < 0.75 if greater is False else f > 0.75,
        event_name="a",
    )
    results = algo.execute(problem, **kwargs)
    assert len(results) == 1
    assert results["a"].name == "a"
    probability = results["a"].probability
    raw_result = results["a"].raw_result
    assert probability == pytest.approx(expected, abs=1e-1)
    assert isinstance(raw_result, (ProbabilitySimulationResult, SimulationResult))
    assert raw_result.getProbabilityEstimate() == probability


@pytest.mark.parametrize(
    "class_name",
    ["BaseOTImportanceSampling", "BaseOTFORM"],
    ids=["importance_sampling", "form"],
)
def test_factory_excludes_base_class(class_name: str) -> None:
    """Check that the factory does not list the abstract base classes."""
    assert class_name not in reliability_algorithm_factory.class_names


@pytest.mark.parametrize(
    "form_settings_class",
    [OT_MultiFORM_Settings, OT_SORM_Settings, OT_SystemFORM_Settings],
    ids=["multi_form", "sorm", "system_form"],
)
def test_is_form_rejects_unsupported_form_settings(
    form_settings_class: type[BaseOTFORMSettings], snapshot
) -> None:
    """Check that the FORM-based importance sampling rejects other FORM settings."""
    with assert_exception(ValidationError, snapshot):
        OT_IS_FORM_Settings(form_settings=form_settings_class())


def _execute_is_form(
    function: ArrayFunction,
    random_space: RandomSpace,
    use_database: bool,
    form_settings: OT_FORM_Settings,
) -> ReliabilityProblem:
    """Execute OT_IS_FORM on a problem with two events.

    Args:
        function: The function defining the events.
        random_space: The random space.
        use_database: The setting use_database of OT_IS_FORM_Settings.
        form_settings: The settings of the first-step FORM algorithm.

    Returns:
        The executed problem.
    """
    settings = OT_IS_FORM_Settings(
        maximum_outer_sampling=100,
        use_database=use_database,
        form_settings=form_settings,
    )
    problem = ReliabilityProblem(random_space)
    y = problem.get_event_variables(function)
    problem.add_event(y > 0.75, event_name="a")
    problem.add_event(y < -0.75, event_name="b")
    OT_IS_FORM().execute(problem, settings=settings)
    return problem


@pytest.mark.parametrize("function", [False], indirect=True)
@pytest.mark.parametrize(
    ("form_use_database", "use_database"),
    [(True, False), (False, True)],
    ids=["nested-true-outer-false", "nested-false-outer-true"],
)
def test_is_form_warns_once_about_nested_use_database(
    caplog, function, unbounded_random_space, form_use_database, use_database
):
    """Check that a different nested use_database is logged once."""
    form_settings = OT_FORM_Settings(use_database=form_use_database)
    _execute_is_form(function, unbounded_random_space, use_database, form_settings)
    records = [
        record for record in caplog.record_tuples if record[0] == "gemseo.util.pydantic"
    ]
    assert records == [
        (
            "gemseo.util.pydantic",
            logging.WARNING,
            (
                f"The setting 'use_database' of OT_FORM_Settings ({form_use_database}) "
                f"is replaced by the setting 'use_database' of OT_IS_FORM_Settings "
                f"({use_database})."
            ),
        )
    ]


@pytest.mark.parametrize("function", [False], indirect=True)
@pytest.mark.parametrize(
    "form_settings",
    [OT_FORM_Settings(use_database=True), OT_FORM_Settings()],
    ids=["nested-equal-to-outer", "nested-not-set"],
)
def test_is_form_does_not_warn_about_nested_use_database(
    caplog, function, unbounded_random_space, form_settings
):
    """Check that a nested use_database equal to the outer one is not logged."""
    _execute_is_form(function, unbounded_random_space, True, form_settings)
    records = [
        record for record in caplog.record_tuples if record[0] == "gemseo.util.pydantic"
    ]
    assert records == []


@pytest.mark.parametrize("function", [False], indirect=True)
@pytest.mark.parametrize(
    "use_database", [False, True], ids=["outer-false", "outer-true"]
)
def test_is_form_applies_use_database_to_first_step(
    function, unbounded_random_space, use_database
):
    """Check that the outer use_database applies to the first step."""
    reference = _execute_is_form(
        function,
        unbounded_random_space,
        use_database,
        OT_FORM_Settings(use_database=use_database),
    )
    form_settings = OT_FORM_Settings(use_database=not use_database)
    problem = _execute_is_form(
        function, unbounded_random_space, use_database, form_settings
    )
    assert len(problem.database) == len(reference.database)


@pytest.mark.parametrize(
    ("settings_class", "key"),
    [
        (OT_IS_NA_Settings, "NAIS-DefaultQuantileLevel"),
        (
            OT_IS_SPCE_Settings,
            "CrossEntropyImportanceSampling-DefaultQuantileLevel",
        ),
    ],
    ids=["NA", "SPCE"],
)
def test_settings_default_quantile_level_follows_resource_map(settings_class, key):
    """Check that the default quantile level is read when the settings are created."""
    initial_value = ResourceMap.GetAsScalar(key)
    ResourceMap.SetAsScalar(key, 0.2)
    try:
        assert settings_class().quantile_level == 0.2
    finally:
        ResourceMap.SetAsScalar(key, initial_value)
