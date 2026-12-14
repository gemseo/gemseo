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

from typing import TYPE_CHECKING

import pytest
from openturns import ProbabilitySimulationResult
from openturns import SimulationResult
from pydantic import ValidationError

from gemseo.uncertainty.reliability.factory import reliability_algorithm_factory
from gemseo.uncertainty.reliability.openturns.form_settings import OT_FORM_Settings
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
    [OT_MultiFORM_Settings, OT_SystemFORM_Settings],
    ids=["multi_form", "system_form"],
)
def test_is_form_rejects_multi_form_settings(
    form_settings_class: type[BaseOTFORMSettings], snapshot
) -> None:
    """Check that the FORM-based importance sampling rejects multi-FORM settings."""
    with assert_exception(ValidationError, snapshot):
        OT_IS_FORM_Settings(form_settings=form_settings_class())
