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

import pytest
from openturns import Normal
from openturns import ProbabilitySimulationResult
from openturns import ResourceMap
from pydantic import ValidationError

from gemseo.core.function.array_function import ArrayFunction
from gemseo.uncertainty.reliability.openturns.subset_sampling import OT_SubsetSampling
from gemseo.uncertainty.reliability.openturns.subset_sampling_settings import (
    OT_SubsetSampling_Settings,
)
from gemseo.uncertainty.reliability.problem import ReliabilityProblem
from gemseo.util.testing.helper import assert_exception


@pytest.mark.parametrize(
    "settings",
    [
        None,
        OT_SubsetSampling_Settings(
            maximum_outer_sampling=900,
            target_probability=0.2,
            minimum_probability=1e-6,
            proposal_range=0.3,
        ),
    ],
    ids=["default", "custom"],
)
@pytest.mark.parametrize(
    ("greater", "expected"), [(None, 0.25), (True, 0.25), (False, 0.75)]
)
def test_subset_sampling(function, random_space, settings, greater, expected):
    """Test OT_SubsetSampling."""
    subset_sampling = OT_SubsetSampling()
    kwargs = {}
    if settings is not None:
        kwargs["settings"] = settings

    problem = ReliabilityProblem(random_space)
    f = problem.get_event_variables(function)
    problem.add_event(
        f < 0.75 if greater is False else f > 0.75,
        event_name="a",
    )
    results = subset_sampling.execute(problem, **kwargs)
    assert len(results) == 1
    assert results["a"].name == "a"
    probability = results["a"].probability
    raw_result = results["a"].raw_result
    assert probability == pytest.approx(expected, abs=1e-1)
    assert isinstance(raw_result, ProbabilitySimulationResult)
    assert raw_result.getProbabilityEstimate() == probability


def test_execute_rare_event_with_default_settings(f, unbounded_random_space):
    """Check that the default settings estimate the probability of a rare event.

    A rare event needs several levels,
    so the default proposal range of the Markov chain Monte Carlo sampling is used.
    """
    threshold = 4.2
    problem = ReliabilityProblem(unbounded_random_space)
    y = problem.get_event_variables(ArrayFunction(f, name="y"))
    problem.add_event(y > threshold, event_name="a")
    exact_probability = Normal().computeComplementaryCDF(threshold)
    probability = OT_SubsetSampling().execute(problem)["a"].probability
    # The standard deviation of the logarithm of the estimate is about 0.5
    # with 5 levels of 1000 samples,
    # so a factor 4 leaves a margin of about 2.6 standard deviations.
    assert exact_probability / 4 < probability < 4 * exact_probability


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("proposal_range", 0.0),
        ("minimum_probability", 0.0),
        ("minimum_probability", 1.0),
    ],
    ids=[
        "proposal_range-zero",
        "minimum_probability-zero",
        "minimum_probability-one",
    ],
)
def test_settings_out_of_bounds(name, value, snapshot):
    """Check that a setting outside its bounds is rejected."""
    with assert_exception(ValidationError, snapshot):
        OT_SubsetSampling_Settings(**{name: value})


@pytest.mark.parametrize(
    ("name", "key"),
    [
        ("proposal_range", "SubsetSampling-DefaultProposalRange"),
        ("target_probability", "SubsetSampling-DefaultConditionalProbability"),
    ],
    ids=["proposal_range", "target_probability"],
)
def test_settings_default_follows_resource_map(name, key):
    """Check that a default value is read when the settings are created."""
    initial_value = ResourceMap.GetAsScalar(key)
    ResourceMap.SetAsScalar(key, 0.2)
    try:
        assert getattr(OT_SubsetSampling_Settings(), name) == 0.2
    finally:
        ResourceMap.SetAsScalar(key, initial_value)
