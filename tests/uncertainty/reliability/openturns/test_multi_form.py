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

from unittest.mock import Mock

import pytest
from numpy import array
from numpy.testing import assert_almost_equal
from openturns import AnalyticalResult
from openturns import MultiFORMResult

from gemseo.core.function.array_function import ArrayFunction
from gemseo.space.random import RandomSpace
from gemseo.uncertainty.distribution.openturns.normal_settings import (
    OTNormalDistribution_Settings,
)
from gemseo.uncertainty.reliability.openturns.multi_form import OT_MultiFORM
from gemseo.uncertainty.reliability.openturns.multi_form_settings import (
    OT_MultiFORM_Settings,
)
from gemseo.uncertainty.reliability.openturns.optimizer import BaseOTOptimizer
from gemseo.uncertainty.reliability.openturns.optimizer import OTAbdoRackwitz
from gemseo.uncertainty.reliability.openturns.optimizer import OTCobyla
from gemseo.uncertainty.reliability.openturns.optimizer import OTNLopt
from gemseo.uncertainty.reliability.problem import ReliabilityProblem
from gemseo.util.comparison import compare_dict_of_arrays
from gemseo.util.testing.helper import assert_exception


def f(x):
    """An offset function."""
    return array([5.0 - x[1] - 0.5 * (x[0] - 0.1) ** 2])


@pytest.fixture(scope="module")
def function() -> ArrayFunction:
    """An offset ArrayFunction."""
    return ArrayFunction(f, name="z")


@pytest.fixture(scope="module")
def random_space() -> RandomSpace:
    """The uncertainty space."""
    parameter_space = RandomSpace()
    parameter_space.add_variable(
        "u", OTNormalDistribution_Settings(), OTNormalDistribution_Settings()
    )
    return parameter_space


@pytest.mark.parametrize(
    "settings", [None, *(cls for cls in BaseOTOptimizer.__subclasses__())]
)
def test_multi_form(function, random_space, settings):
    """Test OT_MultiFORM."""
    multi_form = OT_MultiFORM()
    assert multi_form._use_multiform_result
    kwargs = {}
    if settings is not None:
        kwargs["settings"] = OT_MultiFORM_Settings(optimizer=settings())

    problem = ReliabilityProblem(random_space)
    f = problem.get_event_variables(function)
    problem.add_event(f < 0.0, event_name="a")
    results = multi_form.execute(problem, **kwargs)
    assert len(results) == 1
    assert results["a"].name == "a"
    probability = results["a"].probability
    reliability_index = results["a"].reliability_index
    form_results = results["a"].form_results
    raw_result = results["a"].raw_result
    assert probability == pytest.approx(0.0028, abs=1e-4)
    assert isinstance(raw_result, MultiFORMResult)
    assert raw_result.getEventProbability() == probability
    assert raw_result.getGeneralisedReliabilityIndex() == reliability_index
    ot_form_results = raw_result.getFORMResultCollection()
    assert len(ot_form_results) == 2
    ot_form_result_0 = ot_form_results[0]
    probabilities = sorted([
        ot_form_result_0.getEventProbability(),
        ot_form_results[1].getEventProbability(),
    ])
    assert probabilities[0] == pytest.approx(0.0010, abs=1e-4)
    assert probabilities[1] == pytest.approx(0.0018, abs=1e-4)

    assert len(form_results) == 2
    assert form_results[0].reliability_index == pytest.approx(
        ot_form_result_0.getHasoferReliabilityIndex(), abs=1e-4
    )
    assert form_results[1].reliability_index == pytest.approx(
        ot_form_results[1].getHasoferReliabilityIndex(), abs=1e-4
    )

    form_result_0 = form_results[0]

    design_point = form_result_0.design_point
    assert_almost_equal(
        design_point.physical, ot_form_result_0.getPhysicalSpaceDesignPoint()
    )
    assert_almost_equal(
        design_point.standard, ot_form_result_0.getStandardSpaceDesignPoint()
    )
    assert compare_dict_of_arrays(
        design_point.physical_as_dict,
        random_space.convert_array_to_dict(design_point.physical),
    )
    assert compare_dict_of_arrays(
        design_point.standard_as_dict,
        random_space.convert_array_to_dict(design_point.standard),
    )

    importance_factors = form_result_0.importance_factors
    assert_almost_equal(
        importance_factors.classical,
        ot_form_result_0.getImportanceFactors(AnalyticalResult.CLASSICAL),
    )
    assert_almost_equal(
        importance_factors.elliptical,
        ot_form_result_0.getImportanceFactors(AnalyticalResult.ELLIPTICAL),
    )
    assert_almost_equal(
        importance_factors.physical,
        ot_form_result_0.getImportanceFactors(AnalyticalResult.PHYSICAL),
    )
    assert compare_dict_of_arrays(
        importance_factors.classical_as_dict,
        random_space.convert_array_to_dict(importance_factors.classical),
    )
    assert compare_dict_of_arrays(
        importance_factors.elliptical_as_dict,
        random_space.convert_array_to_dict(importance_factors.elliptical),
    )
    assert compare_dict_of_arrays(
        importance_factors.physical_as_dict,
        random_space.convert_array_to_dict(importance_factors.physical),
    )


@pytest.mark.parametrize(
    ("origin_in_event", "probability", "reliability_index"),
    [(False, 0.016947, 2.1213), (True, 0.98305, -2.1213)],
    ids=["origin_outside_event", "origin_in_event"],
)
def test_execute_single_design_point(
    random_space, origin_in_event, probability, reliability_index
):
    """Check that a single design point gives the probability of its FORM result."""
    problem = ReliabilityProblem(random_space)
    f = problem.get_event_variables(
        ArrayFunction(lambda x: array([x[0] + x[1] + 3.0]), name="z")
    )
    problem.add_event(f >= 0.0 if origin_in_event else f <= 0.0, event_name="e")

    result = OT_MultiFORM().execute(problem)["e"]

    assert len(result.form_results) == 1
    assert result.probability == pytest.approx(probability, abs=1e-4)
    assert result.reliability_index == pytest.approx(reliability_index, abs=1e-4)
    assert result.probability == result.form_results[0].probability
    assert result.raw_result.getEventProbability() == -1


def _compute_origin_in_event_output(x):
    """Compute the output of the function of an event containing the origin.

    Args:
        x: The input value.

    Returns:
        The output value.
    """
    return array([x[0] ** 2 - 6.25 + 0.01 * x[1]])


@pytest.mark.parametrize(
    ("function", "settings"),
    [
        # The origin of the standard space is in the event domain,
        # and OpenTURNS finds several design points.
        (_compute_origin_in_event_output, OT_MultiFORM_Settings()),
        *(
            (
                _compute_origin_in_event_output,
                OT_MultiFORM_Settings(optimizer=optimizer()),
            )
            for optimizer in (OTCobyla, OTNLopt)
        ),
        # OpenTURNS finds no design point
        # because AbdoRackwitz starts at the mean (0, 0),
        # where the gradient of x0^2 - 6.25 is zero.
        (
            lambda x: array([x[0] ** 2 - 6.25]),
            OT_MultiFORM_Settings(optimizer=OTAbdoRackwitz()),
        ),
    ],
    ids=[
        "origin_in_event-default",
        "origin_in_event-OTCobyla",
        "origin_in_event-OTNLopt",
        "no_design_point",
    ],
)
def test_execute_error(random_space, function, settings, snapshot):
    """Check the error raised when the probability cannot be computed."""
    problem = ReliabilityProblem(random_space)
    f = problem.get_event_variables(ArrayFunction(function, name="z"))
    problem.add_event(f <= 0.0, event_name="e")

    with assert_exception(ValueError, snapshot):
        OT_MultiFORM().execute(problem, settings=settings)


def test_create_multi_form_result_no_design_point(random_space, snapshot):
    """Check the error raised when the OpenTURNS result has no FORM result."""
    result = Mock(spec=MultiFORMResult)
    result.getFORMResultCollection.return_value = []

    with assert_exception(ValueError, snapshot):
        OT_MultiFORM()._create_multi_form_result(
            "e", ReliabilityProblem(random_space), result, OT_MultiFORM_Settings()
        )
