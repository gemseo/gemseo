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
"""Test the creation of the OpenTURNS Gaussian process fitter."""

from __future__ import annotations

from typing import Final
from unittest import mock

import pytest
from numpy import array
from numpy import linspace
from numpy.testing import assert_array_equal
from openturns import GaussianProcessFitter
from openturns import MaternModel
from openturns import TensorizedCovarianceModel

from gemseo.doe import LHS_Settings
from gemseo.doe.factory import doe_library_factory
from gemseo.enum import OTTrend
from gemseo.machine_learning.regression.model._ot_gaussian_process_fitter import (
    create_gaussian_process_fitter,
)
from gemseo.machine_learning.regression.model.base_ot_gaussian_process_settings import (
    BaseOTGaussianProcessSettings,
)
from gemseo.space import DesignSpace

_input_data: Final = linspace(0.0, 1.0, 18).reshape((9, 2))
"""The input data: 9 samples of an input variable of size 2."""

_output_data: Final = linspace(0.0, 1.0, 18).reshape((9, 2)) ** 2
"""The output data: 9 samples of an output variable of size 2."""

_input_slices: Final = {"x": slice(0, 2)}
"""The column slices of the input variables in the input data."""

_input_sizes: Final = {"x": 2}
"""The sizes of the input variables."""


def _create_covariance_model() -> TensorizedCovarianceModel:
    """Create a covariance model for the input and output data.

    Returns:
        The covariance model.
    """
    return TensorizedCovarianceModel([MaternModel(2)] * 2)


def test_create_gaussian_process_fitter_multi_start_sample():
    """Check that the starting points sample the bounds of the optimization."""
    optimization_space = DesignSpace()
    optimization_space.add_real_variable(
        "x", size=4, lower_bound=[0.1, 0.2, 0.3, 0.4], upper_bound=1.0
    )
    doe_settings = LHS_Settings(n_samples=9, strength=2)
    with mock.patch.object(GaussianProcessFitter, "setOptimizationAlgorithm") as method:
        fitter = create_gaussian_process_fitter(
            BaseOTGaussianProcessSettings(
                optimization_space=optimization_space,
                multi_start_algo_settings=doe_settings,
            ),
            _input_data,
            _output_data,
            _create_covariance_model(),
            _input_slices,
            _input_sizes,
        )

    bounds = fitter.getOptimizationBounds()
    design_space = DesignSpace()
    design_space.add_real_variable(
        "x",
        bounds.getDimension(),
        lower_bound=bounds.getLowerBound(),
        upper_bound=bounds.getUpperBound(),
    )
    expected = doe_library_factory.create("LHS").sample_space(
        design_space, settings=doe_settings
    )
    assert_array_equal(array(method.call_args.args[0].getStartingSample()), expected)


@pytest.mark.parametrize(
    ("trend_columns", "expected"),
    [(None, 3), ([0], 2), ((), 1)],
    ids=["all_columns", "first_column", "no_column"],
)
def test_create_gaussian_process_fitter_trend_columns(trend_columns, expected):
    """Check the size of a linear trend basis depending on the trend columns."""
    fitter = create_gaussian_process_fitter(
        BaseOTGaussianProcessSettings(
            trend=OTTrend.LINEAR, multi_start_algo_settings=None
        ),
        _input_data,
        _output_data[:, :1],
        MaternModel(2),
        _input_slices,
        _input_sizes,
        trend_columns=trend_columns,
    )
    fitter.run()
    assert fitter.getResult().getBasis().getSize() == expected
