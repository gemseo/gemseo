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
"""Test the base class of the regressors based on a random process."""

from __future__ import annotations

import pytest
from numpy import stack
from numpy.random import default_rng
from numpy.testing import assert_allclose

from gemseo.dataset import IODataset
from gemseo.machine_learning import GaussianProcessRegressor_Settings
from gemseo.machine_learning import OTGaussianProcessRegressor_Settings
from gemseo.machine_learning.regression.model import GaussianProcessRegressor
from gemseo.machine_learning.regression.model import OTGaussianProcessRegressor


@pytest.mark.parametrize(
    ("regressor_class", "settings_class", "options"),
    [
        (GaussianProcessRegressor, GaussianProcessRegressor_Settings, {}),
        (
            OTGaussianProcessRegressor,
            OTGaussianProcessRegressor_Settings,
            {"multi_start_algo_settings": None},
        ),
    ],
    ids=["GaussianProcessRegressor", "OTGaussianProcessRegressor"],
)
def test_compute_samples_output_dimension_reduction(
    regressor_class, settings_class, options
):
    """Check the samples of a regressor with a transformer reducing the outputs.

    The 3 output components are linearly dependent,
    as the third one is the sum of the first two,
    and reduced to 2 by a PCA,
    which keeps this relation exactly,
    so each sample must satisfy it.
    The inputs are not training inputs,
    as the posterior is almost degenerate at the training inputs,
    where OpenTURNS may fail to factorize its covariance matrix.
    """
    rng = default_rng(0)
    x = rng.random((20, 2))
    dataset = IODataset()
    dataset.add_input_group(x, variable_names="x")
    dataset.add_output_group(
        stack(
            [x[:, 0] + x[:, 1], x[:, 0] ** 2, x[:, 0] + x[:, 1] + x[:, 0] ** 2],
            axis=1,
        ),
        variable_names="y",
    )
    model = regressor_class(
        dataset,
        settings_class(
            transformer={"outputs": ("PCA", {"n_components": 2})},
            **options,
        ),
    )
    model.learn()

    samples = model.compute_samples(rng.random((2, 2)), 3)

    assert samples.shape == (3, 2, 3)
    assert_allclose(samples[..., 2], samples[..., 0] + samples[..., 1], atol=1e-10)


@pytest.mark.parametrize(
    "shape",
    [(3,), (4, 3), (2, 4, 3)],
    ids=["1D", "2D", "3D"],
)
def test_transform_data_leading_axes(shape):
    """Check that the data transformation supports any number of leading axes.

    Each row of the data is transformed as it is in the 2D case,
    including the case of a 1D array shaped as $(p,)$.
    """
    rng = default_rng(0)
    x = rng.random((20, 2))
    dataset = IODataset()
    dataset.add_input_group(x, variable_names="x")
    dataset.add_output_group(
        stack([x[:, 0], x[:, 1], x[:, 0] + x[:, 1]], axis=1), variable_names="y"
    )
    model = GaussianProcessRegressor(
        dataset,
        GaussianProcessRegressor_Settings(
            transformer={"outputs": ("PCA", {"n_components": 2})}
        ),
    )
    model.learn()
    data = rng.random(shape)

    transformed_data = model._transform_data(data, "outputs", False)

    expected = model._transform_data(data.reshape(-1, 3), "outputs", False)
    assert transformed_data.shape == (*shape[:-1], 2)
    assert_allclose(transformed_data, expected.reshape(*shape[:-1], 2))
