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
"""Tests for the settings of an OpenTURNS Gaussian process."""

from __future__ import annotations

import pytest
from numpy import array
from numpy.testing import assert_equal
from openturns import TNC

from gemseo.doe import CustomDOE_Settings
from gemseo.doe import OT_FULLFACT_Settings
from gemseo.doe import OT_OPT_LHS_Settings
from gemseo.enum import OTCovarianceModel
from gemseo.enum import OTTrend
from gemseo.machine_learning.regression.model.base_ot_gaussian_process_settings import (
    BaseOTGaussianProcessSettings,
)


def test_init_default_values():
    """Check the default values of the settings."""
    settings = BaseOTGaussianProcessSettings()
    assert settings.trend == OTTrend.CONSTANT
    assert isinstance(settings.optimizer, TNC)
    assert settings.optimization_space is None
    assert settings.covariance_model == OTCovarianceModel.MATERN52
    assert isinstance(settings.multi_start_algo_settings, OT_OPT_LHS_Settings)


def test_init_multi_start_algo_settings_unset():
    """Check that the default multi-start settings are not marked as set."""
    assert "multi_start_algo_settings" not in (
        BaseOTGaussianProcessSettings().model_fields_set
    )


def test_init_no_multi_start():
    """Check that the multi-start optimization can be disabled."""
    settings = BaseOTGaussianProcessSettings(multi_start_algo_settings=None)
    assert settings.multi_start_algo_settings is None


def test_init_n_samples_does_not_modify_the_given_settings():
    """Check that the settings of the caller are not modified."""
    multi_start_algo_settings = OT_OPT_LHS_Settings()
    BaseOTGaussianProcessSettings(multi_start_algo_settings=multi_start_algo_settings)
    assert "n_samples" not in multi_start_algo_settings.model_fields_set
    assert multi_start_algo_settings.n_samples == OT_OPT_LHS_Settings().n_samples


@pytest.mark.parametrize(
    ("multi_start_algo_settings", "fields_set", "n_samples"),
    [
        (OT_OPT_LHS_Settings(), {"n_samples"}, 10),
        (OT_OPT_LHS_Settings(n_samples=3), {"n_samples"}, 3),
        (OT_OPT_LHS_Settings(seed=3), {"seed", "n_samples"}, 10),
        (CustomDOE_Settings(samples=array([[0.5]])), {"samples"}, None),
        (OT_FULLFACT_Settings(levels=[4, 4]), {"levels"}, 0),
    ],
    ids=[
        "n_samples_not_set",
        "n_samples_set",
        "other_field_set",
        "no_n_samples_field",
        "levels_set",
    ],
)
def test_init_multi_start_algo_settings(
    multi_start_algo_settings, fields_set, n_samples
):
    """Check the stored settings of the multi-start optimization.

    Only the fields set by the user and the default number of starting points are set,
    and the fields set by the user keep their values.
    """
    settings = BaseOTGaussianProcessSettings(
        multi_start_algo_settings=multi_start_algo_settings
    )
    stored_settings = settings.multi_start_algo_settings
    assert stored_settings.model_fields_set == fields_set
    assert getattr(stored_settings, "n_samples", None) == n_samples
    for name in multi_start_algo_settings.model_fields_set:
        assert_equal(
            getattr(stored_settings, name), getattr(multi_start_algo_settings, name)
        )
