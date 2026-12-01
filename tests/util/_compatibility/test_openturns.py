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
"""Tests of the compatibility with the different versions of openturns."""

from __future__ import annotations

import pickle

import pytest

from gemseo.machine_learning.regression.model._gaussian_process_regression_result import (  # noqa: E501
    GaussianProcessRegressionResult,
)
from gemseo.util._compatibility import openturns as compatibility


def test_load_result_pickled_by_7_0_0rc0():
    """Check that the result class pickled with 7.0.0rc0 is still found."""
    # The pre-release 7.0.0rc0 defined the class in the compatibility module.
    old_pickle = (
        b"cgemseo.util._compatibility.openturns\nGaussianProcessRegressionResult\n."
    )
    assert pickle.loads(old_pickle) is GaussianProcessRegressionResult  # noqa: S301


def test_unknown_attribute():
    """Check that the compatibility module does not resolve unknown names."""
    with pytest.raises(AttributeError, match="has no attribute 'unknown'"):
        compatibility.unknown  # noqa: B018
