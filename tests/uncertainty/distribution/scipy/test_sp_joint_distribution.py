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
# Contributors:
#    INITIAL AUTHORS - initial API and implementation and/or
#                      initial documentation
#        :author:  Matthias De Lozzo
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from numpy import allclose
from numpy import array
from numpy import inf
from numpy.testing import assert_allclose
from scipy.stats import norm

from gemseo.uncertainty.distribution.scipy.joint import SPJointDistribution
from gemseo.uncertainty.distribution.scipy.joint_settings import (
    SPJointDistribution_Settings,
)
from gemseo.uncertainty.distribution.scipy.normal_settings import (
    SPNormalDistribution_Settings,
)
from gemseo.util.testing.helper import assert_exception

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gemseo.uncertainty.distribution.scipy.distribution import SPDistribution


@pytest.fixture(scope="module")
def distribution_settings() -> list[SPNormalDistribution_Settings]:
    """Two normal distribution settingss."""
    return [SPNormalDistribution_Settings(), SPNormalDistribution_Settings()]


@pytest.fixture(scope="module")
def joint_distribution(
    distribution_settings: Sequence[SPDistribution],
) -> SPJointDistribution:
    """The joint probability distribution."""
    return SPJointDistribution(
        SPJointDistribution_Settings(marginal_settings=distribution_settings)
    )


def test_str(joint_distribution) -> None:
    """Check the string representation of the joint probability distribution."""
    assert (
        repr(joint_distribution)
        == str(joint_distribution)
        == (
            "SPJointDistribution("
            "norm(mu=0.0, sigma=1.0), "
            "norm(mu=0.0, sigma=1.0); "
            "IndependentCopula"
            ")"
        )
    )


def test_compute_samples(joint_distribution) -> None:
    assert joint_distribution.compute_samples(3).shape == (3, 2)


def test_compute_cdf(joint_distribution) -> None:
    """The CDF of a joint distribution is the joint CDF, a float."""
    result = joint_distribution.compute_cdf(array([0.0, 0.0]))
    assert type(result) is float
    assert result == pytest.approx(0.25, rel=1e-12)


def test_compute_cdf_wrong_size(joint_distribution, snapshot) -> None:
    """The CDF of a joint distribution rejects a value of the wrong size."""
    with assert_exception(ValueError, snapshot):
        joint_distribution.compute_cdf([0.0])


def test_no_inverse_cdf(joint_distribution) -> None:
    """A joint distribution has no inverse CDF."""
    assert not hasattr(joint_distribution, "compute_inverse_cdf")


def test_transform(joint_distribution) -> None:
    """SciPy has no copula, so the Rosenblatt transform reduces to the marginal CDFs."""
    point = array([0.3, -0.7])
    transformed = joint_distribution.map_to_uniform(point)
    assert_allclose(transformed, norm.cdf(point), rtol=1e-12, atol=0.0)
    assert_allclose(
        joint_distribution.map_from_uniform(transformed), point, rtol=1e-12, atol=0.0
    )


def test_mean(joint_distribution) -> None:
    assert allclose(joint_distribution.mean, array([0.0, 0.0]))


def test_std(joint_distribution) -> None:
    assert allclose(joint_distribution.standard_deviation, array([1.0, 1.0]))


def test_support(joint_distribution) -> None:
    expectation = array([-inf, inf])
    for element in joint_distribution.support:
        assert allclose(element, expectation)


def test_range(joint_distribution) -> None:
    expectation = array([-7.034484, 7.034487])
    for element in joint_distribution.range:
        assert allclose(element, expectation, 1e-3)
