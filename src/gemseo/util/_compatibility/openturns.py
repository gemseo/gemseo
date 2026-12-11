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
"""Compatibility between different versions of openturns."""

from __future__ import annotations

from importlib.metadata import version
from typing import TYPE_CHECKING
from typing import Final

from packaging.version import parse as parse_version

if TYPE_CHECKING:
    from packaging.version import Version

ot_version: Final[Version] = parse_version(version("openturns"))

_ot_1_28: Final[Version] = parse_version("1.28")

system_form_ignores_non_positive_indices: Final[bool] = (
    _ot_1_28 <= ot_version < parse_version("1.29")
)
"""Whether `ot.SystemFORM` ignores the correlations of some elementary events.

openturns 1.28 `ot.SystemFORM` replaces the unit direction of the design point
of an elementary event with a non-positive generalised reliability index
by the zero vector,
and so computes the probability of an intersection
as if this event were independent of the others.

This bug is
[openturns#3444](https://github.com/openturns/openturns/issues/3444),
milestoned 1.29.
The flag is false from 1.29 on,
so that the tests depending on it check the fix
when the upper bound of openturns is raised.
"""

student_copula_cdf_fails_from_dimension_4: Final[bool] = ot_version < _ot_1_28
"""Whether OpenTURNS fails to evaluate the CDF of a Student copula from dimension 4.

openturns 1.27 takes minutes in dimension 4
and returns 0 from dimension 5.
openturns 1.28 evaluates it by a quasi-Monte Carlo method (Genz algorithm).
"""

sobol_sequence_has_scrambling: Final[bool] = ot_version >= _ot_1_28
"""Whether `ot.SobolSequence` has the `setScrambling()` method (multi-digit scrambling).

openturns 1.28 adds the scrambling `"MULTIDIGIT"` to the Sobol' sequence.
"""

if ot_version >= _ot_1_28:
    from openturns import UniVariateDistributionPolynomialFactory

    distribution_polynomial_factory_class = UniVariateDistributionPolynomialFactory
    """The OpenTURNS class building the orthonormal polynomials of a distribution."""
else:
    from openturns import StandardDistributionPolynomialFactory

    distribution_polynomial_factory_class = StandardDistributionPolynomialFactory
    """The OpenTURNS class building the orthonormal polynomials of a distribution."""


def __getattr__(name: str) -> type:
    """Resolve the names moved out of this module.

    The pre-release 7.0.0rc0 defined `GaussianProcessRegressionResult` here,
    and the models saved with this version refer to it,
    so this function keeps them loadable.

    Args:
        name: The name of the attribute.

    Returns:
        The class `GaussianProcessRegressionResult`.

    Raises:
        AttributeError: When the name is not `GaussianProcessRegressionResult`.
    """
    if name == "GaussianProcessRegressionResult":
        from gemseo.machine_learning.regression.model._gaussian_process_regression_result import (  # noqa: E501
            GaussianProcessRegressionResult,
        )

        return GaussianProcessRegressionResult

    msg = f"module '{__name__}' has no attribute '{name}'"
    raise AttributeError(msg)
