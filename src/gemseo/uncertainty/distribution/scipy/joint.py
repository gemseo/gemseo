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
#    INITIAL AUTHORS - initial API and implementation and/or initial
#                           documentation
#        :author: Matthias De Lozzo
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
"""The SciPy-based joint probability distribution.

[SPJointDistribution][gemseo.uncertainty.distribution.scipy.joint.SPJointDistribution]
is a
[BaseJointDistribution][gemseo.uncertainty.distribution.core.base_joint.BaseJointDistribution]
based on the [SciPy](https://docs.scipy.org/doc/scipy/tutorial/stats.html) library.

Warning:
   For the moment,
   there is no copula that can be used with
   [SPJointDistribution][gemseo.uncertainty.distribution.scipy.joint.SPJointDistribution];
   if you want to introduce dependency between random variables,
   please consider
   [OTJointDistribution][gemseo.uncertainty.distribution.openturns.joint.OTJointDistribution].
"""

from __future__ import annotations

from math import prod
from typing import TYPE_CHECKING
from typing import ClassVar

from gemseo.uncertainty.distribution.core.base_joint import BaseJointDistribution
from gemseo.uncertainty.distribution.scipy.joint_settings import (
    SPJointDistribution_Settings,
)
from gemseo.util.string import pretty_repr

if TYPE_CHECKING:
    from collections.abc import Iterable


class SPJointDistribution(BaseJointDistribution):
    """The SciPy-based joint probability distribution."""

    settings_class: ClassVar[type[SPJointDistribution_Settings]] = (
        SPJointDistribution_Settings
    )

    def __repr__(self) -> str:
        if len(self._settings.marginal_settings) == 1:
            return super().__repr__()

        return (
            f"{self.__class__.__name__}"
            f"({pretty_repr(self.marginals, sort=False, use_and=False)}; "
            f"IndependentCopula)"
        )

    def _create_distribution(self, settings: SPJointDistribution_Settings) -> None:
        self.distribution = self.marginals
        self._set_bounds(self.marginals)

    def compute_cdf(self, value: Iterable[float]) -> float:
        """Evaluate the cumulative distribution function (CDF).

        The components being independent,
        the joint CDF is the product of the marginal CDFs.

        Args:
            value: The value of the random vector for which to evaluate the CDF.

        Returns:
            The value of the CDF.

        Raises:
            ValueError: When the size of the value is not the dimension
                of the distribution.
        """
        value = self._check_value(value)
        return float(
            prod(
                marginal.compute_cdf(value_)
                for marginal, value_ in zip(self.marginals, value, strict=True)
            )
        )
