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
r"""Joint probability distribution.

The base class
[BaseJointDistribution][gemseo.uncertainty.distribution.core.base_joint.BaseJointDistribution]
implements the concept of [joint probability distribution](https://en.wikipedia.org/wiki/Joint_probability_distribution).

The joint probability distribution of a set of random variables
is the probability distribution of the random vector
consisting of these random variables.

It takes into account
both the marginal probability distributions of these random variables
and their dependency structure.

A
[BaseJointDistribution][gemseo.uncertainty.distribution.core.base_joint.BaseJointDistribution]
is defined
from a list of
[BaseDistribution][gemseo.uncertainty.distribution.core.base.BaseDistribution]
objects
defining the marginals of the random variables
and a copula defining the dependency structure between them.

Note:
   A copula is a mathematical function used to define the dependence
   between random variables from their cumulative distribution functions.
   [See more](https://en.wikipedia.org/wiki/Copula_(probability_theory)).

By definition, a joint probability distribution is a probability distribution.
Therefore,
[BaseJointDistribution][gemseo.uncertainty.distribution.core.base_joint.BaseJointDistribution]
inherits from the abstract class
[BaseDistribution][gemseo.uncertainty.distribution.core.base.BaseDistribution].

The
[BaseJointDistribution][gemseo.uncertainty.distribution.core.base_joint.BaseJointDistribution]
of a list of given random variables is built
from a list of
[BaseDistribution][gemseo.uncertainty.distribution.core.base.BaseDistribution]
objects
implementing the probability distributions of these variables
and from a copula.

Because
[BaseJointDistribution][gemseo.uncertainty.distribution.core.base_joint.BaseJointDistribution]
inherits from
[BaseDistribution][gemseo.uncertainty.distribution.core.base.BaseDistribution],
we can easily get statistics, such as
[mean][gemseo.uncertainty.distribution.core.base_joint.BaseJointDistribution.mean] and
[standard_deviation][gemseo.uncertainty.distribution.core.base_joint.BaseJointDistribution.standard_deviation].
We can also get the numerical
[range][gemseo.uncertainty.distribution.core.base_joint.BaseJointDistribution.range]
and the mathematical
[support][gemseo.uncertainty.distribution.core.base_joint.BaseJointDistribution.support].

Note:
    We call mathematical *support* the set of values that the random variable
    can take in theory, e.g. $]-\infty,+\infty[$ for a Gaussian variable,
    and numerical *range* the set of values that it can take in practice,
    taking into account the values rounded to zero double precision.
    Both support and range are described in terms of lower and upper bounds

We can also evaluate the joint cumulative distribution function
$F(x)=P(X_1\le x_1,\ldots,X_d\le x_d)$
([compute_cdf()][gemseo.uncertainty.distribution.core.base_joint.BaseJointDistribution.compute_cdf]).
Such a function has no inverse for $d\ge2$.
The cumulative distribution functions and the quantiles of the marginals
are available through the
[marginals][gemseo.uncertainty.distribution.core.base_joint.BaseJointDistribution.marginals]
and their
[compute_cdf()][gemseo.uncertainty.distribution.core.base_univariate.BaseUnivariateDistribution.compute_cdf]
and
[compute_inverse_cdf()][gemseo.uncertainty.distribution.core.base_univariate.BaseUnivariateDistribution.compute_inverse_cdf]
methods.
The inverse Rosenblatt transformation is available through
[map_from_uniform()][gemseo.uncertainty.distribution.core.base_joint.BaseJointDistribution.map_from_uniform].

Lastly, we can compute realizations of the random variable
by means of the
[compute_samples()][gemseo.uncertainty.distribution.core.base_joint.BaseJointDistribution.compute_samples]
method.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar

from numpy import array
from numpy import column_stack

from gemseo.uncertainty.distribution.core.base import BaseDistribution
from gemseo.uncertainty.distribution.factory import distribution_factory
from gemseo.util.typing import RealArray
from gemseo.util.typing import StrKeyMapping

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Sequence

    from gemseo.uncertainty.distribution.core.base_joint_settings import (
        BaseJointDistributionSettings,
    )
    from gemseo.uncertainty.distribution.core.base_univariate import (
        BaseUnivariateDistribution,
    )


class BaseJointDistribution(BaseDistribution[RealArray, StrKeyMapping, Any]):
    r"""The base class for joint probability distributions.

    The joint probability distribution of a random vector $U=(U_1,\ldots,U_d)$
    is characterized by
    the marginal probability distributions
    of $U_1$, $U_1$, ... and $U_d$
    and a copula
    used to describe the dependence between these $d$ random variables.
    """

    settings_class: ClassVar[type[BaseJointDistributionSettings]]

    __marginals: list[BaseUnivariateDistribution]
    """The marginal probability distributions."""

    def __init__(self, settings: BaseJointDistributionSettings) -> None:
        """
        Args:
            settings: The settings of the probability distribution.
        """  # noqa: D205,D212,D415
        self.__marginals = [
            distribution_factory.create_from_settings(settings)
            for settings in settings.marginal_settings
        ]
        super().__init__(settings)

    def __repr__(self) -> str:
        return repr(self.__marginals[0])

    @property
    def marginals(self) -> Sequence[BaseUnivariateDistribution]:
        """The marginal distributions."""
        return self.__marginals

    @property
    def dimension(self) -> int:
        """The dimension of the random space."""
        return len(self.__marginals)

    def _set_bounds(
        self,
        distributions: Iterable[BaseDistribution],
    ) -> None:
        """Set the mathematical and numerical bounds (= support and range).

        Args:
            distributions: The distributions.
        """
        self.math_lower_bound = array([
            distribution.math_lower_bound for distribution in distributions
        ])
        self.math_upper_bound = array([
            distribution.math_upper_bound for distribution in distributions
        ])
        self.num_lower_bound = array([
            distribution.num_lower_bound for distribution in distributions
        ])
        self.num_upper_bound = array([
            distribution.num_upper_bound for distribution in distributions
        ])

    @property
    def range(self) -> RealArray:  # noqa: D102
        return column_stack([self.num_lower_bound, self.num_upper_bound])

    @property
    def support(self) -> RealArray:  # noqa: D102
        return column_stack([self.math_lower_bound, self.math_upper_bound])

    @property
    def mean(self) -> RealArray:  # noqa: D102
        return array([marginal.mean for marginal in self.marginals])

    @property
    def standard_deviation(self) -> RealArray:  # noqa: D102
        return array([marginal.standard_deviation for marginal in self.marginals])

    def compute_samples(  # noqa: D102
        self,
        n_samples: int = 1,
    ) -> RealArray:
        return column_stack([
            marginal.compute_samples(n_samples) for marginal in self.marginals
        ])

    @abstractmethod
    def compute_cdf(self, value: Iterable[float]) -> float:
        r"""Evaluate the cumulative distribution function (CDF).

        The joint CDF $F(x)=P(X_1\le x_1,\ldots,X_d\le x_d)$
        takes the dependence between the components into account.

        Args:
            value: The value of the random vector for which to evaluate the CDF.

        Returns:
            The value of the CDF.

        Raises:
            ValueError: When the size of the value is not the dimension
                of the distribution.
        """

    def _check_value(self, value: Iterable[float]) -> list[float]:
        """Check the size of a value of the random vector.

        Args:
            value: The value of the random vector.

        Returns:
            The components of the value, cast to float.

        Raises:
            ValueError: When the size of the value is not the dimension
                of the distribution.
        """
        # We cast the values to float
        # because OpenTURNS does not support numpy.int32.
        value = [float(value_) for value_ in value]
        if len(value) != self.dimension:
            msg = f"Expected a value of size {self.dimension}; got {len(value)}."
            raise ValueError(msg)

        return value

    def map_to_uniform(self, value: Iterable[float]) -> RealArray:
        r"""Map a realization of the random vector to the unit hypercube.

        This iso-probabilistic transform maps the random vector $U$
        to a random vector with independent components
        uniformly distributed over $[0,1]$,
        taking the dependence between the components of $U$ into account.
        Users are referred to
        [this explanation](https://openturns.github.io/openturns/latest/theory/numerical_methods/rosenblatt_transformation.html)
        in the OpenTurns documentation
        with the only difference being that $\Phi$ is
        the cumulative distribution function of the uniform distribution in this method.

        It is the inverse of
        [map_from_uniform()][gemseo.uncertainty.distribution.core.base_joint.BaseJointDistribution.map_from_uniform].

        Args:
            value: A realization of the random vector.

        Returns:
            The corresponding point in the unit hypercube.
        """
        # The components are independent: they reduce to their marginal CDFs.
        # Subclasses modeling dependence MUST override this method.
        return array([
            marginal.compute_cdf(value_)
            for marginal, value_ in zip(self.marginals, value, strict=True)
        ])

    def map_from_uniform(self, value: Iterable[float]) -> RealArray:
        r"""Map a point of the unit hypercube to a realization of the random vector.

        This iso-probabilistic transform maps a random vector
        with independent components uniformly distributed over $[0,1]$
        to the random vector $U$,
        taking the dependence between the components of $U$ into account.

        It is the inverse of
        [map_to_uniform()][gemseo.uncertainty.distribution.core.base_joint.BaseJointDistribution.map_to_uniform].

        Args:
            value: A point of the unit hypercube.

        Returns:
            The corresponding realization of the random vector.
        """
        # The components are independent: they reduce to their marginal quantiles.
        # Subclasses modeling dependence MUST override this method.
        return array([
            marginal.compute_inverse_cdf(value_)
            for marginal, value_ in zip(self.marginals, value, strict=True)
        ])
