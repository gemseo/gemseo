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
"""First-order reliability method (FORM) for an intersection of events."""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from typing import TYPE_CHECKING
from typing import ClassVar
from typing import Final
from typing import cast

from numpy import array
from numpy import linalg
from openturns import SystemFORM

from gemseo.uncertainty.reliability.openturns._event_normalization import (
    greater_comparators,
)
from gemseo.uncertainty.reliability.openturns._event_normalization import (
    normalize_intersections,
)
from gemseo.uncertainty.reliability.openturns.base_form import BaseOTFORM
from gemseo.uncertainty.reliability.openturns.system_form_settings import (
    OT_SystemFORM_Settings,
)
from gemseo.util._compatibility.openturns import (
    system_form_ignores_non_positive_indices,
)

if TYPE_CHECKING:
    from openturns import Analytical
    from openturns import MultiFORMResult as OTMultiFORMResult

    from gemseo.uncertainty.reliability.event import Event
    from gemseo.uncertainty.reliability.openturns.multi_form_result import (
        MultiFORMResult,
    )
    from gemseo.uncertainty.reliability.problem import ReliabilityProblem

_collinear_error_fragment: Final[str] = (
    "delta=rho12^2+rho13^2+rho23^2-2*rho12*rho13*rho23"
)
"""The fragment of the OpenTURNS error raised for a singular correlation matrix.

For an intersection of three elementary events,
`ot.SystemFORM` computes a trivariate normal probability
with the algorithm of A. Genz,
"Numerical computation of rectangular bivariate and trivariate normal
and t probabilities",
Statistics and Computing 14 (2004) 251-260,
https://doi.org/10.1023/B:STCO.0000035304.20635.31.
Its correlation matrix `R` is the Gram matrix
of the unit directions of the design points,
i.e. of the unit normals of the linearized limit states,
so it is positive semidefinite
and `delta = 1 - det R`,
which is `rho12^2+rho13^2+rho23^2-2*rho12*rho13*rho23`,
is at most 1.
OpenTURNS checks `delta <= 1`, i.e. `det R >= 0`
(https://github.com/openturns/openturns/blob/ab675309b0e8ebe62713b96f5b82b77fe3135599/lib/src/Uncertainty/Distribution/Normal3DCDF.cxx#L124).
This check fails, and `ot.SystemFORM` raises this error,
only when rounding makes `R` look indefinite,
i.e. when `det R` is about 0 because the three normals are linearly dependent,
e.g. coplanar.
The `ValueError` raised from this error catches some singular cases, not all of them:
when rounding keeps `det R >= 0`,
or for an intersection of more than three elementary events,
which OpenTURNS computes without this check,
the analysis returns a probability without any error,
and this probability may be wrong
(https://gitlab.com/gemseo/dev/gemseo/-/issues/2080).
"""


_correlation_tolerance: Final[float] = 1e-3
"""The absolute correlation above which two elementary events are correlated.

Ignoring a correlation smaller than this one
changes the probability of the intersection of two elementary events
by less than its value divided by 2*pi, i.e. by about 1.6e-4,
which is the order of the numerical error on the design points.
"""


class OT_SystemFORM(BaseOTFORM):  # noqa: N801
    """The first-order reliability method (FORM) for a combination of events.

    With openturns 1.28,
    the analysis of a combination of events raises a `ValueError`
    when an elementary event with a non-positive reliability index,
    i.e. a probability greater than or equal to 0.5,
    is correlated with another elementary event or used twice,
    because this version of `ot.SystemFORM` ignores the correlations
    of such an elementary event
    and so computes a wrong probability.
    Use a sampling algorithm or openturns 1.27 instead.
    """

    settings_class: ClassVar[type[OT_SystemFORM_Settings]] = OT_SystemFORM_Settings

    _algo_class: ClassVar[type[SystemFORM]] = SystemFORM

    support_elementary_event_combinations: ClassVar[bool] = True

    def _create_result(  # noqa: D102
        self,
        event_name: str,
        problem: ReliabilityProblem,
        result: OTMultiFORMResult,
        settings: OT_SystemFORM_Settings,
    ) -> MultiFORMResult:
        return self._create_multi_form_result(event_name, problem, result, settings)

    def _run_ot_algo(self, algo: Analytical, event_name: str) -> None:
        """Run the OpenTURNS algorithm.

        Args:
            algo: The OpenTURNS algorithm.
            event_name: The name of the event.

        Raises:
            ValueError: When the normals of the linearized limit states
                of three elementary events are linearly dependent,
                so that their correlation matrix is singular
                and rounding makes it look indefinite.
        """
        try:
            super()._run_ot_algo(algo, event_name)
        except TypeError as error:
            if _collinear_error_fragment not in str(error):
                raise

            msg = (
                f"The probability of the event '{event_name}' "
                f"cannot be computed with {self.__class__.__name__} because "
                "the normals of the linearized limit states "
                "of three of its elementary events are linearly dependent, "
                "so their correlation matrix is singular."
            )
            raise ValueError(msg) from error

    def _execute(
        self,
        event_name: str,
        problem: ReliabilityProblem,
        settings: OT_SystemFORM_Settings,
    ) -> MultiFORMResult:
        """Estimate the probability of an event.

        Args:
            event_name: The name of the event.
            problem: The reliability analysis problem.
            settings: The settings of the algorithm.

        Returns:
            The result of the reliability analysis.

        Raises:
            ValueError: When `ot.SystemFORM` ignores the correlations
                of the elementary events with a non-positive reliability index
                and one of them is correlated with another elementary event
                or used more than once.
        """
        result = cast(
            "MultiFORMResult", super()._execute(event_name, problem, settings)
        )
        event = problem.name_to_event[event_name]
        if (
            system_form_ignores_non_positive_indices
            and event.is_combination
            and (
                self.__has_correlated_non_positive_index(result.raw_result)
                or self.__has_repeated_non_positive_index(event, result.raw_result)
            )
        ):
            msg = (
                f"The probability of the event '{event_name}' "
                f"cannot be computed with {self.__class__.__name__}, "
                "because one of its elementary events has "
                "a non-positive reliability index, "
                "i.e. a failure domain containing the origin of the standard space, "
                "and is correlated with another elementary event or used twice: "
                "the installed version of openturns ignores the correlations "
                "of such an elementary event in ot.SystemFORM "
                "and so computes a wrong probability. "
                "Use a sampling algorithm or openturns 1.27 instead."
            )
            raise ValueError(msg)

        return result

    @staticmethod
    def __has_correlated_non_positive_index(result: OTMultiFORMResult) -> bool:
        """Check whether an elementary event with a non-positive index is correlated.

        Args:
            result: The result of `ot.SystemFORM`,
                with one FORM result per distinct elementary event.

        Returns:
            Whether an elementary event with a non-positive reliability index
            is correlated with another elementary event,
            the correlation of two elementary events being the dot product
            of the unit directions of their design points.
        """
        directions = []
        are_non_positive = []
        for form_result in result.getFORMResultCollection():
            index = form_result.getGeneralisedReliabilityIndex()
            design_point = array(form_result.getStandardSpaceDesignPoint())
            norm = linalg.norm(design_point)
            if not norm:
                # The direction of a design point at the origin is unknown,
                # so this elementary event may be correlated with any other.
                return len(result.getFORMResultCollection()) > 1
            directions.append(design_point / norm)
            are_non_positive.append(index <= 0.0)

        correlations = abs(array(directions) @ array(directions).T)
        return any(
            (are_non_positive[i] or are_non_positive[j])
            and correlations[i, j] > _correlation_tolerance
            for i, j in combinations(range(len(directions)), 2)
        )

    @staticmethod
    def __has_repeated_non_positive_index(
        event: Event, result: OTMultiFORMResult
    ) -> bool:
        """Check whether an elementary event with a non-positive index is repeated.

        `ot.SystemFORM` intersects the elementary events of different branches
        of the union,
        so an elementary event used twice is correlated with itself.

        Args:
            event: The event.
            result: The result of `ot.SystemFORM`,
                with one FORM result per distinct elementary event,
                in the order of their first appearance in the event.

        Returns:
            Whether an elementary event used more than once in the event,
            on the same side of the same limit state,
            has a failure domain containing the origin of the standard space,
            i.e. a non-positive reliability index.
        """
        counter = Counter(
            (
                elementary_event.function,
                elementary_event.threshold,
                elementary_event.comparator in greater_comparators,
            )
            for intersection in normalize_intersections(event)
            for elementary_event in intersection
        )
        # The threshold events are shared by the elementary events
        # with the same limit state, in the order of their first appearance,
        # which is the order of the FORM results.
        form_results = result.getFORMResultCollection()
        return any(
            count > 1 and form_result.getGeneralisedReliabilityIndex() <= 0.0
            for form_result, count in zip(form_results, counter.values(), strict=True)
        )
