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
"""First-order reliability method (FORM) with multiple design points."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import ClassVar

from openturns import MultiFORM

from gemseo.uncertainty.reliability.openturns.form import OT_FORM
from gemseo.uncertainty.reliability.openturns.multi_form_result import MultiFORMResult
from gemseo.uncertainty.reliability.openturns.multi_form_settings import (
    OT_MultiFORM_Settings,
)

if TYPE_CHECKING:
    from openturns import MultiFORMResult as OTMultiFORMResult

    from gemseo.uncertainty.reliability.openturns.form_settings import OT_FORM_Settings
    from gemseo.uncertainty.reliability.problem import ReliabilityProblem


class OT_MultiFORM(OT_FORM):  # noqa: N801
    """The first-order reliability method (FORM) with multiple design points.

    When OpenTURNS finds a single design point,
    the probability is the one of the corresponding FORM result,
    the reliability index is its generalised reliability index,
    which is negative when the origin of the standard space lies in the event domain,
    and [raw_result][gemseo.uncertainty.reliability.result.ReliabilityResult.raw_result]
    keeps the wrong probability returned by OpenTURNS, -1.
    When it finds none,
    the probability cannot be computed
    and a `ValueError` is raised.
    When it finds several
    and the origin of the standard space lies in the event domain,
    the union of the linearized event domains does not approximate the event domain,
    so a `ValueError` is raised too;
    the complementary event can be used instead,
    as the probability of the event is one minus the probability of its complement.
    """

    settings_class: ClassVar[type[OT_MultiFORM_Settings]] = OT_MultiFORM_Settings

    _algo_class: ClassVar[type[MultiFORM]] = MultiFORM

    _use_multiform_result: ClassVar[bool] = True

    @staticmethod
    def _set_algo_options(algo: MultiFORM, settings: OT_MultiFORM_Settings) -> None:
        algo.setMaximumDesignPointsNumber(settings.max_design_points)

    def _create_multi_form_result(
        self,
        event_name: str,
        problem: ReliabilityProblem,
        result: OTMultiFORMResult,
        settings: OT_FORM_Settings,
    ) -> MultiFORMResult:
        """Create a MultiFORMResult from an OpenTURNS MultiFORMResult.

        Args:
            event_name: The name of the event.
            problem: The reliability problem.
            result: The OpenTURNS MultiFORMResult.
            settings: The settings of the reliability algorithm.

        Returns:
            The MultiFORMResult.

        Raises:
            ValueError: When OpenTURNS finds no design point,
                or when it finds several of them
                and the origin of the standard space lies in the event domain.
        """
        # This override works around openturns/openturns#3451,
        # fixed in OpenTURNS 1.29:
        # remove the single design point and origin checks
        # once GEMSEO requires this version,
        # and keep the no design point check
        # if OpenTURNS still returns -1 without any FORM result.
        ot_form_results = result.getFORMResultCollection()
        if not ot_form_results:
            msg = (
                f"The probability of the event '{event_name}' "
                f"cannot be computed with {self.__class__.__name__} because "
                "no design point was found; "
                "use a sampling algorithm instead."
            )
            raise ValueError(msg)

        if len(ot_form_results) == 1:
            # `ot.MultiFORM` returns a wrong probability, -1,
            # when it finds a single design point.
            form_result = self._create_form_result(
                event_name, problem, ot_form_results[0], settings
            )
            return MultiFORMResult(
                name=event_name,
                probability=form_result.probability,
                raw_result=result,
                reliability_index=ot_form_results[0].getGeneralisedReliabilityIndex(),
                form_results=(form_result,),
            )

        if any(
            ot_form_result.getIsStandardPointOriginInFailureSpace()
            for ot_form_result in ot_form_results
        ):
            msg = (
                f"The probability of the event '{event_name}' "
                f"cannot be computed with {self.__class__.__name__} because "
                "the origin of the standard space lies in the event domain; "
                f"use {self.__class__.__name__} on the complementary event "
                "and take one minus its probability, "
                "or a sampling algorithm."
            )
            raise ValueError(msg)

        return super()._create_multi_form_result(event_name, problem, result, settings)
