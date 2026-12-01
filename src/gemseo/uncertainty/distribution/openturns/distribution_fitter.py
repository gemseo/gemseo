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
"""Fitting a probability distribution to data using the OpenTURNS library."""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar
from typing import Final

import openturns as ots
from openturns import DistributionFactory
from openturns import FittingTest
from openturns import Sample

from gemseo.uncertainty.distribution.core.base_fitter import BaseDistributionFitter
from gemseo.uncertainty.distribution.openturns.distribution import OTDistribution
from gemseo.uncertainty.distribution.openturns.distribution_settings import (
    OTDistribution_Settings,
)
from gemseo.util.string import convert_camel_case_to_screaming_snake_case

if TYPE_CHECKING:
    from openturns import TestResult

    from gemseo.util.typing import RealArray
    from gemseo.util.typing import StrKeyMapping


def _get_ot_distribution_factories() -> dict[str, type[DistributionFactory]]:
    """Return the OpenTURNS distribution factories.

    Returns:
        The mapping from the distributions to their factories.
    """
    distribution_name_to_ot_factory = {}
    for ot_factory in DistributionFactory.GetContinuousUniVariateFactories():
        # Since openturns 1.28,
        # this list includes factories of openturns.experimental,
        # e.g. InverseGammaFactory,
        # which are skipped as they are not in openturns.
        # Unless openturns.experimental is imported,
        # their implementation is a raw SWIG object without getClassName(),
        # so the class name is read from str(), which works for any factory.
        factory_class_name = str(ot_factory)
        factory_class = getattr(ots, factory_class_name, None)
        if factory_class is not None and factory_class_name != "SmoothedUniformFactory":
            distribution_name = factory_class_name.split("Factory")[0]
            distribution_name_to_ot_factory[distribution_name] = factory_class

    return distribution_name_to_ot_factory


class OTDistributionFitter(BaseDistributionFitter[OTDistribution]):
    """Fit a probability distribution to data using the OpenTURNS library."""

    _ot_distribution_names_to_ot_factories: Final[
        dict[str, type[DistributionFactory]]
    ] = _get_ot_distribution_factories()

    DistributionName: ClassVar[StrEnum] = StrEnum(
        "DistributionName",
        {
            convert_camel_case_to_screaming_snake_case(name): name
            for name in sorted(_ot_distribution_names_to_ot_factories.keys())
        },
    )

    FittingCriterion: ClassVar[StrEnum] = StrEnum(
        "FittingCriterion",
        {"BIC": "BIC", "CHI_SQUARED": "ChiSquared", "KOLMOGOROV": "Kolmogorov"},
    )

    default_fitting_criterion: ClassVar[FittingCriterion] = FittingCriterion.BIC

    _criteria_to_wrapped_objects: ClassVar[dict[FittingCriterion, FittingTest]] = {
        FittingCriterion.BIC: FittingTest.BIC,
        FittingCriterion.CHI_SQUARED: FittingTest.ChiSquared,
        FittingCriterion.KOLMOGOROV: FittingTest.Kolmogorov,
    }

    SignificanceTest: ClassVar[StrEnum] = StrEnum(
        "SignificanceTest",
        {"CHI_SQUARED": "ChiSquared", "KOLMOGOROV": "Kolmogorov"},
    )

    _fitting_criteria_to_minimize: ClassVar[set[FittingCriterion]] = {
        FittingCriterion.BIC
    }

    @BaseDistributionFitter.data.setter
    def data(self, data_: RealArray) -> None:  # noqa: D102
        self._data = data_
        self._samples = Sample(data_.reshape((-1, 1)))

    def fit(  # noqa: D102
        self,
        distribution: DistributionName,
    ) -> OTDistribution:
        ot_factory = self._ot_distribution_names_to_ot_factories[distribution]
        fitted_distribution = ot_factory().build(self._samples)
        return OTDistribution(
            OTDistribution_Settings(
                interfaced_distribution=distribution,
                parameters=fitted_distribution.getParameter(),
            )
        )

    def _compute_measure(
        self,
        distribution: OTDistribution | DistributionName,
        criterion: FittingCriterion,
        level: float,
    ) -> Any:
        if not isinstance(distribution, OTDistribution):
            distribution = self.fit(distribution)

        openturns_distribution = distribution.distribution
        openturns_test = self._criteria_to_wrapped_objects[criterion]
        if criterion in {t.value for t in self.SignificanceTest}:
            return openturns_test(self._samples, openturns_distribution, level)

        return openturns_test(self._samples, openturns_distribution)

    @staticmethod
    def _format_significance_test_goodness_of_fit(
        result: TestResult, level: float
    ) -> tuple[bool, StrKeyMapping]:
        return result.getBinaryQualityMeasure(), {
            "p-value": result.getPValue(),
            "statistics": result.getStatistic(),
            "level": level,
        }
