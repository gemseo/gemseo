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
"""Base class for the first-order reliability method (FORM) algorithms."""

from __future__ import annotations

from abc import abstractmethod
from types import MappingProxyType
from typing import TYPE_CHECKING
from typing import ClassVar

from numpy import array
from openturns import AbdoRackwitz
from openturns import AnalyticalResult
from openturns import Cobyla
from openturns import NearestPointProblem
from openturns import NLopt
from openturns import OptimizationAlgorithmImplementation
from openturns import Point

from gemseo.uncertainty.reliability.openturns.base import BaseOTReliabilityAlgorithm
from gemseo.uncertainty.reliability.openturns.form_result import MPFP
from gemseo.uncertainty.reliability.openturns.form_result import FORMResult
from gemseo.uncertainty.reliability.openturns.form_result import ImportanceFactors
from gemseo.uncertainty.reliability.openturns.multi_form_result import MultiFORMResult
from gemseo.uncertainty.reliability.openturns.optimizer import BaseOTOptimizer

if TYPE_CHECKING:
    from collections.abc import Mapping

    from openturns import Analytical
    from openturns import FORMResult as OTFORMResult
    from openturns import MultiFORMResult as OTMultiFORMResult

    from gemseo.uncertainty.reliability.openturns.base_form_settings import (
        BaseOTFORMSettings,
    )
    from gemseo.uncertainty.reliability.problem import ReliabilityProblem


class BaseOTFORM(BaseOTReliabilityAlgorithm):
    """The base class for the first-order reliability method (FORM) algorithms."""

    __names_to_classes: ClassVar[
        Mapping[str, type[OptimizationAlgorithmImplementation]]
    ] = MappingProxyType({
        "OTAbdoRackwitz": AbdoRackwitz,
        "OTCobyla": Cobyla,
        "OTNLopt": NLopt,
    })
    """The map from the name of an optimization algorithm to its class."""

    def _execute(
        self,
        event_name: str,
        problem: ReliabilityProblem,
        settings: BaseOTFORMSettings,
    ) -> FORMResult | MultiFORMResult:
        opt_settings = settings.optimizer
        opt_class = self.__names_to_classes[opt_settings.__class__.__name__]
        ot_settings = opt_settings.model_dump(exclude=set(BaseOTOptimizer.model_fields))
        opt = opt_class(NearestPointProblem(), *ot_settings.values())
        opt.setMaximumAbsoluteError(opt_settings.maximum_absolute_error)
        opt.setMaximumCallsNumber(opt_settings.maximum_calls_number)
        opt.setMaximumConstraintError(opt_settings.maximum_constraint_error)
        opt.setMaximumIterationNumber(opt_settings.maximum_iteration_number)
        opt.setMaximumRelativeError(opt_settings.maximum_relative_error)
        opt.setMaximumResidualError(opt_settings.maximum_residual_error)
        opt.setMaximumTimeDuration(opt_settings.maximum_time_duration)
        opt.setStartingPoint(Point(problem.input_space.variables.distribution.mean))

        ot_event = self._create_ot_event(event_name, problem)

        algo = self._algo_class(opt, ot_event)
        self._set_algo_options(algo, settings)
        self._run_ot_algo(algo, event_name)

        return self._create_result(event_name, problem, algo.getResult(), settings)

    @abstractmethod
    def _create_result(
        self,
        event_name: str,
        problem: ReliabilityProblem,
        result: OTFORMResult | OTMultiFORMResult,
        settings: BaseOTFORMSettings,
    ) -> FORMResult | MultiFORMResult:
        """Create a reliability result from an OpenTURNS result.

        Args:
            event_name: The name of the event.
            problem: The reliability problem.
            result: The OpenTURNS result.
            settings: The settings of the reliability algorithm.

        Returns:
            The reliability result.
        """

    def _run_ot_algo(self, algo: Analytical, event_name: str) -> None:
        """Run the OpenTURNS algorithm.

        Args:
            algo: The OpenTURNS algorithm.
            event_name: The name of the event.
        """
        algo.run()

    def _create_form_result(
        self,
        event_name: str,
        problem: ReliabilityProblem,
        result: OTFORMResult,
        settings: BaseOTFORMSettings,
    ) -> FORMResult:
        """Create a FORMResult from an OpenTURNS FORMResult.

        Args:
            event_name: The name of the event.
            problem: The reliability problem.
            result: The OpenTURNS FORMResult.
            settings: The settings of the reliability algorithm.

        Returns:
            The FORMResult.
        """
        physical_mpfp = array(result.getPhysicalSpaceDesignPoint())
        standard_mpfp = array(result.getStandardSpaceDesignPoint())
        convert_array_to_dict = problem.input_space.convert_array_to_dict
        design_point = MPFP(
            physical=physical_mpfp,
            standard=standard_mpfp,
            physical_as_dict=convert_array_to_dict(physical_mpfp),
            standard_as_dict=convert_array_to_dict(standard_mpfp),
        )
        classical = array(result.getImportanceFactors(AnalyticalResult.CLASSICAL))
        elliptical = array(result.getImportanceFactors(AnalyticalResult.ELLIPTICAL))
        physical = array(result.getImportanceFactors(AnalyticalResult.PHYSICAL))
        importance_factors = ImportanceFactors(
            classical=classical,
            classical_as_dict=convert_array_to_dict(classical),
            elliptical=elliptical,
            elliptical_as_dict=convert_array_to_dict(elliptical),
            physical=physical,
            physical_as_dict=convert_array_to_dict(physical),
        )
        return FORMResult(
            design_point=design_point,
            importance_factors=importance_factors,
            name=event_name,
            probability=self._extract_probability(result, settings),
            raw_result=result,
            reliability_index=result.getHasoferReliabilityIndex(),
        )

    def _create_multi_form_result(
        self,
        event_name: str,
        problem: ReliabilityProblem,
        result: OTMultiFORMResult,
        settings: BaseOTFORMSettings,
    ) -> MultiFORMResult:
        """Create a MultiFORMResult from an OpenTURNS MultiFORMResult.

        Args:
            event_name: The name of the event.
            problem: The reliability problem.
            result: The OpenTURNS MultiFORMResult.
            settings: The settings of the reliability algorithm.

        Returns:
            The MultiFORMResult.
        """
        return MultiFORMResult(
            name=event_name,
            probability=self._extract_probability(result, settings),
            raw_result=result,
            reliability_index=result.getGeneralisedReliabilityIndex(),
            form_results=tuple(
                self._create_form_result(event_name, problem, form_result, settings)
                for form_result in result.getFORMResultCollection()
            ),
        )

    @staticmethod
    def _set_algo_options(algo: Analytical, settings: BaseOTFORMSettings) -> None:
        """Set the options of the OpenTURNS algorithm.

        Args:
            algo: The OpenTURNS algorithm.
            settings: The settings of the reliability algorithm.
        """

    @staticmethod
    def _extract_probability(
        result: OTFORMResult | OTMultiFORMResult, settings: BaseOTFORMSettings
    ) -> float:
        """Get the probability from an OpenTURNS result.

        Args:
            result: The OpenTURNS result.
            settings: The settings of the reliability algorithm.

        Returns:
            The probability.
        """
        return result.getEventProbability()
