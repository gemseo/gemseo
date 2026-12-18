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
#                         documentation
#        :author: Syver Doving Agdestein
#        :author: Matthias De Lozzo
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
"""This module contains a class to select a machine learning model from a list.

Machine learning is used to find relations or underlying structures in data.
There is however no model that is universally better than the others
for an arbitrary problem.

Provided a quality measure,
one can thus compare the performances of different machine learning models.

This process can be easily performed
using the class
[MLModelSelection][gemseo.machine_learning.selection.MLModelSelection].

A machine learning model is built using a set of (hyper)parameters,
before the learning takes place.
In order to choose the best hyperparameters,
a simple grid search over different values may be sufficient.
The [MLModelSelection][gemseo.machine_learning.selection.MLModelSelection] does
this.
It can also perform a more advanced form of optimization
than a simple grid search over predefined values,
using the class
[MLModelCalibration][gemseo.machine_learning.calibration.MLModelCalibration].

See Also:
   [gemseo.machine_learning.core.model.base_ml_model][gemseo.machine_learning.core.model.base_ml_model]
   [gemseo.machine_learning.calibration][gemseo.machine_learning.calibration]
"""

from __future__ import annotations

from itertools import product
from math import prod
from typing import TYPE_CHECKING
from typing import Any

from gemseo.machine_learning.calibration import MLModelCalibration
from gemseo.machine_learning.core.model.factory import ml_model_factory
from gemseo.machine_learning.core.quality.base_ml_model_quality import (
    BaseMLModelQuality,
)
from gemseo.machine_learning.core.quality.factory import MLModelQualityFactory

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Sequence

    from gemseo.core.algorithm.base_driver_settings import BaseDriverSettings
    from gemseo.dataset.dataset import Dataset
    from gemseo.machine_learning.core.model.base_ml_model import BaseMLModel
    from gemseo.machine_learning.core.model.base_ml_model_settings import (
        BaseMLModelSettings,
    )
    from gemseo.machine_learning.core.model.factory import MLModelFactory
    from gemseo.machine_learning.core.quality.base_ml_model_quality import (
        OptionType as MeasureOptionType,
    )
    from gemseo.space.design import DesignSpace


class MLModelSelection:
    """Machine learning model selector."""

    dataset: Dataset
    """The training dataset."""

    measure: type[BaseMLModelQuality]
    """The name of a quality measure to measure the quality of the machine learning
    models."""

    measure_options: dict[str, int | Dataset]
    """The options for the method to evaluate the quality measure."""

    factory: MLModelFactory
    """The factory used for the instantiation of machine learning models."""

    candidates: list[tuple[BaseMLModel, float]]
    """The candidate machine learning models, after possible calibration, and their
    quality measures."""

    def __init__(
        self,
        dataset: Dataset,
        measure: str | type[BaseMLModelQuality],
        measure_evaluation_method_name: BaseMLModelQuality.EvaluationMethod = BaseMLModelQuality.EvaluationMethod.LEARN,  # noqa: E501
        samples: Sequence[int] = (),
        **measure_options: MeasureOptionType,
    ) -> None:
        """
        Args:
            dataset: The training dataset.
            measure: The name of a quality measure
                to measure the quality of the machine learning models.
            measure_evaluation_method_name: The name of the method
                to evaluate the quality measure.
            samples: The indices of the learning samples to consider.
                Other indices are neither used for training nor for testing.
                If empty, use all the samples.
            **measure_options: The options for the method
                to evaluate the quality measure.
                The option 'multioutput' will be set to False.

        Raises:
            ValueError: If the unsupported "multioutput" option is enabled.
        """  # noqa: D205 D212
        self.dataset = dataset
        if isinstance(measure, str):
            self.measure = MLModelQualityFactory().get_class(measure)
        else:
            self.measure = measure

        self.__measure_evaluation_method_name = measure_evaluation_method_name
        self.measure_options = dict(samples=samples, **measure_options)
        self.factory = ml_model_factory

        self.candidates = []

        if self.measure_options.get("multioutput", False):
            msg = (
                "MLModelSelection does not support multioutput; "
                "the measure shall return one value."
            )
            raise ValueError(msg)
        self.measure_options["multioutput"] = False

    def add_candidate(
        self,
        settings: BaseMLModelSettings,
        calibration_space: DesignSpace | None = None,
        calibration_settings: BaseDriverSettings | None = None,
        **settings_catalogs: Iterable[Any],
    ) -> None:
        """Add a machine learning model candidate.

        Args:
            settings: The settings of the machine learning model candidate.
            calibration_space: The space defining the settings to calibrate, if any.
            calibration_settings: The settings of the driver for calibration.
            **settings_catalogs: The catalogs of settings.
                Unlike the settings to calibrate,
                these settings are optimized using a grid search over the catalogs.

        Raises:
            ValueError: If no model can be selected,
                because a catalog is empty
                or the quality is not a finite number at any point of the grid.
        """
        # A catalog can be a one-shot iterable.
        catalogs = {name: tuple(catalog) for name, catalog in settings_catalogs.items()}
        empty_catalogs = [name for name, catalog in catalogs.items() if not catalog]
        if empty_catalogs:
            msg = (
                f"No model can be selected from {settings.__class__.__name__}: "
                "each catalog of settings must contain at least one value "
                f"but the following ones are empty: {empty_catalogs}."
            )
            raise ValueError(msg)

        # Set initial quality to the worst possible value
        quality = float("inf") if self.measure.smaller_is_better else -float("inf")
        model = None

        for prodvalues in product(*catalogs.values()):
            point_settings = settings.model_copy()
            for key, value in zip(catalogs, prodvalues, strict=True):
                setattr(point_settings, key, value)
            if calibration_space:
                ml_model_calibration = MLModelCalibration(
                    point_settings,
                    self.dataset,
                    calibration_space,
                    self.measure,
                    measure_evaluation_method_name=self.__measure_evaluation_method_name,
                    measure_options=self.measure_options,
                )
                ml_model_calibration.execute(calibration_settings)
                model_new = ml_model_calibration.optimal_model
                quality_new = ml_model_calibration.optimal_criterion
            else:
                model_new = self.factory.create_from_settings(
                    point_settings, self.dataset
                )
                quality_measurer = self.measure(model_new)
                compute_quality_measure = getattr(
                    quality_measurer,
                    quality_measurer.EvaluationFunctionName[
                        self.__measure_evaluation_method_name
                    ],
                )
                quality_new = compute_quality_measure(**self.measure_options)

            if self.measure.is_better(quality_new, quality):
                model = model_new
                quality = quality_new

        if model is None:
            n_points = prod(len(catalog) for catalog in catalogs.values())
            msg = (
                f"No model can be selected from {settings.__class__.__name__}: "
                "the quality must be a finite number "
                "for at least one point of the grid but it is not for any of them "
                f"(number of points: {n_points})."
            )
            raise ValueError(msg)

        self.candidates.append((model, quality))

    def select(
        self,
        return_quality: bool = False,
    ) -> BaseMLModel | tuple[BaseMLModel, float]:
        """Select the best model.

        The model is chosen through a grid search
        over candidates and their options,
        as well as an eventual optimization over the parameters
        in the calibration space.

        Args:
            return_quality: Whether to return the quality of the best model.

        Returns:
            The best model and its quality if required.
        """
        candidate = self.candidates[0]
        for new_candidate in self.candidates[1:]:
            if self.measure.is_better(new_candidate[1], candidate[1]):
                candidate = new_candidate

        if return_quality:
            return candidate

        return candidate[0]
