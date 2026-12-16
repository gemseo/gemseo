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
#        :author: Matthias De Lozzo
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
"""Surrogate discipline."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
from typing import Any

from gemseo.core.discipline import Discipline
from gemseo.machine_learning.regression.core.base_regressor import BaseRegressor
from gemseo.machine_learning.regression.model.factory import regressor_factory
from gemseo.machine_learning.regression.quality.factory import regressor_quality_factory
from gemseo.post.machine_learning.ml_regressor_quality_viewer import (
    MLRegressorQualityViewer,
)
from gemseo.util.string import MultiLineString
from gemseo.util.string import pretty_str

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Mapping

    from numpy import ndarray

    from gemseo.dataset.io_dataset import IODataset
    from gemseo.machine_learning.core.model.base_ml_model import TransformerType
    from gemseo.machine_learning.regression.core.base_regressor_quality import (
        BaseRegressorQuality,
    )
    from gemseo.machine_learning.regression.core.base_regressor_settings import (
        BaseRegressorSettings,
    )
    from gemseo.util.typing import StrKeyMapping

logger = logging.getLogger(__name__)


class SurrogateDiscipline(Discipline):
    """A surrogate model used as a discipline.

    This discipline is based on a regressor.
    The default input values correspond to
    the average of the input values used to train the regressor,
    or to the first label for a categorical input variable.

    The outputs are not differentiated
    with respect to the categorical input variables,
    whose labels have no order:
    the Jacobian has no block for them,
    even when computing the Jacobians with respect to all the inputs,
    and they must be left out of the input names
    when checking the Jacobian.
    The regressor sets these derivatives to zero by convention,
    but the discipline leaves them out.
    """

    regressor: BaseRegressor
    """The regression model called by the surrogate discipline."""

    def __init__(
        self,
        regressor: BaseRegressor,
        name: str = "",
    ) -> None:
        """
        Args:
            regressor: A regression model.
            name: The name of the discipline.
                If empty,
                the name will concatenate
                the short name of the regression model
                and the name of the training dataset.
        """  # noqa: D205, D212, D415
        self.regressor = regressor
        if not self.regressor.is_trained:
            self.regressor.learn()

        if not name:
            name = f"{self.regressor.short_name}_{self.regressor.learning_set.name}"

        super().__init__(name)
        self.io.input_grammar.update_from_names(self.regressor.input_names)
        self.io.output_grammar.update_from_names(self.regressor.output_names)
        # A discipline reads a categorical variable as a label.
        self.io.input_grammar.defaults = {
            name: (
                self.regressor._categorical_inputs[name].decode(value)
                if name in self.regressor._categorical_inputs
                else value
            )
            for name, value in self.regressor.input_space_center.items()
        }
        numeric_input_names = self.__get_numeric_input_names(self.io.input_grammar)
        if numeric_input_names:
            self.add_differentiated_inputs(numeric_input_names)

        self.add_differentiated_outputs()
        try:
            self.regressor.predict_jacobian(self.io.input_grammar.defaults)
            self.linearization_mode = self.LinearizationMode.AUTO
        except NotImplementedError:
            self.linearization_mode = self.LinearizationMode.FINITE_DIFFERENCES

    @classmethod
    def from_settings(
        cls,
        settings: BaseRegressorSettings,
        data: IODataset | None = None,
        transformer: TransformerType = BaseRegressor.default_transformer,
        name: str = "",
    ) -> SurrogateDiscipline:
        """Create a surrogate discipline from regressor settings.

        Args:
            settings: The regressor settings.
            data: The training dataset.
            transformer: The policy to transform the variables,
                used instead of `settings.transformer`.
                By default,
                the input and output variables are scaled between 0 and 1.
            name: The name of the discipline.
                If empty,
                the name will concatenate
                the short name of the regressor and the name of the training dataset.

        Returns:
            The surrogate discipline.
        """
        settings.transformer = dict(transformer)
        regressor = regressor_factory.create_from_settings(settings, data)
        return cls(regressor, name=name)

    def _get_string_representation(self) -> MultiLineString:
        """The string representation of the object."""
        mls = MultiLineString()
        mls.add("Surrogate discipline: {}", self.name)
        mls.indent()
        mls.add("Dataset name: {}", self.regressor.learning_set.name)
        mls.add("Dataset size: {}", len(self.regressor.learning_set))
        mls.add("Surrogate model: {}", self.regressor.__class__.__name__)
        mls.add("Inputs: {}", pretty_str(self.regressor.input_names, use_and=False))
        mls.add("Outputs: {}", pretty_str(self.regressor.output_names, use_and=False))
        mls.add("Linearization mode: {}", self.linearization_mode)
        return mls

    def _run(self, input_data: StrKeyMapping) -> StrKeyMapping | None:
        self.__check_validity_domain(input_data)
        return {
            name: value.flatten()
            for name, value in self.regressor.predict(input_data).items()
        }

    def _compute_jacobian(
        self,
        input_names: Iterable[str] = (),
        output_names: Iterable[str] = (),
    ) -> None:
        input_data = self.io.get_input_data()
        self.__check_validity_domain(input_data)
        categorical_inputs = self.regressor._categorical_inputs
        self.jac = {
            output_name: {
                input_name: jacobian
                for input_name, jacobian in output_jacobian.items()
                if input_name not in categorical_inputs
            }
            for output_name, output_jacobian in self.regressor.predict_jacobian(
                input_data
            ).items()
        }

    def _get_differentiated_io(
        self,
        compute_all_jacobians: bool = False,
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        input_names, output_names = super()._get_differentiated_io(
            compute_all_jacobians
        )
        return self.__get_numeric_input_names(input_names), output_names

    def __get_numeric_input_names(self, input_names: Iterable[str]) -> tuple[str, ...]:
        """Return the names of the numeric inputs.

        Args:
            input_names: The names of inputs.

        Returns:
            The names of the inputs that are not categorical.
        """
        categorical_inputs = self.regressor._categorical_inputs
        return tuple(name for name in input_names if name not in categorical_inputs)

    def __check_validity_domain(self, input_data: Mapping[str, ndarray]) -> None:
        """Check whether a point belongs to the domain of validity of the surrogate.

        Args:
            input_data: The input data to be checked.
        """
        # Out of the try block: an unknown label must raise its own error.
        input_array = self.regressor._convert_input_data_to_array(input_data)
        try:
            self.regressor.validity_domain.check_membership(input_array)
        except ValueError:
            logger.warning(
                (
                    "The surrogate discipline %s is used at an input point "
                    "outside its domain of validity: %s."
                ),
                self.name,
                # workaround because input_data is updated somewhere with output_data.
                dict(input_data),
            )

    def get_quality_viewer(self) -> MLRegressorQualityViewer:
        """Return a viewer of the quality of the underlying regressor.

        Returns:
            A viewer of the quality of the underlying regressor.
        """
        return MLRegressorQualityViewer(self.regressor)

    def get_error_measure(
        self,
        measure_name: str,
        **measure_options: Any,
    ) -> BaseRegressorQuality:
        """Return an error measure.

        Args:
            measure_name: The class name of the error measure.
            **measure_options: The options of the error measure.

        Returns:
            The error measure.
        """
        return regressor_quality_factory.create(
            measure_name, self.regressor, **measure_options
        )
