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
#        :author: Syver Doving Agdestein
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
"""The base class for regression models."""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING
from typing import ClassVar
from typing import NoReturn

from gemseo.core.problem.database import Database
from gemseo.dataset.io_dataset import IODataset
from gemseo.machine_learning.core.model.base_supervised import BaseMLSupervisedModel
from gemseo.machine_learning.data_formatter.regression_data_formatters import (
    RegressionDataFormatters,
)
from gemseo.machine_learning.regression.core.base_regressor_settings import (
    BaseRegressorSettings,
)
from gemseo.machine_learning.transformer.scaler.min_max_scaler import MinMaxScaler

if TYPE_CHECKING:
    from gemseo.machine_learning.core.model.base_ml_model import DataType
    from gemseo.machine_learning.core.model.base_ml_model import DefaultTransformerType
    from gemseo.machine_learning.core.model.base_ml_model import HessianDataType
    from gemseo.machine_learning.core.model.base_ml_model import InputDataType
    from gemseo.util.typing import RealArray


class BaseRegressor(BaseMLSupervisedModel):
    """The base class for regression models."""

    default_transformer: DefaultTransformerType = MappingProxyType({
        IODataset.input_group: MinMaxScaler(),
        IODataset.output_group: MinMaxScaler(),
    })

    DataFormatters = RegressionDataFormatters

    settings_class: ClassVar[type[BaseRegressorSettings]] = BaseRegressorSettings

    _jacobian_data: RealArray | None
    """The Jacobian data if any."""

    def _post_init(self):
        super()._post_init()
        if self.learning_set.gradient_group in self.learning_set.group_names:
            self._jacobian_data = self.learning_set.get_view(
                group_names=self.learning_set.gradient_group,
                variable_names=[
                    Database.get_gradient_name(output_name)
                    for output_name in self.output_names
                ],
                indices=self._learning_samples_indices,
            ).to_numpy()
        else:
            self._jacobian_data = None

    def predict_raw(
        self,
        input_data: RealArray,
    ) -> RealArray:
        """Predict output data from input data.

        Args:
            input_data: The input data with shape (n_samples, n_inputs).

        Returns:
            The predicted output data with shape (n_samples, n_outputs).
        """
        return self._predict(input_data)

    @DataFormatters.format_dict_jacobian
    @DataFormatters.format_samples()
    @DataFormatters.transform_jacobian
    def predict_jacobian(
        self,
        input_data: InputDataType,
    ) -> DataType:
        r"""Predict the Jacobian with respect to the input variables.

        The user can specify these input data either as a NumPy array,
        e.g. `array([1., 2., 3.])`
        or as a dictionary,
        e.g.  `{'a': array([1.]), 'b': array([2., 3.])}`.

        If the NumPy arrays are of dimension 2,
        their i-th rows represent the input data of the i-th sample;
        while if the NumPy arrays are of dimension 1,
        there is a single sample.

        The type of the output data and the dimension of the output arrays
        will be consistent
        with the type of the input data and the size of the input arrays.

        The derivatives with respect to a categorical input variable are zero
        by convention, since its labels have no order.

        Args:
            input_data: The input data.

        Returns:
            The predicted Jacobian data.
        """
        return self._zero_categorical_derivatives(self._predict_jacobian(input_data), 1)

    def _zero_categorical_derivatives(
        self, derivatives: RealArray, n_input_axes: int
    ) -> RealArray:
        """Set the derivatives with respect to the categorical inputs to zero.

        Args:
            derivatives: The derivatives whose last axes are input axes.
            n_input_axes: The number of input axes, at the end.

        Returns:
            The derivatives, unchanged when there is no categorical input variable,
            otherwise a copy where the categorical columns are zero.
        """
        if not self._categorical_inputs:
            return derivatives

        # A copy, so as not to modify an array that the model could keep.
        derivatives = derivatives.copy()
        input_slices = self._input_slices
        for name in self._categorical_inputs:
            columns = input_slices[name]
            for axis in range(-n_input_axes, 0):
                derivatives[(..., columns) + (slice(None),) * (-axis - 1)] = 0.0

        return derivatives

    @DataFormatters.format_dict_hessian
    @DataFormatters.format_samples()
    @DataFormatters.transform_hessian
    def predict_hessian(
        self,
        input_data: InputDataType,
    ) -> HessianDataType:
        r"""Predict the Hessian with respect to the input variables.

        The user can specify these input data either as a NumPy array,
        e.g. `array([1., 2., 3.])`
        or as a dictionary,
        e.g.  `{'a': array([1.]), 'b': array([2., 3.])}`.

        If the NumPy arrays are of dimension 2,
        their i-th rows represent the input data of the i-th sample;
        while if the NumPy arrays are of dimension 1,
        there is a single sample.

        The type of the output data and the dimension of the output arrays
        will be consistent
        with the type of the input data and the size of the input arrays.

        The second derivatives with respect to a categorical input variable
        are zero by convention, since its labels have no order.

        Args:
            input_data: The input data.

        Returns:
            The predicted Hessian data,
            either as an array with shape (n_samples, n_outputs, n_inputs, n_inputs),
            or (n_outputs, n_inputs, n_inputs) for a single sample,
            or as a dictionary `{output_name: {input_name: {input_name: array}}}`
            when the input data are a dictionary,
            e.g. `hessian["y"]["a"]["b"]` is the block of second derivatives
            of `"y"` with respect to `"a"` and `"b"`.
        """
        return self._zero_categorical_derivatives(self._predict_hessian(input_data), 2)

    def predict_jacobian_wrt_special_variables(
        self,
        input_data: RealArray,
    ) -> RealArray:
        r"""Predict the Jacobian with respect to special variables.

        The
        [predict_jacobian()][gemseo.machine_learning.regression.core.base_regressor.BaseRegressor.predict_jacobian]
        method predicts the standard Jacobian,
        which is the matrix of partial derivatives with respect to the input variables.

        In some cases,
        the regressor $\hat{f}(x)$ is used
        to approximate a model $f(x,p)$ at point $p$
        given a training dataset
        $\left(x_i,f(x_i,p),\partial_p f(x_i,p)\right)_{1\leq i \leq N}$
        including not only the input and output samples
        $\left(x_i,f(x_i,p)\right)_{1\leq i \leq N}$
        but also the samples of the partial derivatives of the outputs
        with respect to a special variable $p$
        that is not an input variable of the regressor.
        Then,
        as the regressor $\hat{f}(x)$ is a function of
        $\left(f(x_i,p)\right)_{1\leq i \leq N}$,
        it is also a function of $p$.
        Consequently,
        it can be differentiated with respect to $p$
        using the chain rule principle if the regressor implements this mechanism.

        Args:
            input_data: The input data
                with shape `(n_samples, special_variable_dimension)`.

        Returns:
            The predicted Jacobian data
            with shape `(n_samples, n_outputs, special_variable_dimension)`.

        Raises:
            ValueError: When the training dataset does not include gradient information.
        """
        self._check_jacobian_learning_data("predict_jacobian_wrt_special_variables")
        return self._predict_jacobian_wrt_special_variables(input_data)

    def _check_jacobian_learning_data(self, attribute_name: str) -> None:
        """Check whether the attribute can be used.

        Args:
            attribute_name: The name of the attribute.

        Raises:
            ValueError: When the training dataset does not include gradient information.
        """
        if self._jacobian_data is None:
            msg = (
                f"You cannot use {attribute_name} "
                "because use_special_jacobian_data is False."
            )
            raise ValueError(msg)

    def _predict_jacobian_wrt_special_variables(
        self,
        input_data: RealArray,
    ) -> NoReturn:
        r"""Predict the Jacobian matrices of the regression model.

        Args:
            input_data: The input data
                with shape `(n_samples, special_variable_dimension)`.

        Returns:
            The predicted Jacobian data
            with shape `(n_samples, n_outputs, special_variable_dimension)`.

        Raises:
            NotImplementedError: When the derivatives are not available.
        """
        msg = (
            f"{self.__class__.__name__} does not implement "
            f"differentiation with respect to special variables."
        )
        raise NotImplementedError(msg)

    def _predict_jacobian(
        self,
        input_data: RealArray,
    ) -> NoReturn:
        """Predict the Jacobian matrices of the regression model.

        These Jacobian matrices include the partial derivatives of the outputs
        with respect to the differentiated inputs.

        Args:
            input_data: The input data with shape `(n_samples, n_inputs)`.

        Returns:
            The predicted Jacobian data with shape `(n_samples, n_outputs, n_inputs)`.

        Raises:
            NotImplementedError: When the Jacobian function is not implemented.
        """
        msg = f"The Jacobian function of {self.__class__.__name__} is not implemented."
        raise NotImplementedError(msg)

    def _predict_hessian(
        self,
        input_data: RealArray,
    ) -> NoReturn:
        """Predict the Hessian matrices of the regression model.

        These Hessian matrices include the second partial derivatives of the outputs
        with respect to the differentiated inputs.

        Args:
            input_data: The input data with shape `(n_samples, n_inputs)`.

        Returns:
            The predicted Hessian data with shape
             `(n_samples, n_outputs, n_inputs, n_inputs)`.

        Raises:
            NotImplementedError: When the Hessian function is not implemented.
        """
        msg = f"The Hessian function of {self.__class__.__name__} is not implemented."
        raise NotImplementedError(msg)
