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
"""Data formatters for regression models."""

from __future__ import annotations

from collections.abc import Mapping
from functools import wraps
from typing import TYPE_CHECKING

from numpy import einsum

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any
    from typing import TypeAlias

    from gemseo.machine_learning.core.model.base_ml_model import DataType
    from gemseo.machine_learning.core.model.base_ml_model import HessianDataType
    from gemseo.machine_learning.core.model.base_ml_model import InputDataType
    from gemseo.machine_learning.regression.core.base_regressor import BaseRegressor
    from gemseo.util.typing import RealArray

    _DerivativeDataType: TypeAlias = (
        RealArray | dict[str, dict[str, RealArray]] | HessianDataType
    )
    """The type of the Jacobian or Hessian data."""

from gemseo.machine_learning.data_formatter.supervised_data_formatters import (
    SupervisedDataFormatters,
)
from gemseo.util.data_conversion import split_array_to_dict_of_arrays
from gemseo.util.string import pretty_repr


class RegressionDataFormatters(SupervisedDataFormatters):
    """Data formatters for regression models."""

    @classmethod
    def format_dict_jacobian(
        cls,
        func: Callable[[BaseRegressor, RealArray, Any, ...], RealArray],
    ) -> Callable[[BaseRegressor, InputDataType, Any, ...], DataType]:
        """Make an array-based function callable with a dictionary of NumPy arrays.

        Args:
            func: The function to be called;
                it takes a NumPy array in input and returns a NumPy array.

        Returns:
            The wrapped `func` function, callable with
            either a NumPy data array
            or a dictionary of numpy data arrays indexed by variables names.
            The return value will have the same type as the input data;
            a dictionary is indexed by the output names
            and then by the input names.
        """
        return cls._format_dict_derivatives(func, 1)

    @classmethod
    def format_dict_hessian(
        cls,
        func: Callable[[BaseRegressor, RealArray, Any, ...], RealArray],
    ) -> Callable[[BaseRegressor, InputDataType, Any, ...], HessianDataType]:
        """Make an array-based Hessian function callable with a dictionary of arrays.

        Args:
            func: The function to be called;
                it takes a NumPy array in input
                and returns a NumPy array with shape
                (n_samples, n_outputs, n_inputs, n_inputs)
                or (n_outputs, n_inputs, n_inputs).

        Returns:
            The wrapped `func` function, callable with
            either a NumPy data array
            or a dictionary of numpy data arrays indexed by variables names.
            The return value will have the same type as the input data;
            a dictionary is indexed by the output names,
            then by the input names
            and lastly by the input names again.
        """
        return cls._format_dict_derivatives(func, 2)

    @staticmethod
    def _format_dict_derivatives(
        func: Callable[[BaseRegressor, RealArray, Any, ...], RealArray],
        order: int,
    ) -> Callable[[BaseRegressor, InputDataType, Any, ...], _DerivativeDataType]:
        """Make an array-based derivative function callable with a dictionary.

        Args:
            func: The function to be called;
                it takes a NumPy array in input
                and returns a NumPy array
                whose last `order + 1` axes are
                the output axis followed by `order` input axes.
            order: The order of the derivatives.

        Returns:
            The wrapped `func` function, callable with
            either a NumPy data array
            or a dictionary of numpy data arrays indexed by variables names.
            The return value will have the same type as the input data.
        """

        @wraps(func)
        def wrapper(
            model: BaseRegressor, input_data: InputDataType, *args: Any, **kwargs: Any
        ) -> _DerivativeDataType:
            """Evaluate `func` with either array or dictionary-based data.

            Firstly,
            the pre-processing stage converts the input data to a NumPy data array,
            if these data are expressed as a dictionary of NumPy data arrays.

            Then,
            the processing evaluates the function `func`
            from this NumPy input data array.

            Lastly,
            the post-processing transforms the output data
            to a dictionary of output NumPy data array
            if the input data were passed as a dictionary of NumPy data arrays.

            Args:
                model: The regression model.
                input_data: The input data.
                *args: The positional arguments of the function `func`.
                **kwargs: The keyword arguments of the function `func`.

            Returns:
                The output data with the same type as the input one.
            """
            as_dict = isinstance(input_data, Mapping)
            input_data = model._convert_input_data_to_array(input_data)
            derivatives = func(model, input_data, *args, **kwargs)
            if as_dict:
                derivatives = split_array_to_dict_of_arrays(
                    derivatives,
                    model.learning_set.variable_name_to_n_components,
                    model.output_names,
                    *([model.input_names] * order),
                )
            return derivatives

        return wrapper

    @classmethod
    def transform_jacobian(
        cls,
        func: Callable[[BaseRegressor, RealArray, Any, ...], RealArray],
    ) -> Callable[[BaseRegressor, RealArray, Any, ...], RealArray]:
        """Apply transformation to inputs and inverse transformation to outputs.

        Args:
            func: The function of interest to be called.

        Returns:
            A function evaluating the function `func`,
            after transforming its input data
            and/or before transforming its output data.
        """

        @wraps(func)
        def wrapper(
            model: BaseRegressor, input_data: RealArray, *args: Any, **kwargs: Any
        ) -> RealArray:
            """Evaluate `func` after or before data transformation.

            Firstly,
            the pre-processing stage transforms the input data if required.

            Then,
            the processing evaluates the function `func`.

            Lastly,
            the post-processing stage transforms the output data if required.

            Args:
                model: The regression model.
                input_data: The input data.
                *args: The positional arguments of the function.
                **kwargs: The keyword arguments of the function.

            Returns:
                Either the raw output data of `func`
                or a transformed version according to the requirements.
            """
            input_jac, input_data = cls._transform_input_data(model, input_data)
            jac = func(model, input_data, *args, **kwargs)
            if input_jac is not None:
                jac = jac @ input_jac

            output_jac = cls._compute_output_transformation_jacobian(model, input_data)
            if output_jac is not None:
                jac = output_jac @ jac

            return jac

        return wrapper

    @classmethod
    def transform_hessian(
        cls,
        func: Callable[[BaseRegressor, RealArray, Any, ...], RealArray],
    ) -> Callable[[BaseRegressor, RealArray, Any, ...], RealArray]:
        r"""Apply transformation to inputs and inverse transformation to outputs.

        Given the Hessian $H_l$ of the output $l$ in the transformed spaces,
        the Jacobian $J_x$ of the input transformation
        and the Jacobian $J_y$ of the inverse output transformation,
        the Hessian of the output $k$ in the original spaces is
        $\sum_l (J_y)_{kl} J_x^T H_l J_x$.
        The second derivatives of the transformations are neglected,
        which is exact for affine transformations, e.g. scalers.

        Args:
            func: The function of interest to be called.

        Returns:
            A function evaluating the function `func`,
            after transforming its input data
            and/or before transforming its output data.
        """

        @wraps(func)
        def wrapper(
            model: BaseRegressor, input_data: RealArray, *args: Any, **kwargs: Any
        ) -> RealArray:
            """Evaluate `func` after or before data transformation.

            Args:
                model: The regression model.
                input_data: The input data.
                *args: The positional arguments of the function.
                **kwargs: The keyword arguments of the function.

            Returns:
                Either the raw output data of `func`
                or a transformed version according to the requirements.
            """
            jac, input_data = cls._transform_input_data(model, input_data)
            hessian = func(model, input_data, *args, **kwargs)
            if jac is not None:
                # The Hessian of each output is J^T H J.
                hessian = (
                    jac.swapaxes(-1, -2)[..., None, :, :]
                    @ hessian
                    @ jac[..., None, :, :]
                )

            output_jac = cls._compute_output_transformation_jacobian(model, input_data)
            if output_jac is not None:
                hessian = einsum("...ko,...oab->...kab", output_jac, hessian)

            return hessian

        return wrapper

    @staticmethod
    def _transform_input_data(
        model: BaseRegressor, input_data: RealArray
    ) -> tuple[RealArray | None, RealArray]:
        """Transform the input data and compute the Jacobian of this transformation.

        Args:
            model: The regression model.
            input_data: The input data with shape (n_samples, n_inputs).

        Returns:
            The Jacobian of the input transformation,
            or `None` when no input data is transformed (identity),
            and the transformed input data.

        Raises:
            NotImplementedError: When an output transformer is applied
                to a variable rather than to the group of outputs,
                or when a transformer applied to an input variable
                changes its dimension.
        """
        if model._output_variables_to_transform:
            # TODO: implement this case
            names = pretty_repr(model._output_variables_to_transform)
            msg = (
                "The Jacobian of regression models cannot be computed "
                f"when the transformed quantities are output variables ({names}); "
                "please transform the whole group 'outputs' "
                "or do not use data transformation."
            )
            raise NotImplementedError(msg)

        inputs = model.learning_set.input_group
        if inputs in model.transformer:
            transformer = model.transformer[inputs]
            return transformer.compute_jacobian(input_data), transformer.transform(
                input_data
            )

        names = model._input_variables_to_transform
        if not names:
            return None, input_data

        offending_names = [
            name for name in names if model._reduces_dimension(model.transformer[name])
        ]
        if offending_names:
            # TODO: implement this case
            transformers = pretty_repr({
                name: model.transformer[name].__class__.__name__
                for name in offending_names
            })
            msg = (
                "The Jacobian of regression models cannot be computed "
                "when a transformer applied to an input variable "
                f"changes its dimension ({transformers}); "
                "please transform the whole group 'inputs' "
                "or do not use dimension reduction."
            )
            raise NotImplementedError(msg)

        return (
            model._compute_input_transformation_jacobian(input_data),
            model._transform_input_data(input_data),
        )

    @staticmethod
    def _compute_output_transformation_jacobian(
        model: BaseRegressor, input_data: RealArray
    ) -> RealArray | None:
        """Compute the Jacobian of the inverse transformation of the output data.

        Args:
            model: The regression model.
            input_data: The transformed input data with shape (n_samples, n_inputs).

        Returns:
            The Jacobian of the inverse output transformation
            with shape (n_samples, n_outputs, n_outputs)
            if the group of outputs is transformed, `None` otherwise.
        """
        outputs = model.learning_set.output_group
        if outputs not in model.transformer:
            return None

        return model.transformer[outputs].compute_jacobian_inverse(
            model.predict_raw(input_data)
        )
