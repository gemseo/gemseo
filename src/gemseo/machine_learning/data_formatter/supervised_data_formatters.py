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
"""Data formatters for supervised machine learning models."""

from __future__ import annotations

from collections.abc import Mapping
from functools import wraps
from typing import TYPE_CHECKING

from numpy import atleast_2d

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    from numpy import ndarray

    from gemseo.machine_learning import BaseMLSupervisedModel
    from gemseo.machine_learning.core.model.base_ml_model import DataType
from gemseo.machine_learning.data_formatter.base_data_formatters import (
    BaseDataFormatters,
)
from gemseo.util.data_conversion import concatenate_dict_of_arrays_to_array
from gemseo.util.data_conversion import split_array_to_dict_of_arrays


class SupervisedDataFormatters(BaseDataFormatters):
    """Data formatters for supervised machine learning models."""

    @classmethod
    def format_dict(
        cls,
        func: Callable[[BaseMLSupervisedModel, ndarray, Any, ...], ndarray],
    ) -> Callable[[BaseMLSupervisedModel, DataType, Any, ...], DataType]:
        """Make an array-based function be called with a dictionary of NumPy arrays.

        Args:
            func: The function to be called;
                it takes a NumPy array in input and returns a NumPy array.

        Returns:
            A function making the function `func` work with
            either a NumPy data array
            or a dictionary of NumPy data arrays indexed by variables names.
            The evaluation will have the same type as the input data.
        """

        @wraps(func)
        def wrapper(
            model: BaseMLSupervisedModel,
            input_data: DataType,
            *args: Any,
            **kwargs: Any,
        ) -> DataType:
            """Evaluate `func` with either array or dictionary-based input data.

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
                model: The supervised learning model.
                input_data: The input data.
                *args: The positional arguments of the function `func`.
                **kwargs: The keyword arguments of the function `func`.

            Returns:
                The output data with the same type as the input one.
            """
            as_dict = isinstance(input_data, Mapping)
            if as_dict:
                input_data = concatenate_dict_of_arrays_to_array(
                    input_data, model.input_names
                )

            output_data = func(model, input_data, *args, **kwargs)
            if as_dict:
                return split_array_to_dict_of_arrays(
                    output_data,
                    model.learning_set.variable_name_to_n_components,
                    model.output_names,
                )

            return output_data

        return wrapper

    @classmethod
    def format_samples(
        cls,
        input_axis: int = 0,
    ) -> Callable[
        [Callable[[BaseMLSupervisedModel, ndarray, Any, ...], ndarray]],
        Callable[[BaseMLSupervisedModel, ndarray, Any, ...], DataType],
    ]:
        """Create a decorator for functions computing output data from input data.

        This decorator
        will make a 2D NumPy array-based function work with 1D NumPy arrays.

        Args:
            input_axis: The axis representing the input values.

        Returns:
            The decorator for functions computing output data from input data.
        """

        def format_samples_(
            func: Callable[[BaseMLSupervisedModel, ndarray, Any, ...], ndarray],
        ) -> Callable[[BaseMLSupervisedModel, ndarray, Any, ...], DataType]:
            """Make a 2D NumPy array-based function work with 1D NumPy arrays.

            Args:
                func: The function to be called;
                    it takes a 2D NumPy array in input
                    and returns a 2D NumPy array.
                    The first dimension represents the samples
                    while the second one represents the components of the variables.

            Returns:
                A function making the function `func` work with
                either a 1D NumPy array or a 2D NumPy array.
                The evaluation will have the same dimension as the input data.
            """

            @wraps(func)
            def wrapper(
                model: BaseMLSupervisedModel,
                input_data: DataType,
                *args: Any,
                **kwargs: Any,
            ) -> DataType:
                """Evaluate `func` with either a 1D or 2D NumPy data array.

                Firstly,
                the pre-processing stage converts the input data
                to a 2D NumPy data array.

                Then,
                the processing evaluates the function `func`
                from this 2D NumPy data array.

                Lastly,
                the post-processing converts the output data to a 1D NumPy data array
                if the dimension of the input data is equal to 1.

                Args:
                    model: The supervised learning model.
                    input_data: The input data.
                    *args: The positional arguments of the function `func`.
                    **kwargs: The keyword arguments of the function `func`.

                Returns:
                    The output data with the same dimension as the input one.
                """
                single_sample = input_data.ndim == 1
                output_data = func(model, atleast_2d(input_data), *args, **kwargs)
                if single_sample:
                    output_data = output_data.squeeze(input_axis)

                return output_data

            return wrapper

        return format_samples_

    @classmethod
    def format_transform(
        cls,
        transform_inputs: bool = True,
        transform_outputs: bool = True,
    ) -> Callable[
        [Callable[[BaseMLSupervisedModel, ndarray, Any, ...], ndarray]],
        Callable[[BaseMLSupervisedModel, ndarray, Any, ...], ndarray],
    ]:
        """Force a function to transform its input and/or output variables.

        Args:
            transform_inputs: Whether to transform the input variables.
            transform_outputs: Whether to transform the output variables.

        Returns:
            A function evaluating a function of interest,
            after transforming its input data
            and/or before transforming its output data.
        """

        def format_transform_(
            func: Callable[[BaseMLSupervisedModel, ndarray, Any, ...], ndarray],
        ) -> Callable[[BaseMLSupervisedModel, ndarray, Any, ...], ndarray]:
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
                model: BaseMLSupervisedModel,
                input_data: ndarray,
                *args: Any,
                **kwargs: Any,
            ) -> ndarray:
                """Evaluate `func` after or before data transformation.

                Firstly,
                the pre-processing stage transforms the input data if required.

                Then,
                the processing evaluates the function `func`.

                Lastly,
                the post-processing stage transforms the output data if required.

                Args:
                    model: The supervised learning model.
                    input_data: The input data.
                    *args: The positional arguments of the function.
                    **kwargs: The keyword arguments of the function.

                Returns:
                    Either the raw output data of `func`
                    or a transformed version according to the requirements.
                """
                if transform_inputs:
                    if model._transform_input_group:
                        input_data = model._transform_data(
                            input_data, model.learning_set.input_group, False
                        )

                    if model._input_variables_to_transform:
                        input_data = model._transform_data_from_variable_names(
                            input_data,
                            model.input_names,
                            model.learning_set.variable_name_to_n_components,
                            model._input_variables_to_transform,
                            False,
                        )

                output_data = func(model, input_data, *args, **kwargs)

                if not transform_outputs or (
                    not model._transform_output_group
                    and not model._output_variables_to_transform
                ):
                    return output_data

                if model._transform_output_group:
                    output_data = model._transform_data(
                        output_data, model.learning_set.output_group, True
                    )

                return model._transform_data_from_variable_names(
                    output_data,
                    model.output_names,
                    model._transformed_output_sizes,
                    model._output_variables_to_transform,
                    True,
                )

            return wrapper

        return format_transform_

    @classmethod
    def format_input_output(
        cls,
        input_axis: int = 0,
    ) -> Callable[
        [Callable[[BaseMLSupervisedModel, ndarray, Any, ...], ndarray]],
        Callable[[BaseMLSupervisedModel, DataType, Any, ...], DataType],
    ]:
        """Create a decorator for functions computing output data from input data.

        This decorator will make a 2D NumPy array-based function work
        with 1D NumPy array, dictionaries of arrays and data transformation.

        Args:
            input_axis: The axis representing the input values.

        Returns:
            The decorator for functions computing output data from input data.
        """

        def format_input_output_(
            func: Callable[[BaseMLSupervisedModel, ndarray, Any, ...], ndarray],
        ) -> Callable[[BaseMLSupervisedModel, DataType, Any, ...], DataType]:
            """Create a decorator for functions computing output data from input data.

            Make a function robust to type, array shape and data transformation.

            Args:
                func: The function of interest.

            Returns:
                A function calling the function of interest `func`,
                while guaranteeing consistency in terms of data type and array shape,
                and applying input and/or output data transformation if required.
            """

            @wraps(func)
            @cls.format_dict
            @cls.format_samples(input_axis=input_axis)
            @cls.format_transform()
            def wrapper(
                model: BaseMLSupervisedModel,
                input_data: DataType,
                *args: Any,
                **kwargs: Any,
            ) -> DataType:
                """Compute output data from input data.

                Args:
                    model: The supervised learning model.
                    input_data: The input data.
                    *args: The positional arguments of the function.
                    **kwargs: The keyword arguments of the function.

                Returns:
                    The output data.
                """
                return func(model, input_data, *args, **kwargs)

            return wrapper

        return format_input_output_

    @classmethod
    def format_input(
        cls,
        input_axis: int = 0,
    ) -> Callable[
        [Callable[[BaseMLSupervisedModel, ndarray, Any, ...], ndarray]],
        Callable[[BaseMLSupervisedModel, DataType, Any, ...], ndarray],
    ]:
        """Create a decorator for functions computing output data from input data.

        This decorator will make a 2D NumPy array-based function work
        with 1D NumPy array, dictionaries of arrays and input data transformation.
        Unlike [format_input_output()][gemseo.machine_learning.data_formatter.supervised_data_formatters.SupervisedDataFormatters.format_input_output],
        the output data are neither split into a dictionary of arrays
        nor transformed back to the original output space.

        Args:
            input_axis: The axis representing the input values.

        Returns:
            The decorator for functions computing output data from input data.
        """  # noqa: E501

        def format_input_(
            func: Callable[[BaseMLSupervisedModel, ndarray, Any, ...], ndarray],
        ) -> Callable[[BaseMLSupervisedModel, DataType, Any, ...], ndarray]:
            """Create a decorator for functions computing output data from input data.

            Make a function robust to type, array shape and input data transformation.

            Args:
                func: The function of interest.

            Returns:
                A function calling the function of interest `func`,
                while guaranteeing consistency in terms of data type and array shape,
                and applying input data transformation if required.
            """
            formatted_func = cls.format_samples(input_axis=input_axis)(
                cls.format_transform(transform_outputs=False)(func)
            )

            @wraps(func)
            def wrapper(
                model: BaseMLSupervisedModel,
                input_data: DataType,
                *args: Any,
                **kwargs: Any,
            ) -> ndarray:
                """Compute output data from input data.

                Args:
                    model: The supervised learning model.
                    input_data: The input data.
                    *args: The positional arguments of the function.
                    **kwargs: The keyword arguments of the function.

                Returns:
                    The output data.
                """
                if isinstance(input_data, Mapping):
                    input_data = concatenate_dict_of_arrays_to_array(
                        input_data, model.input_names
                    )

                return formatted_func(model, input_data, *args, **kwargs)

            return wrapper

        return format_input_
