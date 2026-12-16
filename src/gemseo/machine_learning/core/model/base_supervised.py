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
r"""This module contains the base class for the supervised machine learning models.

Supervised machine learning is a task of learning relationships
between input and output variables based on an input-output dataset.
One usually distinguishes between two types of supervised machine learning models,
based on the nature of the outputs.
For a continuous output variable,
a *regression* is performed,
while for a discrete output variable,
a *classification* is performed.

Given a set of input variables
$x \in \mathbb{R}^{n_{\text{samples}}\times n_{\text{inputs}}}$ and
a set of output variables
$y \in \mathbb{K}^{n_{\text{samples}}\times n_{\text{outputs}}}$,
where $n_{\text{inputs}}$ is the dimension of the input variable,
$n_{\text{outputs}}$ is the dimension of the output variable,
$n_{\text{samples}}$ is the number of training samples and
$\mathbb{K}$ is either $\mathbb{R}$ or $\mathbb{N}$
for regression and classification tasks respectively,
a supervised learning model seeks to find a function
$f: \mathbb{R}^{n_{\text{inputs}}} \to
\mathbb{K}^{n_{\text{outputs}}}$ such that $y=f(x)$.

In addition,
we often want to impose some additional constraints on the function $f$,
mainly to ensure that it has a generalization capacity beyond the training data,
i.e. it is able to correctly predict output values of new input values.
This is called regularization.
Assuming $f$ is parametrized by a set of parameters $\theta$,
and denoting $f_\theta$ the parametrized function,
one typically seeks to minimize a function of the form

$$\mu(y, f_\theta(x)) + \Omega(\theta),$$

where $\mu$ is a distance-like measure,
typically a mean squared error,
a cross entropy in the case of a regression,
or a probability to be maximized in the case of a classification,
and $\Omega$ is a regularization term that limits the parameters
from over-fitting, typically some norm of its argument.

The [gemseo.machine_learning.core.model.base_supervised][gemseo.machine_learning.core.model.base_supervised]
module implements this concept through the
[BaseMLSupervisedModel][gemseo.machine_learning.core.model.base_supervised.BaseMLSupervisedModel]
class based on an
[IODataset][gemseo.dataset.io_dataset.IODataset].
"""  # noqa: E501

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping
from collections.abc import Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING
from typing import ClassVar

from numpy import array
from numpy import atleast_1d
from numpy import concatenate
from numpy import eye
from numpy import hstack
from numpy import ndarray
from numpy import tile

from gemseo.dataset.io_dataset import IODataset
from gemseo.machine_learning.core.model.base_ml_model import BaseMLModel
from gemseo.machine_learning.core.model.base_ml_model import (
    SavedObjectType as MLModelSavedObjectType,
)
from gemseo.machine_learning.core.model.base_supervised_settings import (
    BaseMLSupervisedModelSettings,
)
from gemseo.machine_learning.data_formatter.supervised_data_formatters import (
    SupervisedDataFormatters,
)
from gemseo.machine_learning.transformer.dimension_reduction.base_dimension_reduction import (  # noqa: E501
    BaseDimensionReduction,
)
from gemseo.machine_learning.transformer.pipeline import Pipeline
from gemseo.machine_learning.transformer.scaler.min_max_scaler import MinMaxScaler
from gemseo.space.design import DesignSpace
from gemseo.space.variable.base_categorical import BaseCategoricalVariable
from gemseo.util.data_conversion import concatenate_dict_of_arrays_to_array
from gemseo.util.data_conversion import split_array_to_dict_of_arrays

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import Any

    from gemseo.machine_learning.core.model.base_ml_model import DataType
    from gemseo.machine_learning.core.model.base_ml_model import DefaultTransformerType
    from gemseo.machine_learning.core.model.base_ml_model import InputDataType
    from gemseo.machine_learning.transformer.core.base_transformer import (
        BaseTransformer,
    )
    from gemseo.util.typing import RealArray
    from gemseo.util.typing import StrKeyMapping

SavedObjectType = MLModelSavedObjectType | Sequence[str] | dict[str, ndarray]


class BaseMLSupervisedModel(BaseMLModel):
    """Supervised machine learning model.

    Inheriting classes shall overload the `BaseMLSupervisedModel._fit()` and
    `BaseMLSupervisedModel._predict()` methods.

    The input variables can be categorical
    when the training dataset has an input space in `misc["input_space"]`
    that defines them as
    [categorical variables][gemseo.space.variable.CategoricalVariable],
    e.g. a dataset exported from a DOE.
    The training dataset can store either their labels or their positions
    and the input data of the prediction methods can use either too.
    Internally,
    the model works with the positions, as floats.
    The input transformer of the whole group of input variables,
    e.g. the default one,
    is then applied to the numeric input variables only
    while the categorical ones are passed as they are,
    and a transformer cannot be defined for a categorical input variable.
    """

    input_names: list[str]
    """The names of the input variables."""

    input_space_center: dict[str, RealArray]
    """The mapping from the input names to their averaged training values.

    For a categorical input variable,
    this is the position of its first label.
    """

    output_names: list[str]
    """The names of the output variables."""

    validity_domain: DesignSpace
    """The validity domain.

    This is the hypercube defined by the lower and upper bounds of the input variables
    computed from the training dataset,
    with the categorical input variables, if any, as they are in the input space.
    """

    _categorical_inputs: dict[str, BaseCategoricalVariable]
    """The categorical input variables bound to their names."""

    __input_dimension: int
    """The dimension of the input space."""

    __group_to_names: dict[str, list[str]]
    """The map from a group name to the associated variable names."""

    __output_dimension: int
    """The dimension of the output space."""

    __reduced_input_dimension: int
    """The dimension of the transformed input space."""

    __reduced_output_dimension: int
    """The dimension of the transformed output space."""

    _input_variables_to_transform: list[str]
    """The names of the input variables to transform."""

    _output_variables_to_transform: list[str]
    """The names of the output variables to transform."""

    _transform_input_group: bool
    """Whether to transform the variables of the input group."""

    _transform_output_group: bool
    """Whether to transform the variables of the output group."""

    _transformed_input_sizes: dict[str, int]
    """The sizes of the transformed input variables."""

    _transformed_output_sizes: dict[str, int]
    """The sizes of the transformed output variables."""

    _transformed_variable_sizes: dict[str, int]
    """The sizes of the variables in the transformed spaces."""

    short_name: ClassVar[str] = "BaseMLSupervisedModel"
    default_transformer: DefaultTransformerType = MappingProxyType({
        IODataset.input_group: MinMaxScaler()
    })

    DataFormatters = SupervisedDataFormatters

    settings_class: ClassVar[type[BaseMLSupervisedModelSettings]] = (
        BaseMLSupervisedModelSettings
    )

    def _post_init(self) -> None:
        super()._post_init()
        data = self.learning_set
        self.input_names = list(self._settings.input_names) or data.get_variable_names(
            data.input_group
        )
        self.output_names = list(
            self._settings.output_names
        ) or data.get_variable_names(data.output_group)
        self.__group_to_names = {
            data.input_group: self.input_names,
            data.output_group: self.output_names,
        }
        self.__set_categorical_inputs()
        self.__encode_categorical_learning_data()
        self.__set_transformers_for_categorical_inputs()
        self.input_space_center = {}
        self.__input_dimension = 0
        self.__output_dimension = 0
        self.__reduced_input_dimension = 0
        self.__reduced_output_dimension = 0
        self._transformed_variable_sizes = {}
        self._transformed_input_sizes = {}
        self._transformed_output_sizes = {}
        self._input_variables_to_transform = [
            key for key in self.transformer if key in self.input_names
        ]
        self._transform_input_group = self.learning_set.input_group in self.transformer
        self._output_variables_to_transform = [
            key for key in self.transformer if key in self.output_names
        ]
        self._transform_output_group = (
            self.learning_set.output_group in self.transformer
        )
        self.validity_domain = DesignSpace()
        for input_name in self.input_names:
            if input_name in self._categorical_inputs:
                self.validity_domain.add_variables_from(
                    self.learning_set.misc["input_space"], input_name
                )
                continue

            data = self.learning_set.get_view(
                variable_names=input_name, group_names=self.learning_set.input_group
            ).to_numpy()
            self.validity_domain.add_real_variable(
                input_name,
                size=data.shape[1],
                lower_bound=data.min(axis=0),
                upper_bound=data.max(axis=0),
            )

    @staticmethod
    def _compute_slices(
        names: Iterable[str], sizes: Mapping[str, int]
    ) -> dict[str, slice]:
        """Compute the column slices of variables stored side by side in an array.

        Args:
            names: The names of the variables in the order of the columns.
            sizes: The sizes of the variables.

        Returns:
            The column slices of the variables.
        """
        slices = {}
        start = 0
        for name in names:
            stop = start + sizes[name]
            slices[name] = slice(start, stop)
            start = stop

        return slices

    @property
    def _input_slices(self) -> dict[str, slice]:
        """The column slices of the input variables in the input arrays."""
        return self._compute_slices(self.input_names, self.sizes)

    def __setstate__(self, state: StrKeyMapping) -> None:
        super().__setstate__(state)
        # A model saved before the support of the categorical input variables
        # has neither of these attributes.
        if "_categorical_inputs" not in self.__dict__:
            self._categorical_inputs = {}

    def __set_categorical_inputs(self) -> None:
        """Set the categorical input variables from the input space, if any."""
        self._categorical_inputs = {}
        input_space = self.learning_set.misc.get("input_space")
        if input_space is None:
            return

        variables = input_space.variables
        for name in self.input_names:
            variable = variables.get(name)
            if isinstance(variable, BaseCategoricalVariable):
                self._categorical_inputs[name] = variable

    def __encode_categorical_learning_data(self) -> None:
        """Replace the labels of the learning set by their positions, as floats.

        The learning set is replaced by a copy when a categorical column is modified;
        the dataset of the user is never modified.

        Raises:
            ValueError: When a value is neither a label nor the position of a label.
        """
        dataset = self.learning_set
        to_encode = {}
        for name, variable in self._categorical_inputs.items():
            column = (dataset.input_group, name, 0)
            values = dataset[column]
            if values.dtype == float:
                try:
                    variable.decode(values.to_numpy())
                except ValueError as error:
                    msg = (
                        f"The categorical input variable {name!r} "
                        f"of the learning dataset has a wrong value: {error}"
                    )
                    raise ValueError(msg) from error
            else:
                to_encode[column] = variable

        if not to_encode:
            return

        dataset = dataset.copy()
        for column, variable in to_encode.items():
            dataset[column] = self.__encode_values(
                column[1], variable, dataset[column].to_numpy()
            )

        self.learning_set = dataset

    def __set_transformers_for_categorical_inputs(self) -> None:
        """Make the transformers consistent with the categorical input variables.

        A transformer of the group of input variables is replaced
        by one copy of it per numeric input variable.

        Raises:
            ValueError: When a categorical input variable has a transformer
                or when the transformer of the group of input variables
                reduces the dimension or is already fitted.
        """
        if not self._categorical_inputs:
            return

        for name in self._categorical_inputs:
            if name in self.transformer:
                msg = (
                    f"The categorical input variable {name!r} cannot be transformed; "
                    "its labels are encoded as positions that must be left as they "
                    "are."
                )
                raise ValueError(msg)

        input_group = self.learning_set.input_group
        transformer = self.transformer.get(input_group)
        if transformer is None:
            return

        if self._reduces_dimension(transformer):
            msg = (
                f"The transformer {transformer.__class__.__name__} "
                f"of the group {input_group!r} reduces the dimension, "
                "which is not supported with categorical input variables; "
                "use an element-wise transformer, e.g. a scaler, "
                "or set a transformer per numeric input variable."
            )
            raise ValueError(msg)

        if transformer.is_fitted:
            msg = (
                f"The transformer {transformer.__class__.__name__} "
                f"of the group {input_group!r} is already fitted "
                "on all the input columns, "
                "which cannot be split into one transformer per numeric input "
                "variable when there are categorical input variables; "
                "use an unfitted transformer or set a fitted transformer "
                "per numeric input variable."
            )
            raise ValueError(msg)

        del self.transformer[input_group]
        for name in self.input_names:
            if name not in self._categorical_inputs:
                self.transformer[name] = transformer.duplicate()

    @classmethod
    def _reduces_dimension(cls, transformer: BaseTransformer) -> bool:
        """Check whether a transformer reduces the dimension.

        Args:
            transformer: The transformer.

        Returns:
            Whether the transformer is a dimension reduction
            or a pipeline including one.
        """
        if isinstance(transformer, Pipeline):
            return any(cls._reduces_dimension(t) for t in transformer.transformers)

        return isinstance(transformer, BaseDimensionReduction)

    @classmethod
    def _compute_transformed_size(cls, transformer: BaseTransformer, size: int) -> int:
        """Compute the size of data after transformation.

        Args:
            transformer: The transformer.
            size: The size of the data before transformation.

        Returns:
            The size of the data after transformation,
            that is the number of components of the last dimension reduction
            if the transformer is a dimension reduction or a pipeline including one,
            and the original size otherwise.
        """
        if isinstance(transformer, Pipeline):
            for sub_transformer in transformer.transformers:
                size = cls._compute_transformed_size(sub_transformer, size)

            return size

        if isinstance(transformer, BaseDimensionReduction):
            return transformer.n_components

        return size

    @staticmethod
    def __encode_values(
        name: str, variable: BaseCategoricalVariable, values: ndarray
    ) -> ndarray:
        """Convert the values of a categorical variable to positions.

        Args:
            name: The name of the categorical variable.
            variable: The categorical variable.
            values: The labels or the positions.

        Returns:
            The positions as floats, with the shape of the values.

        Raises:
            ValueError: When a value is neither a label nor the position of a label.
        """
        try:
            if values.dtype.kind not in "OUS":
                positions = values.astype(float)
            else:
                flat_values = values.ravel().tolist()
                if all(isinstance(value, str) for value in flat_values):
                    positions = variable.encode(flat_values)
                else:
                    positions = [
                        BaseMLSupervisedModel.__encode_value(variable, value)
                        for value in flat_values
                    ]

                positions = array(positions, dtype=float).reshape(values.shape)

            # Raise a ValueError when a number is not the position of a label.
            variable.decode(positions)
        except ValueError as error:
            error.add_note(
                f"The categorical input variable {name!r} has a wrong value."
            )
            raise

        return positions

    @staticmethod
    def __encode_value(variable: BaseCategoricalVariable, value: Any) -> float:
        """Convert a value of a categorical variable to a position.

        Args:
            variable: The categorical variable.
            value: A label or a position.

        Returns:
            The position as a float.

        Raises:
            ValueError: When the value is neither a label nor a number.
        """
        if not isinstance(value, str):
            try:
                return float(value)
            except (TypeError, ValueError):
                # E.g. None or bytes, rejected as labels below.
                pass

        return float(variable.encode([value])[0])

    def _convert_input_data_to_array(self, input_data: InputDataType) -> ndarray:
        """Convert input data to a NumPy array.

        The labels of the categorical input variables, if any,
        are replaced by their positions.

        Args:
            input_data: The input data,
                either an array with one column per input component
                or a dictionary of arrays.

        Returns:
            The input data as an array.
        """
        categorical_inputs = self._categorical_inputs
        if isinstance(input_data, Mapping):
            if categorical_inputs:
                input_data = {
                    **input_data,
                    **{
                        name: self.__encode_values(
                            name, variable, atleast_1d(input_data[name])
                        )
                        for name, variable in categorical_inputs.items()
                        if name in input_data
                    },
                }
            return concatenate_dict_of_arrays_to_array(input_data, self.input_names)

        if not categorical_inputs:
            return input_data

        if input_data.dtype.kind in "biuf":
            # Only check the positions, without copying the array.
            for name, variable in categorical_inputs.items():
                self.__encode_values(
                    name, variable, input_data[..., self._input_slices[name]]
                )

            return input_data

        input_data = array(input_data, dtype=object)
        for name, variable in categorical_inputs.items():
            column = self._input_slices[name]
            input_data[..., column] = self.__encode_values(
                name, variable, input_data[..., column]
            )

        return input_data.astype(float)

    def _transform_input_data(self, input_data: ndarray) -> ndarray:
        """Transform input data with the input transformers, if any.

        Args:
            input_data: The original input data.

        Returns:
            The transformed input data.
        """
        if self._transform_input_group:
            input_data = self._transform_data(
                input_data, self.learning_set.input_group, False
            )

        if self._input_variables_to_transform:
            input_data = self._transform_data_from_variable_names(
                input_data,
                self.input_names,
                self.sizes,
                self._input_variables_to_transform,
                False,
            )

        return input_data

    def _compute_input_transformation_jacobian(self, input_data: ndarray) -> ndarray:
        """Compute the Jacobian of the transformation of the input variables.

        The input variables without transformer are left unchanged.

        Args:
            input_data: The original input data with shape (n_samples, n_inputs).

        Returns:
            The Jacobian with shape (n_samples, n_inputs, n_inputs).
        """
        n_samples, n_inputs = input_data.shape
        jacobian = tile(eye(n_inputs), (n_samples, 1, 1))
        for name in self._input_variables_to_transform:
            column = self._input_slices[name]
            jacobian[:, column, column] = self.transformer[name].compute_jacobian(
                input_data[:, column]
            )

        return jacobian

    @property
    def _reduced_input_dimension(self) -> int:
        """The reduced input dimension."""
        if not self.__reduced_input_dimension:
            self.__set_reduced_dimensions()

        return self.__reduced_input_dimension

    @property
    def _reduced_output_dimension(self) -> int:
        """The reduced output dimension."""
        if not self.__reduced_output_dimension:
            self.__set_reduced_dimensions()

        return self.__reduced_output_dimension

    @property
    def input_dimension(self) -> int:
        """The input space dimension."""
        data = self.learning_set
        if not self.__input_dimension and data is not None:
            input_data = data.input_dataset
            self.__input_dimension = sum(
                input_data.get_view(variable_names=name).shape[1]
                for name in self.input_names
            )

        return self.__input_dimension

    @property
    def output_dimension(self) -> int:
        """The output space dimension."""
        data = self.learning_set
        if not self.__output_dimension and data is not None:
            output_data = data.output_dataset
            self.__output_dimension = sum(
                output_data.get_view(variable_names=name).shape[1]
                for name in self.output_names
            )

        return self.__output_dimension

    def _transform_data(self, data: ndarray, name: str, inverse: bool) -> ndarray:
        """
        Args:
            data: The original data array.
            name: The name of the variable or group to transform.
            inverse: Whether to use the inverse transformation.

        Returns:
            The transformed data.
        """  # noqa: D205 D212
        if inverse:
            function = self.transformer[name].inverse_transform
        else:
            function = self.transformer[name].transform
        return function(data)

    def _transform_data_from_variable_names(
        self,
        data: ndarray,
        names: Iterable[str],
        name_to_size: Mapping[str, int],
        names_to_transform: Sequence[str],
        inverse: bool,
    ) -> ndarray:
        """Transform a data array.

        Args:
            data: The original data array.
            names: The variables representing the columns of the array.
            name_to_size: The sizes of the variables.
            names_to_transform: The names of the variables to transform.
            inverse: Whether to use the inverse transformation.

        Returns:
            The transformed data array.
        """
        data = split_array_to_dict_of_arrays(data, name_to_size, names)
        transformed_data = []
        for name in names:
            if name in names_to_transform:
                transformed_data.append(self._transform_data(data[name], name, inverse))
            else:
                transformed_data.append(data[name])

        return concatenate(transformed_data, axis=-1)

    def _learn(
        self,
        indices: Sequence[int],
        fit_transformers: bool,
    ) -> None:
        dataset = self.learning_set
        if not indices:
            indices = Ellipsis

        input_data = dataset.get_view(
            group_names=dataset.input_group, variable_names=self.input_names
        ).to_numpy()[indices]
        output_data = dataset.get_view(
            group_names=dataset.output_group, variable_names=self.output_names
        ).to_numpy()[indices]
        self.input_space_center = split_array_to_dict_of_arrays(
            input_data.mean(0),
            self.learning_set.variable_name_to_n_components,
            self.input_names,
        )
        for name, variable in self._categorical_inputs.items():
            self.input_space_center[name] = variable.get_default_value().astype(float)

        if self._transform_input_group or self._input_variables_to_transform:
            input_data = self.__transform_data_from_group_or_names(
                indices,
                True,
                self._input_variables_to_transform,
                fit_transformers,
                input_data,
            )

        if self._transform_output_group or self._output_variables_to_transform:
            output_data = self.__transform_data_from_group_or_names(
                indices,
                False,
                self._output_variables_to_transform,
                fit_transformers,
                output_data,
            )

        # Before the fit, which can use the sizes of the transformed input variables.
        self.__compute_transformed_variable_sizes()
        self._fit(input_data, output_data)

    def __transform_data_from_group_or_names(
        self,
        indices: Ellipsis | Sequence[int],
        input_group: bool,
        names: Sequence[str],
        fit: bool,
        data: ndarray | None = None,
    ) -> ndarray:
        """Transform data from variable names or a group name.

        Args:
            indices: The indices of the learning samples.
            input_group: Whether to consider the input group.
                Otherwise, consider the output one.
            names: The variable names having dedicated transformers.
            fit: Whether to fit the transformers before applying transformation.
            data: The group data already materialized as an array,
                used only when transforming a whole group
                to avoid fetching it again from the learning dataset.
                If `None`, the data is fetched from the learning dataset.

        Returns:
            The transformed data.
        """
        if names:
            return self.__transform_data_from_names(input_group, names, indices, fit)

        return self.__transform_data_from_group(input_group, indices, fit, data)

    def __transform_data_from_names(
        self,
        input_group: bool,
        names: Iterable[str],
        indices: Ellipsis | Sequence[int],
        fit: bool,
    ) -> ndarray:
        """Transform data from variable names.

        Args:
            input_group: Whether to consider the input group.
                Otherwise, consider the output one.
            names: The variable names having dedicated transformers.
            indices: The indices of the learning samples.
            fit: Whether to fit the transformers before applying transformation.

        Returns:
            The transformed data.

        Raises:
            NotImplementedError: When an output transformer needs to be fitted
                from both input and output data.
        """
        dataset = self.learning_set
        transformed_data = []
        for name in self.__group_to_names[self.__get_group_name(input_group)]:
            if name not in names:
                transformed_data.append(
                    dataset.get_view(variable_names=name).to_numpy()[indices]
                )
                continue

            transformed_data.append(
                self.__transform_data(
                    [name], self.transformer[name], indices, input_group, fit
                )
            )

        return hstack(transformed_data)

    def __get_group_name(self, input_group: bool) -> str:
        """Return the name of the group.

        Args:
            input_group: Whether to consider the input group.
                Otherwise, consider the output one.

        Returns:
            The name of the group.
        """
        if input_group:
            return self.learning_set.input_group
        return self.learning_set.output_group

    def __transform_data_from_group(
        self,
        input_group: bool,
        indices: Ellipsis | Sequence[int],
        fit: bool,
        data: ndarray | None = None,
    ) -> ndarray:
        """Transform data from a group name.

        Args:
            input_group: Whether to consider the input group.
                Otherwise, consider the output one.
            indices: The indices of the learning samples.
            fit: Whether to fit the transformers before applying transformation.
            data: The group data already materialized as an array,
                used to avoid fetching it again from the learning dataset.
                If `None`, the data is fetched from the learning dataset.

        Returns:
            The transformed data.
        """
        group = self.__get_group_name(input_group)
        return self.__transform_data(
            self.__group_to_names[group],
            self.transformer[group],
            indices,
            input_group,
            fit,
            data,
        )

    def __transform_data(
        self,
        names: Iterable[str],
        transformer: BaseTransformer,
        indices: Ellipsis | Sequence[int],
        input_group: bool,
        fit: bool,
        data: ndarray | None = None,
    ) -> ndarray:
        """Transform data.

        Args:
            names: The names of the variables to be transformed.
            transformer: The transformer to be applied.
            indices: The indices of the learning samples.
            input_group: Whether to consider the input group.
                Otherwise, consider the output one.
            fit: Whether to fit the transformers before applying transformation.
            data: The data of the variables `names` already materialized
                as an array, used to avoid fetching it again from the learning
                dataset. If `None`, the data is fetched from the learning dataset.

        Returns:
            The transformed data.

        Raises:
            NotImplementedError: When the output transformer needs to be fitted
                from both input and output data.
        """
        if data is None:
            data = self.learning_set.get_view(variable_names=names).to_numpy()[indices]
        if not transformer.crossed:
            if fit:
                return transformer.fit_transform(data)

            return transformer.transform(data)

        if not input_group:
            msg = (
                f"The transformer {transformer.__class__.__name__} "
                "cannot be applied to the outputs "
                "to build a supervised machine learning model."
            )
            raise NotImplementedError(msg)

        if fit:
            return transformer.fit_transform(
                data,
                self.learning_set.get_view(variable_names=self.output_names).to_numpy()[
                    indices
                ],
            )

        return transformer.transform(data)

    @abstractmethod
    def _fit(
        self,
        input_data: RealArray,
        output_data: ndarray,
    ) -> None:
        """Fit input-output relationship from the learning data.

        Args:
            input_data: The input data with the shape (n_samples, n_inputs).
            output_data: The output data with shape (n_samples, n_outputs).
        """

    @DataFormatters.format_input_output()
    def predict(
        self,
        input_data: InputDataType,
    ) -> DataType:
        """Predict output data from input data.

        The user can specify these input data either as a NumPy array,
        e.g. `array([1., 2., 3.])`
        or as a dictionary,
        e.g.  `{'a': array([1.]), 'b': array([2., 3.])}`.

        If the numpy arrays are of dimension 2,
        their i-th rows represent the input data of the i-th sample;
        while if the numpy arrays are of dimension 1,
        there is a single sample.

        The type of the output data and the dimension of the output arrays
        will be consistent
        with the type of the input data and the size of the input arrays.

        Args:
            input_data: The input data.

        Returns:
            The predicted output data.
        """
        return self._predict(input_data)

    @abstractmethod
    def _predict(
        self,
        input_data: RealArray,
    ) -> ndarray:
        """Predict output data from input data.

        Args:
            input_data: The input data with shape (n_samples, n_inputs).

        Returns:
            output_data: The output data with shape (n_samples, n_outputs).
        """

    def __set_reduced_dimensions(self) -> None:
        """Set the input and output dimensions after transformations."""
        input_dimension = 0
        output_dimension = 0
        input_names = (IODataset.input_group, *self.input_names)
        output_names = (IODataset.output_group, *self.output_names)

        in_data = self.learning_set.input_dataset
        out_data = self.learning_set.output_dataset
        for name in input_names:
            transformer = self.transformer.get(name)
            if isinstance(transformer, BaseDimensionReduction):
                input_dimension += transformer.n_components
            elif name != IODataset.input_group:
                input_dimension += in_data.get_view(variable_names=name).shape[1]

            if name == IODataset.input_group and input_dimension:
                break

        for name in output_names:
            transformer = self.transformer.get(name)
            if isinstance(transformer, BaseDimensionReduction):
                output_dimension += transformer.n_components
            elif name != IODataset.output_group:
                output_dimension += out_data.get_view(variable_names=name).shape[1]

            if name == IODataset.output_group and output_dimension:
                break

        self.__reduced_input_dimension = input_dimension or self.input_dimension
        self.__reduced_output_dimension = output_dimension or self.output_dimension

    def __compute_transformed_variable_sizes(self) -> None:
        """Compute the sizes of the transformed variables."""
        if self._transformed_variable_sizes:
            return

        for name in self.input_names + self.output_names:
            size = self.learning_set.variable_name_to_n_components[name]
            transformer = self.transformer.get(name)
            if transformer is not None:
                size = self._compute_transformed_size(transformer, size)

            self._transformed_variable_sizes[name] = size

        self._transformed_input_sizes = {
            name: size
            for name, size in self._transformed_variable_sizes.items()
            if name in self.input_names
        }
        self._transformed_output_sizes = {
            name: size
            for name, size in self._transformed_variable_sizes.items()
            if name in self.output_names
        }

    @property
    def input_data(self) -> RealArray:
        """The input data matrix."""
        return self.learning_set.get_view(
            group_names=self.learning_set.input_group,
            variable_names=self.input_names,
            indices=self._learning_samples_indices,
        ).to_numpy()

    @property
    def output_data(self) -> ndarray:
        """The output data matrix."""
        return self.learning_set.get_view(
            group_names=self.learning_set.output_group,
            variable_names=self.output_names,
            indices=self._learning_samples_indices,
        ).to_numpy()
