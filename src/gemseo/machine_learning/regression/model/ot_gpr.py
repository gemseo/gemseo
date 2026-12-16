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
"""Gaussian process regression."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from inspect import isclass
from itertools import combinations
from types import MappingProxyType
from typing import TYPE_CHECKING
from typing import ClassVar
from typing import Final

from numpy import argsort
from numpy import array
from numpy import atleast_2d
from numpy import diag
from numpy import eye
from numpy import moveaxis
from numpy import ptp
from numpy import vstack
from numpy import where
from numpy import zeros
from openturns import AbsoluteExponential
from openturns import AggregatedFunction
from openturns import Basis
from openturns import ComposedFunction
from openturns import ConstantBasisFactory
from openturns import CovarianceModelImplementation
from openturns import ExponentialModel
from openturns import GaussianProcess
from openturns import GaussianProcessFitter
from openturns import GaussianProcessRegression
from openturns import Interval
from openturns import LatentVariableModel
from openturns import LinearBasisFactory
from openturns import LinearFunction
from openturns import Log
from openturns import MaternModel
from openturns import Matrix
from openturns import Mesh
from openturns import MultiStart
from openturns import PlatformInfo
from openturns import Point
from openturns import ProductCovarianceModel
from openturns import QuadraticBasisFactory
from openturns import RandomGenerator
from openturns import ResourceMap
from openturns import Sample
from openturns import SquaredExponential
from openturns import TensorizedCovarianceModel
from openturns import UserDefinedCovarianceModel

from gemseo.doe.factory import doe_library_factory
from gemseo.machine_learning.data_formatter.regression_data_formatters import (
    RegressionDataFormatters,
)
from gemseo.machine_learning.regression.core.base_random_process_regressor import (
    BaseRandomProcessRegressor,
)
from gemseo.machine_learning.regression.model._gaussian_process_regression_result import (  # noqa: E501
    GaussianProcessRegressionResult,
)
from gemseo.machine_learning.regression.model.ot_gpr_settings import CovarianceModel
from gemseo.machine_learning.regression.model.ot_gpr_settings import (
    OTGaussianProcessRegressor_Settings,
)
from gemseo.machine_learning.regression.model.ot_gpr_settings import Trend
from gemseo.space.design import DesignSpace
from gemseo.util.string import pretty_repr

if TYPE_CHECKING:
    from collections.abc import Generator
    from collections.abc import Mapping

    from openturns import OptimizationAlgorithmImplementation

    from gemseo.machine_learning.core.model.base_ml_model import DataType
    from gemseo.machine_learning.core.model.base_ml_model import InputDataType
    from gemseo.machine_learning.regression.model.ot_gpr_settings import (
        CovarianceModelType,
    )
    from gemseo.util.typing import IntegerArray
    from gemseo.util.typing import RealArray
    from gemseo.util.typing import StrKeyMapping

logger = logging.getLogger(__name__)


@contextmanager
def _set_resource_map(
    settings: Mapping[str, str | float],
) -> Generator[None, None, None]:
    """Set OpenTURNS ResourceMap entries temporarily.

    The previous values are restored on exit,
    even if an exception is raised.

    Args:
        settings: The values of the ResourceMap keys.

    Yields:
        Nothing; the entries are set while the context is active.
    """
    previous_settings = {
        key: (
            ResourceMap.GetAsString(key)
            if isinstance(value, str)
            else ResourceMap.GetAsScalar(key)
        )
        for key, value in settings.items()
    }
    try:
        _update_resource_map(settings)
        yield
    finally:
        _update_resource_map(previous_settings)


@contextmanager
def _hide_openturns_log() -> Generator[None, None, None]:
    """Hide the OpenTURNS log temporarily.

    The previous log flags are restored on exit,
    even if an exception is raised.

    Yields:
        Nothing; the log is hidden while the context is active.
    """
    log_flags = Log.Flags()
    Log.Show(Log.NONE)
    try:
        yield
    finally:
        Log.Show(log_flags)


def _update_resource_map(settings: Mapping[str, str | float]) -> None:
    """Update OpenTURNS ResourceMap entries.

    Args:
        settings: The values of the ResourceMap keys.
    """
    for key, value in settings.items():
        if isinstance(value, str):
            ResourceMap.SetAsString(key, value)
        else:
            ResourceMap.SetAsScalar(key, value)


class OTGaussianProcessRegressor(BaseRandomProcessRegressor):
    """Gaussian process regression."""

    library: ClassVar[str] = "OpenTURNS"
    short_name: ClassVar[str] = "GPR"

    max_size_for_lapack: ClassVar[int] = 100
    """The maximum size of the training dataset to use LAPACK as linear algebra library.

    Use HMAT otherwise, if OpenTURNS has HMat support.
    """

    _hmat_is_available: ClassVar[bool] = PlatformInfo.HasFeature("hmat")
    """Whether OpenTURNS has been built with HMat support."""

    hmatrix_assembly_epsilon: ClassVar[float] = 1e-5
    """The epsilon for the assembly of the H-matrix.

    Used when `use_hmat` is `True`.
    """

    hmatrix_recompression_epsilon: ClassVar[float] = 1e-4
    """The epsilon for the recompression of the H-matrix.

    Used when `use_hmat` is `True`.
    """

    __covariance_model_to_class: Final[
        Mapping[CovarianceModel, tuple[CovarianceModelImplementation, dict[str, float]]]
    ] = MappingProxyType({
        CovarianceModel.MATERN12: (MaternModel, {"setNu": 0.5}),
        CovarianceModel.MATERN32: (MaternModel, {"setNu": 1.5}),
        CovarianceModel.MATERN52: (MaternModel, {"setNu": 2.5}),
        CovarianceModel.ABSOLUTE_EXPONENTIAL: (AbsoluteExponential, {}),
        CovarianceModel.EXPONENTIAL: (ExponentialModel, {}),
        CovarianceModel.SQUARED_EXPONENTIAL: (SquaredExponential, {}),
    })

    __trend_to_factory: Final[Mapping[Trend, type]] = MappingProxyType({
        Trend.CONSTANT: ConstantBasisFactory,
        Trend.LINEAR: LinearBasisFactory,
        Trend.QUADRATIC: QuadraticBasisFactory,
    })

    __covariance_model: CovarianceModelImplementation
    """The covariance model of the Gaussian process."""

    __input_order: IntegerArray | None
    """The order of the transformed input columns given to the OpenTURNS objects.

    With categorical input variables
    and a covariance model given as a name or a class,
    the numeric columns come first, in their original order,
    followed by the columns of the categorical inputs,
    so that a single covariance model applies to all the numeric columns.
    `None` when the OpenTURNS objects use the order of the transformed input data.
    """

    __inverse_input_order: IntegerArray | None
    """The inverse permutation of the input columns order.

    It is computed once from the input columns order at training,
    to order the input axes of the derivatives as the transformed input data.
    `None` when the OpenTURNS objects use the order of the transformed input data.
    """

    __numeric_columns: list[int]
    """The numeric columns of the input data given to the OpenTURNS objects."""

    __numeric_ranges: RealArray
    """The ranges of the numeric columns of the learning input data.

    The range of a column is its maximum minus its minimum.
    These columns are in the order of the input data given to the OpenTURNS objects.

    The ranges only scale the finite difference steps
    approximating the derivatives with respect to the numeric inputs.
    The zero range of a constant column is replaced by one,
    so that the step of this column is not zero;
    the step is then 1e-6 for the Jacobian and 1e-4 for the Hessian,
    which suits the smooth Gaussian process as well as any other one.
    """

    __optimizer: OptimizationAlgorithmImplementation
    """The solver used to optimize the covariance model parameters."""

    __trend: Trend
    """The name of the trend."""

    settings_class: ClassVar[type[OTGaussianProcessRegressor_Settings]] = (
        OTGaussianProcessRegressor_Settings
    )

    def _post_init(self):
        super()._post_init()
        self.__optimizer = self._settings.optimizer
        self.__trend = self._settings.trend
        if self._settings.use_hmat is not None:
            # Check that OpenTURNS supports the linear algebra method.
            self.use_hmat = self._settings.use_hmat

    def __set_covariance_model(
        self, input_dimension: int, output_dimension: int
    ) -> None:
        """Set the covariance model of the Gaussian process.

        Args:
            input_dimension: The dimension of the transformed input space.
            output_dimension: The dimension of the transformed output space.

        Raises:
            ValueError: When the model has categorical input variables
                and several outputs,
                or when a categorical input variable has a single label.
        """
        if self._categorical_inputs and output_dimension > 1:
            msg = (
                "OTGaussianProcessRegressor supports categorical input variables, "
                f"here {pretty_repr(list(self._categorical_inputs))}, "
                "with a single output component only; "
                f"got an output dimension equal to {output_dimension}. "
                "Use one OTGaussianProcessRegressor per output component."
            )
            raise ValueError(msg)

        covariance_model = self._settings.covariance_model
        if isinstance(covariance_model, CovarianceModelImplementation):
            covariance_models = [covariance_model] * output_dimension
        elif isclass(covariance_model) or isinstance(covariance_model, CovarianceModel):
            covariance_models = [
                self.__get_covariance_model(covariance_model, input_dimension)
            ] * output_dimension
        else:
            covariance_models = [
                self.__get_covariance_model(model, input_dimension)
                for model in covariance_model
            ]

        if output_dimension == 1:
            self.__covariance_model = covariance_models[0]
        else:
            self.__covariance_model = TensorizedCovarianceModel(covariance_models)

    def __get_covariance_model(
        self, covariance_model: CovarianceModelType, input_dimension: int
    ) -> CovarianceModelImplementation:
        """Return the covariance model.

        Args:
            covariance_model: The initial covariance model.
            input_dimension: The dimension of the transformed input space.

        Returns:
            The covariance model.

        Raises:
            ValueError: When a categorical input variable has a single label.
        """
        if not isclass(covariance_model) and not isinstance(
            covariance_model, CovarianceModel
        ):
            return covariance_model

        if not self._categorical_inputs:
            # A transformer of the group of input variables
            # can change the dimension of the input space.
            return self.__create_kernel(covariance_model, input_dimension)

        # The numeric columns come first in the input data of the OpenTURNS objects,
        # followed by the columns of the categorical inputs.
        blocks = []
        numeric_size = len(self.__numeric_columns)
        if numeric_size:
            blocks.append(self.__create_kernel(covariance_model, numeric_size))

        for name, variable in self._categorical_inputs.items():
            n_labels = len(variable.labels)
            if n_labels < 2:
                msg = (
                    f"The categorical input variable {name!r} has {n_labels} "
                    "label; OTGaussianProcessRegressor expects at least 2 labels "
                    "to model it with a latent variable model. "
                    "Remove this constant input variable from the input names."
                )
                raise ValueError(msg)

            latent_dimension = max(
                1, min(self._settings.latent_dimension, n_labels - 1)
            )
            blocks.append(LatentVariableModel(n_labels, latent_dimension))

        if len(blocks) == 1:
            return blocks[0]

        return ProductCovarianceModel(blocks)

    def __create_kernel(
        self,
        covariance_model: CovarianceModel | type[CovarianceModelImplementation],
        dimension: int,
    ) -> CovarianceModelImplementation:
        """Create a kernel from a name or a class.

        Args:
            covariance_model: The name or the class of the covariance model.
            dimension: The input dimension of the kernel.

        Returns:
            The kernel.
        """
        if isclass(covariance_model):
            return covariance_model(dimension)

        cls, options = self.__covariance_model_to_class[covariance_model]
        kernel = cls(dimension)
        for k, v in options.items():
            getattr(kernel, k)(v)

        return kernel

    @property
    def use_hmat(self) -> bool:
        """Whether to use the HMAT linear algebra method or LAPACK.

        When the settings let the model choose,
        it uses HMAT if OpenTURNS has HMat support
        and the learning dataset has more than `max_size_for_lapack` samples.

        Raises:
            ValueError: When setting it to `True`
                while OpenTURNS has been built without HMat support.
        """
        use_hmat = self._settings.use_hmat
        if use_hmat is None:
            return (
                self._hmat_is_available
                and len(self.learning_set) > self.max_size_for_lapack
            )

        return use_hmat

    @use_hmat.setter
    def use_hmat(self, use_hmat: bool) -> None:
        if use_hmat and not self._hmat_is_available:
            msg = (
                "HMAT cannot be used as OpenTURNS has been built without HMat support; "
                "use LAPACK with use_hmat=False."
            )
            raise ValueError(msg)

        # The settings hold the value for the getter
        # and for the models built from them, e.g. by a resampling;
        # copy them so that the settings object of the user is left unchanged.
        self._settings = self._settings.model_validate({
            **dict(self._settings),
            "use_hmat": use_hmat,
        })

    def __setstate__(self, state: StrKeyMapping) -> None:
        super().__setstate__(state)
        # A model saved before the reordering of the input columns
        # has no such attribute and uses the order of the transformed input data.
        if "_OTGaussianProcessRegressor__input_order" not in self.__dict__:
            self.__input_order = None

        if "_OTGaussianProcessRegressor__inverse_input_order" not in self.__dict__:
            self.__inverse_input_order = (
                None if self.__input_order is None else argsort(self.__input_order)
            )

        if self._settings.use_hmat and not self._hmat_is_available:
            logger.warning(
                "The Gaussian process regressor was saved with use_hmat=True "
                "but OpenTURNS has been built without HMat support; "
                "it keeps its HMAT fit and will use LAPACK at the next learn()."
            )
            self.use_hmat = False

    def _fit(self, input_data: RealArray, output_data: RealArray) -> None:
        input_dimension = input_data.shape[1]
        input_names = self.__get_ordered_input_names()
        sizes = self._transformed_input_sizes
        input_slices = self._compute_slices(input_names, sizes)
        if input_names == self.input_names:
            self.__input_order = None
            self.__inverse_input_order = None
        else:
            original_slices = self._compute_slices(self.input_names, sizes)
            self.__input_order = array([
                column
                for name in input_names
                for column in range(
                    original_slices[name].start, original_slices[name].stop
                )
            ])
            self.__inverse_input_order = argsort(self.__input_order)
            input_data = input_data[:, self.__input_order]

        self.__numeric_columns = self.__get_numeric_columns(
            input_dimension, input_slices
        )
        self.__set_covariance_model(input_dimension, output_data.shape[1])
        ranges = ptp(input_data[:, self.__numeric_columns], axis=0)
        self.__numeric_ranges = where(ranges > 0, ranges, 1.0)
        # The linear algebra method is a global setting of OpenTURNS:
        # set it from this model for the fit only, then restore the previous one.
        if self.use_hmat:
            settings = {
                "GaussianProcessFitter-LinearAlgebra": "HMAT",
                "HMatrix-AssemblyEpsilon": self.hmatrix_assembly_epsilon,
                "HMatrix-RecompressionEpsilon": self.hmatrix_recompression_epsilon,
            }
        else:
            settings = {"GaussianProcessFitter-LinearAlgebra": "LAPACK"}

        with _set_resource_map(settings):
            with _hide_openturns_log():
                basis = self.__create_trend_basis(input_data.shape[1])
                multioutput_basis = Basis([
                    AggregatedFunction([basis.build(k)] * output_data.shape[1])
                    for k in range(basis.getSize())
                ])
                algo = GaussianProcessFitter(
                    input_data, output_data, self.__covariance_model, multioutput_basis
                )

            default_bounds = self.__compute_default_optimization_bounds(
                algo.getOptimizationBounds()
            )
            optimization_space = self._settings.optimization_space
            if optimization_space is not None and optimization_space.dimension:
                bounds = self.__compute_optimization_bounds(
                    optimization_space, default_bounds, input_slices
                )
            else:
                bounds = default_bounds

            algo.setOptimizationBounds(bounds)

            if self._settings.multi_start_algo_settings is None:
                optimizer = self.__optimizer
            else:
                doe_algo = doe_library_factory.create(
                    self._settings.multi_start_algo_settings.target_class_name
                )
                design_space = DesignSpace()
                design_space.add_real_variable(
                    "x",
                    size=bounds.getDimension(),
                    lower_bound=bounds.getLowerBound(),
                    upper_bound=bounds.getUpperBound(),
                )
                optimizer = MultiStart(
                    self.__optimizer,
                    doe_algo.sample_space(
                        design_space, settings=self._settings.multi_start_algo_settings
                    ),
                )

            algo.setOptimizationAlgorithm(optimizer)
            algo.run()
            regression = GaussianProcessRegression(algo.getResult())
            regression.run()
            self.algo = GaussianProcessRegressionResult(regression.getResult())

    def __create_trend_basis(self, input_dimension: int) -> Basis:
        """Create the basis of the trend.

        The functions of the basis depend only on the numeric inputs,
        as the positions of the labels of the categorical inputs are not ordered.

        Args:
            input_dimension: The dimension of the transformed input space.

        Returns:
            The basis of the trend.
        """
        factory = self.__trend_to_factory[self.__trend]
        columns = self.__numeric_columns
        if self.__trend == Trend.CONSTANT or len(columns) == input_dimension:
            return factory(input_dimension).build()

        basis = factory(len(columns)).build()
        selection = Matrix(len(columns), input_dimension)
        for row, column in enumerate(columns):
            selection[row, column] = 1.0

        select = LinearFunction(Point(input_dimension), Point(len(columns)), selection)
        return Basis([
            ComposedFunction(basis.build(k), select) for k in range(basis.getSize())
        ])

    def __get_ordered_input_names(self) -> list[str]:
        """Return the input names in the order of the OpenTURNS objects.

        With categorical input variables
        and a covariance model given as a name or a class,
        the numeric input variables come first, in their original order,
        followed by the categorical ones,
        so that a single covariance model applies to all the numeric columns.
        An OpenTURNS covariance model instance is applied as is
        to the input variables in their original order.

        Returns:
            The input names in the order of the OpenTURNS objects.
        """
        input_names = list(self.input_names)
        if not self._categorical_inputs:
            return input_names

        covariance_model = self._settings.covariance_model
        if not (
            isinstance(
                covariance_model, CovarianceModelImplementation | CovarianceModel
            )
            or isclass(covariance_model)
        ):
            # A sequence of covariance models, of size 1 with categorical inputs.
            covariance_model = covariance_model[0]

        if isinstance(covariance_model, CovarianceModelImplementation):
            return input_names

        return [
            name for name in input_names if name not in self._categorical_inputs
        ] + list(self._categorical_inputs)

    def __get_numeric_columns(
        self, input_dimension: int, input_slices: Mapping[str, slice]
    ) -> list[int]:
        """Return the numeric columns of the input data of the OpenTURNS objects.

        Args:
            input_dimension: The dimension of the transformed input space.
            input_slices: The column slices of the input variables
                in the input data of the OpenTURNS objects.

        Returns:
            The numeric columns of the input data of the OpenTURNS objects.
        """
        if not self._categorical_inputs:
            return list(range(input_dimension))

        return [
            column
            for name, columns in input_slices.items()
            if name not in self._categorical_inputs
            for column in range(columns.start, columns.stop)
        ]

    @staticmethod
    def __compute_default_optimization_bounds(bounds: Interval) -> Interval:
        """Widen the zero-width default bounds of the covariance model parameters.

        OpenTURNS computes the default bounds from the learning data,
        e.g. as a scale factor times the range of an input column,
        so the bounds of a constant input column have a zero width,
        which makes the optimization fail.
        Such a bound is replaced by the interval defined by
        the `ResourceMap` keys `GaussianProcessFitter-DefaultOptimizationLowerBound`
        and `GaussianProcessFitter-DefaultOptimizationUpperBound`.

        Args:
            bounds: The default bounds computed by OpenTURNS.

        Returns:
            The default bounds without zero-width component.
        """
        lower_bounds = array(bounds.getLowerBound())
        upper_bounds = array(bounds.getUpperBound())
        degenerate = upper_bounds <= lower_bounds
        lower_bounds[degenerate] = ResourceMap.GetAsScalar(
            "GaussianProcessFitter-DefaultOptimizationLowerBound"
        )
        upper_bounds[degenerate] = ResourceMap.GetAsScalar(
            "GaussianProcessFitter-DefaultOptimizationUpperBound"
        )
        return Interval(Point(lower_bounds), Point(upper_bounds))

    def __compute_optimization_bounds(
        self,
        optimization_space: DesignSpace,
        default_bounds: Interval,
        input_slices: Mapping[str, slice],
    ) -> Interval:
        """Compute the bounds of the covariance model parameters to optimize.

        The parameters to optimize start with the scale parameters,
        one per input column of the OpenTURNS objects,
        named `scale_k` for the column `k`,
        followed by the other active parameters,
        e.g. the amplitudes `amplitude_j` of the outputs
        (except for a single output, whose amplitude is estimated analytically)
        and the latent variables.
        The amplitude of an output is the standard deviation of its Gaussian process,
        not to be confused with the range of an input column.

        A variable of the optimization space is named after an input variable
        and bounds the scale parameters of its columns in the transformed input data;
        with several outputs,
        it can also include the bounds of the amplitudes after those of the scales.
        The bounds of the other parameters are the default ones,
        computed by OpenTURNS from the covariance model and the learning data,
        except the zero-width ones, e.g. of a constant input,
        which are replaced by the bounds of the `ResourceMap` keys
        `GaussianProcessFitter-DefaultOptimizationLowerBound`
        and `GaussianProcessFitter-DefaultOptimizationUpperBound`.

        Args:
            optimization_space: The space of the parameters to optimize.
            default_bounds: The default bounds of the parameters to optimize.
            input_slices: The column slices of the input variables
                in the input data of the OpenTURNS objects.

        Returns:
            The bounds of the covariance model parameters to optimize.

        Raises:
            ValueError: When the transformer of the group of input variables
                reduces the dimension,
                when a variable of the optimization space
                is not an input variable,
                when its size is not consistent with the input variable
                or when the covariance model has no such parameter to optimize.
        """
        input_group = self.learning_set.input_group
        if self._transform_input_group and self._reduces_dimension(
            self.transformer[input_group]
        ):
            msg = (
                "The optimization space cannot be used "
                f"when the transformer of the group {input_group!r} "
                f"({self.transformer[input_group].__class__.__name__}) "
                "reduces the dimension, "
                "as the transformed input columns are not related to input variables; "
                "set the optimization space to None "
                "or a transformer per input variable."
            )
            raise ValueError(msg)

        lower_bounds = array(default_bounds.getLowerBound())
        upper_bounds = array(default_bounds.getUpperBound())
        covariance_model = self.__covariance_model
        description = covariance_model.getFullParameterDescription()
        parameter_names = [
            description[i] for i in covariance_model.getActiveParameter()
        ]
        if len(parameter_names) > len(lower_bounds):
            # The amplitude of a single output is estimated analytically.
            parameter_names.remove("amplitude_0")

        name_to_index = {name: index for index, name in enumerate(parameter_names)}
        # The output dimension after transformation, e.g. a dimension reduction.
        n_outputs = covariance_model.getOutputDimension()
        for name, variable in optimization_space.variables.items():
            if name not in input_slices:
                msg = (
                    f"The variable {name!r} of the optimization space "
                    "is not an input variable; "
                    f"the input variables are {pretty_repr(self.input_names)}."
                )
                raise ValueError(msg)

            columns = input_slices[name]
            names = [f"scale_{k}" for k in range(columns.start, columns.stop)]
            if n_outputs > 1 and variable.size == len(names) + n_outputs:
                names.extend(f"amplitude_{k}" for k in range(n_outputs))

            if variable.size != len(names):
                if len(names) == self.sizes[name]:
                    expected = f"the size of the input variable, {len(names)}"
                else:
                    expected = (
                        "the size of the input variable after its dimension "
                        f"reduction, {len(names)}"
                    )

                if n_outputs > 1:
                    expected += (
                        ", or this size plus the output dimension, "
                        f"{len(names) + n_outputs}"
                    )

                msg = (
                    f"The size of the variable {name!r} of the optimization space "
                    f"is {variable.size}; expected {expected}."
                )
                raise ValueError(msg)

            for parameter_name, lower_bound, upper_bound in zip(
                names, variable.lower_bound, variable.upper_bound, strict=True
            ):
                index = name_to_index.get(parameter_name)
                if index is None:
                    msg = (
                        f"The covariance model has no parameter {parameter_name!r} "
                        f"to optimize for the variable {name!r} "
                        "of the optimization space."
                    )
                    raise ValueError(msg)

                lower_bounds[index] = lower_bound
                upper_bounds[index] = upper_bound

        return Interval(lower_bounds, upper_bounds)

    def __reorder_input_columns(self, input_data: RealArray) -> RealArray:
        """Order the columns of the transformed input data as the OpenTURNS objects.

        Args:
            input_data: The transformed input data,
                whose last axis is the input one.

        Returns:
            The input data whose columns are in the order of the OpenTURNS objects.
        """
        if self.__input_order is None:
            return input_data

        return input_data[..., self.__input_order]

    def __restore_input_order(self, derivatives: RealArray, n_axes: int) -> RealArray:
        """Order the input axes of derivatives as the transformed input data.

        Args:
            derivatives: The derivatives whose last axes are input axes
                in the order of the OpenTURNS objects.
            n_axes: The number of input axes, at the end.

        Returns:
            The derivatives whose input axes are in the order
            of the transformed input data.
        """
        inverse_order = self.__inverse_input_order
        if inverse_order is None:
            return derivatives

        if n_axes == 1:
            return derivatives[..., inverse_order]

        return derivatives[..., inverse_order[:, None], inverse_order]

    def _predict(self, input_data: RealArray) -> RealArray:
        input_data = self.__reorder_input_columns(input_data)
        return atleast_2d(self.algo.getConditionalMean(input_data))

    def _predict_std(self, input_data: RealArray) -> RealArray:  # noqa: D102
        input_data = self.__reorder_input_columns(input_data)
        return (
            array([
                (diag(self.algo.getConditionalCovariance(input_datum))).tolist()
                for input_datum in input_data
            ]).clip(min=0)
            ** 0.5
        )

    def _predict_jacobian(self, input_data: RealArray) -> RealArray:
        if self._categorical_inputs:
            jacobian = self.__approximate_jacobian(
                self.__reorder_input_columns(input_data)
            )
            return self.__restore_input_order(jacobian, 1)

        gradient = self.algo.getMetaModel().gradient
        return array([array(gradient(Point(data))).T for data in input_data])

    def _predict_hessian(self, input_data: RealArray) -> RealArray:
        if self._categorical_inputs:
            hessian = self.__approximate_hessian(
                self.__reorder_input_columns(input_data)
            )
            return self.__restore_input_order(hessian, 2)

        hessian = self.algo.getMetaModel().getHessian().hessian
        return array([array(hessian(Point(data))).T for data in input_data])

    def __approximate_jacobian(self, input_data: RealArray) -> RealArray:
        """Approximate the Jacobian with respect to the numeric inputs.

        OpenTURNS differentiates the metamodel with respect to all the inputs,
        which fails for a latent variable model
        since the categorical coordinates are perturbed.
        Centered finite differences of the metamodel are used instead,
        with perturbations of the numeric coordinates only.
        The derivatives with respect to the categorical coordinates are zero
        by convention, since the labels have no order.

        The Gaussian process is smooth.
        The step of a numeric input is 1e-6 times its range in the learning data
        (relative truncation error of order 1e-12,
        relative rounding error of order 1e-10).

        Args:
            input_data: The transformed input data with shape (n_samples, n_inputs),
                whose columns are in the order of the OpenTURNS objects.

        Returns:
            The Jacobian data with shape (n_samples, n_outputs, n_inputs),
            whose input axis is in the order of the OpenTURNS objects.
        """
        columns = self.__numeric_columns
        n_samples, n_inputs = input_data.shape
        jacobian = zeros((n_samples, self.__get_output_dimension(), n_inputs))
        if not columns:
            return jacobian

        steps = 1e-6 * self.__numeric_ranges
        directions = steps[:, None] * eye(n_inputs)[columns]
        values = self.__evaluate_metamodel(
            input_data, vstack((directions, -directions))
        )
        plus, minus = values.reshape(2, len(columns), n_samples, -1)
        jacobian[..., columns] = moveaxis(
            (plus - minus) / (2 * steps[:, None, None]), 0, -1
        )
        return jacobian

    def __approximate_hessian(self, input_data: RealArray) -> RealArray:
        """Approximate the Hessian with respect to the numeric inputs.

        Centered finite differences of the metamodel are used
        for the same reason as in the approximation of the Jacobian.
        The second derivatives with respect to the categorical coordinates are zero
        by convention, since the labels have no order.

        The Gaussian process is smooth.
        The step of a numeric input is 1e-4 times its range in the learning data
        (relative truncation error of order 1e-8,
        relative rounding error of order 1e-8,
        the latter being divided by the square of the relative step).
        The diagonal terms use the 3-point stencil centered at the input data
        and the cross terms the 4-point stencil.

        Args:
            input_data: The transformed input data with shape (n_samples, n_inputs),
                whose columns are in the order of the OpenTURNS objects.

        Returns:
            The Hessian data with shape (n_samples, n_outputs, n_inputs, n_inputs),
            whose input axes are in the order of the OpenTURNS objects.
        """
        columns = array(self.__numeric_columns, dtype=int)
        n_samples, n_inputs = input_data.shape
        hessian = zeros((n_samples, self.__get_output_dimension(), n_inputs, n_inputs))
        if not columns.size:
            return hessian

        steps = 1e-4 * self.__numeric_ranges
        directions = steps[:, None] * eye(n_inputs)[columns]
        i, j = (
            array(list(combinations(range(len(columns)), 2)), dtype=int)
            .reshape(-1, 2)
            .T
        )
        first, second = directions[i], directions[j]
        values = self.__evaluate_metamodel(
            input_data,
            vstack((
                zeros((1, n_inputs)),
                directions,
                -directions,
                first + second,
                first - second,
                second - first,
                -first - second,
            )),
        )
        center = values[0]
        plus, minus = values[1 : 1 + 2 * len(columns)].reshape(
            2, len(columns), n_samples, -1
        )
        diagonal = (plus - 2 * center + minus) / steps[:, None, None] ** 2
        hessian[..., columns, columns] = moveaxis(diagonal, 0, -1)
        if not i.size:
            # A single numeric input column has no cross terms.
            return hessian

        plus_plus, plus_minus, minus_plus, minus_minus = values[
            1 + 2 * len(columns) :
        ].reshape(4, len(i), n_samples, -1)
        cross = (plus_plus - plus_minus - minus_plus + minus_minus) / (
            4 * (steps[i] * steps[j])[:, None, None]
        )
        hessian[..., columns[i], columns[j]] = moveaxis(cross, 0, -1)
        hessian[..., columns[j], columns[i]] = moveaxis(cross, 0, -1)
        return hessian

    def __evaluate_metamodel(
        self, input_data: RealArray, shifts: RealArray
    ) -> RealArray:
        """Evaluate the metamodel at the input data shifted by several vectors.

        Args:
            input_data: The transformed input data with shape (n_samples, n_inputs).
            shifts: The shift vectors with shape (n_shifts, n_inputs).

        Returns:
            The evaluations with shape (n_shifts, n_samples, n_outputs).
        """
        n_samples, n_inputs = input_data.shape
        points = (input_data[None] + shifts[:, None]).reshape(-1, n_inputs)
        values = array(self.algo.getMetaModel()(Sample(points)))
        return values.reshape(len(shifts), n_samples, -1)

    def __get_output_dimension(self) -> int:
        """Return the dimension of the transformed output space.

        Returns:
            The dimension of the transformed output space,
            which can differ from the output dimension
            with an output transformer reducing the dimension.
        """
        return self.algo.getMetaModel().getOutputDimension()

    @RegressionDataFormatters.format_input_output(input_axis=1)
    def compute_samples(  # noqa: D102
        self, input_data: InputDataType, n_samples: int, seed: int | None = None
    ) -> DataType:
        RandomGenerator.SetSeed(self._seeder.get_seed(seed))
        input_data = Sample(self.__reorder_input_columns(input_data))
        trend_vector = array(self.algo.getConditionalMean(input_data))
        covariance_matrix = self.algo.getConditionalCovariance(input_data)
        mesh = Mesh(input_data)
        covariance_model = UserDefinedCovarianceModel(mesh, covariance_matrix)
        process = GaussianProcess(covariance_model, mesh)
        return array(process.getSample(n_samples)) + trend_vector

    def _predict_covariance(self, input_data: RealArray) -> RealArray:  # noqa: D102
        input_data = self.__reorder_input_columns(input_data)
        return array(self.algo.getConditionalCovariance(input_data))
