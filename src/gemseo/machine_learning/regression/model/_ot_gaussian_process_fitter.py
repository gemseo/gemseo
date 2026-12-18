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
"""Creation of an OpenTURNS Gaussian process fitter."""

from __future__ import annotations

from contextlib import contextmanager
from types import MappingProxyType
from typing import TYPE_CHECKING
from typing import Final

from numpy import array
from openturns import AggregatedFunction
from openturns import Basis
from openturns import ComposedFunction
from openturns import ConstantBasisFactory
from openturns import GaussianProcessFitter
from openturns import Interval
from openturns import LinearBasisFactory
from openturns import LinearFunction
from openturns import Matrix
from openturns import MultiStart
from openturns import Point
from openturns import QuadraticBasisFactory
from openturns import ResourceMap

from gemseo.doe.factory import doe_library_factory
from gemseo.machine_learning.regression.model.base_ot_gaussian_process_settings import (
    Trend,
)
from gemseo.space.design import DesignSpace
from gemseo.util._openturns import hide_log
from gemseo.util._openturns import set_resource_map
from gemseo.util.string import pretty_repr

if TYPE_CHECKING:
    from collections.abc import Generator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from openturns import BasisFactory
    from openturns import CovarianceModelImplementation
    from openturns import OptimizationAlgorithmImplementation

    from gemseo.doe.core.base_doe_settings import BaseDOESettings
    from gemseo.machine_learning.regression.model.base_ot_gaussian_process_settings import (  # noqa: E501
        BaseOTGaussianProcessSettings,
    )
    from gemseo.util.typing import RealArray

_trend_to_factory: Final[Mapping[Trend, type[BasisFactory]]] = MappingProxyType({
    Trend.CONSTANT: ConstantBasisFactory,
    Trend.LINEAR: LinearBasisFactory,
    Trend.QUADRATIC: QuadraticBasisFactory,
})
"""The map from the name of a trend to the factory of its basis."""


@contextmanager
def set_linear_algebra(
    use_hmat: bool,
    hmatrix_assembly_epsilon: float,
    hmatrix_recompression_epsilon: float,
) -> Generator[None, None, None]:
    """Set temporarily the linear algebra method of the Gaussian process fitter.

    The linear algebra method is a global setting of OpenTURNS,
    so the previous one is restored on exit,
    even if an exception is raised.

    Args:
        use_hmat: Whether to use HMAT,
            otherwise LAPACK.
        hmatrix_assembly_epsilon: The epsilon for the assembly of the H-matrix.
            Used only when `use_hmat` is `True`.
        hmatrix_recompression_epsilon: The epsilon for the H-matrix recompression.
            Used only when `use_hmat` is `True`.

    Yields:
        Nothing;
        the linear algebra method is set while the context is active.
    """
    if use_hmat:
        settings = {
            "GaussianProcessFitter-LinearAlgebra": "HMAT",
            "HMatrix-AssemblyEpsilon": hmatrix_assembly_epsilon,
            "HMatrix-RecompressionEpsilon": hmatrix_recompression_epsilon,
        }
    else:
        settings = {"GaussianProcessFitter-LinearAlgebra": "LAPACK"}

    with set_resource_map(settings):
        yield


def _create_trend_basis(
    trend: Trend, input_dimension: int, trend_columns: Sequence[int] | None
) -> Basis:
    """Create the basis of the trend.

    Args:
        trend: The name of the trend.
        input_dimension: The dimension of the input data.
        trend_columns: The columns of the input data
            on which the functions of the basis depend.
            If `None`,
            they depend on all the columns.
            If empty,
            they depend on no column,
            i.e. the trend is constant.

    Returns:
        The basis of the trend.
    """
    factory = _trend_to_factory[trend]
    if (
        trend_columns is None
        or trend == Trend.CONSTANT
        or len(trend_columns) == input_dimension
    ):
        return factory(input_dimension).build()

    if not trend_columns:
        return ConstantBasisFactory(input_dimension).build()

    basis = factory(len(trend_columns)).build()
    selection = Matrix(len(trend_columns), input_dimension)
    for row, column in enumerate(trend_columns):
        selection[row, column] = 1.0

    select = LinearFunction(
        Point(input_dimension), Point(len(trend_columns)), selection
    )
    return Basis([
        ComposedFunction(basis.build(k), select) for k in range(basis.getSize())
    ])


def has_optimization_space(optimization_space: DesignSpace | None) -> bool:
    """Return whether an optimization space defines bounds.

    Args:
        optimization_space: The space of the parameters to optimize.

    Returns:
        Whether the space is neither `None` nor empty.
    """
    return optimization_space is not None and bool(optimization_space.dimension)


def _compute_default_optimization_bounds(bounds: Interval) -> Interval:
    """Widen the zero-width default bounds of the covariance model parameters.

    OpenTURNS computes the default bounds from the learning data,
    e.g. as a scale factor times the range of an input column,
    so the bounds of a constant input column have a zero width,
    which makes the optimization fail.
    Such a bound is replaced by the interval
    defined by the `ResourceMap` keys
    `GaussianProcessFitter-DefaultOptimizationLowerBound`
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


def _compute_optimization_bounds(
    optimization_space: DesignSpace,
    default_bounds: Interval,
    covariance_model: CovarianceModelImplementation,
    input_slices: Mapping[str, slice],
    input_sizes: Mapping[str, int],
) -> Interval:
    """Compute the bounds of the covariance model parameters to optimize.

    The parameters to optimize start with the scale parameters,
    one per input column,
    named `scale_k` for the column `k`,
    followed by the other active parameters,
    e.g. the amplitudes `amplitude_j` of the outputs
    (except for a single output, whose amplitude is estimated analytically)
    and the latent variables.
    The amplitude of an output is the standard deviation of its Gaussian process,
    not to be confused with the range of an input column.

    A variable of the optimization space is named after an input variable
    and bounds the scale parameters of its columns in the input data;
    with several outputs,
    it can also include the bounds of the amplitudes after those of the scales.
    The bounds of the other parameters are the default ones,
    computed by OpenTURNS from the covariance model and the learning data,
    except the zero-width ones,
    e.g. of a constant input,
    which are replaced by the bounds of the `ResourceMap` keys
    `GaussianProcessFitter-DefaultOptimizationLowerBound`
    and `GaussianProcessFitter-DefaultOptimizationUpperBound`.

    Args:
        optimization_space: The space of the parameters to optimize.
        default_bounds: The default bounds of the parameters to optimize.
        covariance_model: The covariance model.
        input_slices: The column slices of the input variables in the input data.
        input_sizes: The sizes of the input variables before their transformation.

    Returns:
        The bounds of the covariance model parameters to optimize.

    Raises:
        ValueError: When a variable of the optimization space
            is not an input variable,
            when its size is not consistent with the input variable
            or when the covariance model has no such parameter to optimize.
    """
    lower_bounds = array(default_bounds.getLowerBound())
    upper_bounds = array(default_bounds.getUpperBound())
    description = covariance_model.getFullParameterDescription()
    parameter_names = [description[i] for i in covariance_model.getActiveParameter()]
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
                f"the input variables are {pretty_repr(list(input_slices))}."
            )
            raise ValueError(msg)

        columns = input_slices[name]
        names = [f"scale_{k}" for k in range(columns.start, columns.stop)]
        if n_outputs > 1 and variable.size == len(names) + n_outputs:
            names.extend(f"amplitude_{k}" for k in range(n_outputs))

        if variable.size != len(names):
            if len(names) == input_sizes[name]:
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


def _create_optimizer(
    optimizer: OptimizationAlgorithmImplementation,
    multi_start_algo_settings: BaseDOESettings | None,
    bounds: Interval,
) -> OptimizationAlgorithmImplementation:
    """Create the optimizer of the covariance model parameters.

    Args:
        optimizer: The solver used to optimize the covariance model parameters.
        multi_start_algo_settings: The settings of the DOE algorithm
            generating the starting points of a multi-start optimization.
            If `None`,
            do not use multi-start optimization.
        bounds: The bounds of the covariance model parameters.

    Returns:
        The optimizer,
        wrapped in a multi-start one when required.
    """
    if multi_start_algo_settings is None:
        return optimizer

    doe_algo = doe_library_factory.create(multi_start_algo_settings.target_class_name)
    design_space = DesignSpace()
    design_space.add_real_variable(
        "x",
        size=bounds.getDimension(),
        lower_bound=bounds.getLowerBound(),
        upper_bound=bounds.getUpperBound(),
    )
    return MultiStart(
        optimizer,
        doe_algo.sample_space(design_space, settings=multi_start_algo_settings),
    )


def create_gaussian_process_fitter(
    settings: BaseOTGaussianProcessSettings,
    input_data: RealArray,
    output_data: RealArray,
    covariance_model: CovarianceModelImplementation,
    input_slices: Mapping[str, slice],
    input_sizes: Mapping[str, int],
    trend_columns: Sequence[int] | None = None,
) -> GaussianProcessFitter:
    """Create a Gaussian process fitter from settings, without running it.

    The caller builds the covariance model
    and orders the columns of the input data,
    so the fitter only sets the trend,
    the bounds and the optimizer of the covariance model parameters.
    The bounds of the parameters missing from the optimization space
    are those of OpenTURNS,
    and the starting points of a multi-start optimization
    sample the bounds of all the parameters.

    The linear algebra method is a global setting of OpenTURNS
    that `GaussianProcessFitter` reads when it is created,
    so call this function and run the fitter inside `set_linear_algebra`.

    Args:
        settings: The settings of the Gaussian process.
        input_data: The input data,
            shaped as `(n_samples, input_dimension)`.
        output_data: The output data,
            shaped as `(n_samples, output_dimension)`.
        covariance_model: The covariance model,
            whose input dimension is the one of `input_data`
            and whose output dimension is the one of `output_data`.
        input_slices: The column slices of the input variables in `input_data`,
            used to place the bounds of the optimization space.
        input_sizes: The sizes of the input variables before their transformation,
            used in the error message about the size of a variable
            of the optimization space.
        trend_columns: The columns of the input data
            on which the functions of the trend depend.
            If `None`,
            they depend on all the columns.
            If empty,
            they depend on no column,
            i.e. the trend is constant.

    Returns:
        The configured fitter.

    Raises:
        ValueError: When a variable of the optimization space
            is not an input variable,
            when its size is not consistent with the input variable
            or when the covariance model has no such parameter to optimize.
    """
    input_dimension = input_data.shape[1]
    with hide_log():
        basis = _create_trend_basis(settings.trend, input_dimension, trend_columns)
        multi_output_basis = Basis([
            AggregatedFunction([basis.build(k)] * output_data.shape[1])
            for k in range(basis.getSize())
        ])
        fitter = GaussianProcessFitter(
            input_data, output_data, covariance_model, multi_output_basis
        )

    default_bounds = _compute_default_optimization_bounds(
        fitter.getOptimizationBounds()
    )
    optimization_space = settings.optimization_space
    if has_optimization_space(optimization_space):
        bounds = _compute_optimization_bounds(
            optimization_space,
            default_bounds,
            covariance_model,
            input_slices,
            input_sizes,
        )
    else:
        bounds = default_bounds

    fitter.setOptimizationBounds(bounds)
    fitter.setOptimizationAlgorithm(
        _create_optimizer(
            settings.optimizer, settings.multi_start_algo_settings, bounds
        )
    )
    return fitter
