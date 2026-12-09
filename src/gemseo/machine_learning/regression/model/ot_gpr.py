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
from types import MappingProxyType
from typing import TYPE_CHECKING
from typing import ClassVar
from typing import Final

from numpy import array
from numpy import atleast_2d
from numpy import diag
from openturns import AbsoluteExponential
from openturns import AggregatedFunction
from openturns import Basis
from openturns import ConstantBasisFactory
from openturns import CovarianceModelImplementation
from openturns import ExponentialModel
from openturns import GaussianProcess
from openturns import GaussianProcessFitter
from openturns import GaussianProcessRegression
from openturns import Interval
from openturns import LinearBasisFactory
from openturns import Log
from openturns import MaternModel
from openturns import Mesh
from openturns import MultiStart
from openturns import PlatformInfo
from openturns import Point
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

if TYPE_CHECKING:
    from collections.abc import Generator
    from collections.abc import Mapping

    from openturns import OptimizationAlgorithmImplementation

    from gemseo.machine_learning.core.model.base_ml_model import DataType
    from gemseo.machine_learning.regression.model.ot_gpr_settings import (
        CovarianceModelType,
    )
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

    __optimization_space: Interval
    """The covariance model parameter space."""

    __optimizer: OptimizationAlgorithmImplementation
    """The solver used to optimize the covariance model parameters."""

    __trend: Trend
    """The name of the trend."""

    settings_class: ClassVar[type[OTGaussianProcessRegressor_Settings]] = (
        OTGaussianProcessRegressor_Settings
    )

    def _post_init(self):
        super()._post_init()
        lower_bounds = []
        upper_bounds = []
        template = "GeneralLinearModelAlgorithm-DefaultOptimization{}Bound"
        default_lower_bound = ResourceMap.GetAsScalar(template.format("Lower"))
        default_upper_bound = ResourceMap.GetAsScalar(template.format("Upper"))
        if self._settings.optimization_space is None:
            optimization_space = DesignSpace()
        else:
            optimization_space = self._settings.optimization_space

        for input_name in self.input_names:
            if input_name in optimization_space:
                variable = optimization_space.variables[input_name]
                lower_bound = variable.lower_bound
                upper_bound = variable.upper_bound
            else:
                n = self.sizes[input_name]
                if self.output_dimension > 1:
                    n += self.output_dimension
                lower_bound = [default_lower_bound] * n
                upper_bound = [default_upper_bound] * n

            lower_bounds.extend(lower_bound)
            upper_bounds.extend(upper_bound)

        self.__optimization_space = Interval(lower_bounds, upper_bounds)
        self.__optimizer = self._settings.optimizer
        self.__trend = self._settings.trend
        if self._settings.use_hmat is not None:
            # Check that OpenTURNS supports the linear algebra method.
            self.use_hmat = self._settings.use_hmat

        covariance_model = self._settings.covariance_model
        if isinstance(covariance_model, CovarianceModelImplementation):
            covariance_models = [covariance_model] * self.output_dimension
        elif isclass(covariance_model) or isinstance(covariance_model, CovarianceModel):
            covariance_models = [
                self.__get_covariance_model(covariance_model)
            ] * self.output_dimension
        else:
            covariance_models = list(covariance_model)
            for i, model in enumerate(covariance_model):
                covariance_models[i] = self.__get_covariance_model(model)

        if self.output_dimension == 1:
            self.__covariance_model = covariance_models[0]
        else:
            self.__covariance_model = TensorizedCovarianceModel(covariance_models)

    def __get_covariance_model(
        self, covariance_model: CovarianceModelType
    ) -> CovarianceModelImplementation:
        """Return the covariance model.

        Args:
            covariance_model: The initial covariance model.

        Returns:
            The covariance model.
        """
        if isclass(covariance_model):
            return covariance_model(self.input_dimension)

        if isinstance(covariance_model, CovarianceModel):
            cls, options = self.__covariance_model_to_class[covariance_model]
            covariance_model = cls(self.input_dimension)
            for k, v in options.items():
                getattr(covariance_model, k)(v)

            return covariance_model

        return covariance_model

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
        if self._settings.use_hmat and not self._hmat_is_available:
            logger.warning(
                "The Gaussian process regressor was saved with use_hmat=True "
                "but OpenTURNS has been built without HMat support; "
                "it keeps its HMAT fit and will use LAPACK at the next learn()."
            )
            self.use_hmat = False

    def _fit(self, input_data: RealArray, output_data: RealArray) -> None:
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
                basis = self.__trend_to_factory[self.__trend](
                    input_data.shape[1]
                ).build()
                multioutput_basis = Basis([
                    AggregatedFunction([basis.build(k)] * output_data.shape[1])
                    for k in range(basis.getSize())
                ])
                algo = GaussianProcessFitter(
                    input_data, output_data, self.__covariance_model, multioutput_basis
                )

            if self._settings.multi_start_algo_settings is None:
                optimizer = self.__optimizer
            else:
                doe_algo = doe_library_factory.create(
                    self._settings.multi_start_algo_settings.target_class_name
                )
                design_space = DesignSpace()
                design_space.add_real_variable(
                    "x",
                    size=self.__optimization_space.getDimension(),
                    lower_bound=self.__optimization_space.getLowerBound(),
                    upper_bound=self.__optimization_space.getUpperBound(),
                )
                optimizer = MultiStart(
                    self.__optimizer,
                    doe_algo.sample_space(
                        design_space, settings=self._settings.multi_start_algo_settings
                    ),
                )

            algo.setOptimizationAlgorithm(optimizer)
            algo.setOptimizationBounds(self.__optimization_space)
            algo.run()
            regression = GaussianProcessRegression(algo.getResult())
            regression.run()
            self.algo = GaussianProcessRegressionResult(regression.getResult())

    def _predict(self, input_data: RealArray) -> RealArray:
        return atleast_2d(self.algo.getConditionalMean(input_data))

    def _predict_std(self, input_data: RealArray) -> RealArray:  # noqa: D102
        return (
            array([
                (diag(self.algo.getConditionalCovariance(input_datum))).tolist()
                for input_datum in input_data
            ]).clip(min=0)
            ** 0.5
        )

    def _predict_jacobian(self, input_data: RealArray) -> RealArray:
        gradient = self.algo.getMetaModel().gradient
        return array([array(gradient(Point(data))).T for data in input_data])

    def _predict_hessian(self, input_data: RealArray) -> RealArray:
        hessian = self.algo.getMetaModel().getHessian().hessian
        return array([array(hessian(Point(data))).T for data in input_data])

    @RegressionDataFormatters.format_input_output(input_axis=1)
    def compute_samples(  # noqa: D102
        self, input_data: DataType, n_samples: int, seed: int | None = None
    ) -> DataType:
        RandomGenerator.SetSeed(self._seeder.get_seed(seed))
        input_data = Sample(input_data)
        trend_vector = array(self.algo.getConditionalMean(input_data))
        covariance_matrix = self.algo.getConditionalCovariance(input_data)
        mesh = Mesh(input_data)
        covariance_model = UserDefinedCovarianceModel(mesh, covariance_matrix)
        process = GaussianProcess(covariance_model, mesh)
        return array(process.getSample(n_samples)) + trend_vector

    def _predict_covariance(self, input_data: RealArray) -> RealArray:  # noqa: D102
        return array(self.algo.getConditionalCovariance(input_data))
