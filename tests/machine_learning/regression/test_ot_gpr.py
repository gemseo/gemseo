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
"""Test the interface to the OpenTURNS' Kriging."""

from __future__ import annotations

import logging
import pickle
from types import MappingProxyType
from typing import TYPE_CHECKING
from typing import Any
from typing import Final
from unittest import mock
from unittest.mock import Mock

import openturns
import pytest
from numpy import array
from numpy import diag
from numpy import hstack
from numpy import linspace
from numpy import ones
from numpy import sin
from numpy import stack
from numpy import zeros
from numpy.random import default_rng
from numpy.testing import assert_allclose
from numpy.testing import assert_equal
from openturns import CovarianceMatrix
from openturns import GaussianProcessConditionalCovariance
from openturns import GaussianProcessFitter
from openturns import GeneralizedExponential
from openturns import MaternModel
from openturns import NLopt
from openturns import PlatformInfo
from openturns import ResourceMap
from openturns import SquaredExponential
from openturns import TensorizedCovarianceModel
from packaging import version
from pydantic import ValidationError
from scipy.optimize import rosen

from gemseo import execute_algo
from gemseo.core.function.array_function import ArrayFunction
from gemseo.dataset.io_dataset import IODataset
from gemseo.doe.openturns.settings.ot_opt_lhs import OT_OPT_LHS_Settings
from gemseo.doe.scipy.settings.lhs import LHS_Settings
from gemseo.enum import OTCovarianceModel
from gemseo.enum import OTTrend
from gemseo.machine_learning import RegressorChain_Settings
from gemseo.machine_learning.regression.model import RegressorChain
from gemseo.machine_learning.regression.model.ot_gpr import OTGaussianProcessRegressor
from gemseo.machine_learning.regression.model.ot_gpr_settings import (
    OTGaussianProcessRegressor_Settings,
)
from gemseo.machine_learning.regression.quality import R2Measure
from gemseo.machine_learning.transformer.dimension_reduction.pca import PCA
from gemseo.problem.optimization.rosenbrock import Rosenbrock
from gemseo.space.design import DesignSpace
from gemseo.util.testing.helper import assert_exception

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from numpy import ndarray


_max_size_for_lapack: Final[int] = 9
"""The maximum learning sample size to use LAPACK in this module."""


@pytest.fixture(autouse=True, scope="module")
def _hmat_settings() -> Iterator[None]:
    """Set the class attributes of the HMAT-based Kriging for this module only.

    The epsilons are reduced to make the HMAT-based Kriging interpolating,
    and the maximum learning sample size to use LAPACK is reduced
    to accelerate the tests.
    Setting them at import would leak to the other tests of the session.
    """
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(
            OTGaussianProcessRegressor, "hmatrix_assembly_epsilon", 1e-10
        )
        monkeypatch.setattr(
            OTGaussianProcessRegressor, "hmatrix_recompression_epsilon", 1e-10
        )
        monkeypatch.setattr(
            OTGaussianProcessRegressor, "max_size_for_lapack", _max_size_for_lapack
        )
        yield


def func(x: ndarray) -> float:
    """Return the sum of the components of a vector.

    Args:
        x: A vector.

    Returns:
        The sum of the components of the vector.
    """
    return sum(x)


@pytest.fixture(scope="module")
def problem() -> Rosenbrock:
    """The Rosenbrock problem with an observable summing the inputs."""
    rosenbrock = Rosenbrock()
    rosenbrock.add_observable(ArrayFunction(func, name="sum"))
    return rosenbrock


@pytest.fixture(scope="module")
def dataset(problem) -> IODataset:
    """A 9-length full-factorial sampling of the Rosenbrock problem."""
    execute_algo(problem, algo_name="PYDOE_FULLFACT", n_samples=9, algo_type="doe")
    return problem.to_dataset(opt_naming=False)


@pytest.fixture(scope="module")
def dataset_2(problem) -> IODataset:
    """A 9-length full-factorial sampling of the Rosenbrock problem."""
    execute_algo(problem, algo_name="PYDOE_FULLFACT", n_samples=9, algo_type="doe")
    data = problem.to_dataset(opt_naming=False)
    data.add_variable(
        "rosen2",
        hstack((
            data.get_view(variable_names="rosen").to_numpy(),
            -data.get_view(variable_names="rosen").to_numpy(),
        )),
        group_name=data.output_group,
    )
    return data


@pytest.fixture(scope="module")
def kriging(dataset) -> OTGaussianProcessRegressor:
    """A Kriging model trained on the Rosenbrock dataset."""
    model = OTGaussianProcessRegressor(dataset)
    model.learn()
    return model


def _central_difference(
    method: Callable[[ndarray], ndarray],
    point: ndarray,
    column: int,
    step: float,
) -> ndarray:
    """Approximate the derivative of a method wrt a column of its input data.

    Args:
        method: The method to differentiate.
        point: The input data, either a 1D array or a 2D array of samples;
            it can be of dtype object, e.g. with labels.
        column: The index of the column of the input data to shift.
        step: The step of the centered finite differences.

    Returns:
        The centered finite differences of the method wrt the column.
    """
    plus = point.copy()
    minus = point.copy()
    plus[..., column] = plus[..., column].astype(float) + step
    minus[..., column] = minus[..., column].astype(float) - step
    return (method(plus) - method(minus)) / (2 * step)


def _default_lower_bounds(
    model: OTGaussianProcessRegressor, input_data: ndarray
) -> ndarray:
    """Return the default lower bounds of the optimization of the covariance model.

    Args:
        model: The model, whose covariance model is used.
        input_data: The input data seen by the OpenTURNS objects.

    Returns:
        The default lower bounds of the scales and amplitudes.
    """
    return array(
        GaussianProcessFitter(
            input_data,
            model.output_data,
            model._OTGaussianProcessRegressor__covariance_model,
            openturns.Basis(),
        )
        .getOptimizationBounds()
        .getLowerBound()
    )


def test_class_constants(kriging):
    """Check the class constants."""
    assert kriging.library == "OpenTURNS"
    assert kriging.short_name == "GPR"


@pytest.fixture
def hmat_is_available(request, monkeypatch) -> bool:
    """Whether OpenTURNS is considered to have HMat support, `True` by default.

    Use an indirect parametrization to change it.
    """
    is_available = getattr(request, "param", True)
    monkeypatch.setattr(OTGaussianProcessRegressor, "_hmat_is_available", is_available)
    return is_available


@pytest.mark.parametrize(
    ("hmat_is_available", "n_samples", "use_hmat"),
    [
        (True, 1, False),
        (True, _max_size_for_lapack, False),
        (True, _max_size_for_lapack + 1, True),
        (False, _max_size_for_lapack + 1, False),
    ],
    ids=["hmat-one", "hmat-limit", "hmat-above_limit", "no_hmat-above_limit"],
    indirect=["hmat_is_available"],
)
def test_kriging_use_hmat_default(hmat_is_available, n_samples, use_hmat):
    """Check the default library (LAPACK or HMAT) according to the sample size."""
    dataset = IODataset.from_array(
        zeros((n_samples, 2)),
        variable_names=["in", "out"],
        variable_name_to_group_name={
            "in": IODataset.input_group,
            "out": IODataset.output_group,
        },
    )
    assert OTGaussianProcessRegressor(dataset).use_hmat is use_hmat


@pytest.mark.parametrize("use_hmat", [True, False], ids=["hmat", "lapack"])
@pytest.mark.usefixtures("hmat_is_available")
def test_kriging_use_hmat(dataset, use_hmat):
    """Check that the HMAT can be specified at initialization or after."""
    kriging = OTGaussianProcessRegressor(
        dataset, OTGaussianProcessRegressor_Settings(use_hmat=use_hmat)
    )
    # Check at initialization
    assert kriging.use_hmat is use_hmat

    # Check after initialization
    kriging.use_hmat = not use_hmat
    assert kriging.use_hmat is not use_hmat


@pytest.mark.parametrize("hmat_is_available", [False], ids=["no_hmat"], indirect=True)
@pytest.mark.usefixtures("hmat_is_available")
def test_kriging_use_hmat_at_init_without_hmat_support(dataset, snapshot):
    """Check that HMAT cannot be set at initialization without HMat support."""
    with assert_exception(ValueError, snapshot):
        OTGaussianProcessRegressor(
            dataset, OTGaussianProcessRegressor_Settings(use_hmat=True)
        )


@pytest.mark.parametrize("hmat_is_available", [False], ids=["no_hmat"], indirect=True)
@pytest.mark.usefixtures("hmat_is_available")
def test_kriging_use_hmat_setter_without_hmat_support(dataset, snapshot):
    """Check that HMAT cannot be set after initialization without HMat support."""
    model = OTGaussianProcessRegressor(
        dataset, OTGaussianProcessRegressor_Settings(use_hmat=False)
    )
    with assert_exception(ValueError, snapshot):
        model.use_hmat = True


class _FitInterruptedError(Exception):
    """An exception interrupting the fit of a Gaussian process regressor."""


_linear_algebra_key: Final = "GaussianProcessFitter-LinearAlgebra"
"""The ResourceMap key of the linear algebra method of the Gaussian process fitter."""

_assembly_epsilon_key: Final = "HMatrix-AssemblyEpsilon"
"""The ResourceMap key of the HMatrix assembly epsilon."""

_recompression_epsilon_key: Final = "HMatrix-RecompressionEpsilon"
"""The ResourceMap key of the HMatrix recompression epsilon."""

_global_epsilons: Final = (0.5, 0.25)
"""The HMatrix epsilons (assembly, recompression) set in the global ResourceMap."""


def _get_linear_algebra_settings() -> tuple[str, float, float]:
    """Return the linear algebra settings of the global ResourceMap of OpenTURNS.

    Returns:
        The linear algebra method, the HMatrix assembly epsilon
        and the HMatrix recompression epsilon.
    """
    return (
        ResourceMap.GetAsString(_linear_algebra_key),
        ResourceMap.GetAsScalar(_assembly_epsilon_key),
        ResourceMap.GetAsScalar(_recompression_epsilon_key),
    )


def _set_linear_algebra_settings(
    linear_algebra: str, assembly_epsilon: float, recompression_epsilon: float
) -> None:
    """Set the linear algebra settings of the global ResourceMap of OpenTURNS.

    Args:
        linear_algebra: The linear algebra method.
        assembly_epsilon: The HMatrix assembly epsilon.
        recompression_epsilon: The HMatrix recompression epsilon.
    """
    ResourceMap.SetAsString(_linear_algebra_key, linear_algebra)
    ResourceMap.SetAsScalar(_assembly_epsilon_key, assembly_epsilon)
    ResourceMap.SetAsScalar(_recompression_epsilon_key, recompression_epsilon)


@pytest.fixture
def global_linear_algebra_settings(
    use_hmat: bool,
) -> Iterator[tuple[str, float, float]]:
    """The linear algebra settings set in the ResourceMap, restored afterwards.

    The global linear algebra method differs from the one of the model,
    so that the fit can only use the latter if the model sets it.
    """
    initial_settings = _get_linear_algebra_settings()
    settings = ("LAPACK" if use_hmat else "HMAT", *_global_epsilons)
    _set_linear_algebra_settings(*settings)
    yield settings
    _set_linear_algebra_settings(*initial_settings)


@pytest.fixture
def interrupted_fit_settings(monkeypatch) -> list[tuple[str, float, float]]:
    """The linear algebra settings recorded by a fitter interrupting the fit."""
    fit_settings = []

    def run(fitter: GaussianProcessFitter) -> None:
        fit_settings.append(_get_linear_algebra_settings())
        raise _FitInterruptedError

    monkeypatch.setattr(GaussianProcessFitter, "run", run)
    return fit_settings


def _create_and_interrupt_fit(dataset: IODataset, use_hmat: bool) -> None:
    """Create a Gaussian process regressor and train it until the fit is interrupted.

    Another regressor with the opposite linear algebra method is created
    after the first one but before its training.

    Args:
        dataset: The learning dataset.
        use_hmat: Whether the regressor to train uses HMAT.
    """
    model = OTGaussianProcessRegressor(
        dataset, OTGaussianProcessRegressor_Settings(use_hmat=use_hmat)
    )
    OTGaussianProcessRegressor(
        dataset, OTGaussianProcessRegressor_Settings(use_hmat=not use_hmat)
    )
    with pytest.raises(_FitInterruptedError):
        model.learn()


@pytest.mark.parametrize(
    ("use_hmat", "expected"),
    [
        (True, ("HMAT", 1e-10, 1e-10)),
        (False, ("LAPACK", *_global_epsilons)),
    ],
    ids=["hmat", "lapack"],
)
@pytest.mark.usefixtures("global_linear_algebra_settings", "hmat_is_available")
def test_kriging_fit_uses_own_linear_algebra(
    dataset, interrupted_fit_settings, use_hmat, expected
):
    """Check that the fit uses the linear algebra of the model."""
    _create_and_interrupt_fit(dataset, use_hmat)
    assert interrupted_fit_settings == [expected]


@pytest.mark.parametrize("use_hmat", [True, False], ids=["hmat", "lapack"])
@pytest.mark.usefixtures("interrupted_fit_settings", "hmat_is_available")
def test_kriging_fit_restores_global_linear_algebra(
    dataset, global_linear_algebra_settings, use_hmat
):
    """Check that the fit restores the linear algebra settings of the ResourceMap."""
    _create_and_interrupt_fit(dataset, use_hmat)
    assert _get_linear_algebra_settings() == global_linear_algebra_settings


def test_kriging_fit_restores_openturns_log(monkeypatch, dataset):
    """Check that a failing fit restores the OpenTURNS log."""

    def fail(*args, **kwargs) -> None:
        raise _FitInterruptedError

    monkeypatch.setattr(
        "gemseo.machine_learning.regression.model._ot_gaussian_process_fitter"
        ".GaussianProcessFitter",
        fail,
    )
    initial_flags = openturns.Log.Flags()
    openturns.Log.Show(openturns.Log.ALL)
    flags = openturns.Log.Flags()
    try:
        assert flags != openturns.Log.NONE
        model = OTGaussianProcessRegressor(
            dataset, OTGaussianProcessRegressor_Settings(use_hmat=False)
        )
        with pytest.raises(_FitInterruptedError):
            model.learn()

        assert openturns.Log.Flags() == flags
    finally:
        openturns.Log.Show(initial_flags)


@pytest.mark.usefixtures("hmat_is_available")
def test_kriging_use_hmat_setter_keeps_user_settings(dataset):
    """Check that setting use_hmat updates a copy of the settings of the user."""
    settings = OTGaussianProcessRegressor_Settings(use_hmat=False)
    model = OTGaussianProcessRegressor(dataset, settings)
    model.use_hmat = True
    assert model._settings.use_hmat is True
    assert settings.use_hmat is False


@pytest.mark.usefixtures("hmat_is_available")
def test_kriging_use_hmat_setter_reaches_resampled_models(monkeypatch, dataset):
    """Check that the models of a resampling use the use_hmat set after construction.

    The model is built without HMAT and switched to HMAT afterwards,
    so that the models of the cross-validation, built from its settings,
    can only use HMAT if the new value has reached these settings.
    """
    model = OTGaussianProcessRegressor(
        dataset, OTGaussianProcessRegressor_Settings(use_hmat=False)
    )
    model.use_hmat = True
    use_hmat_at_fit = []
    fit = OTGaussianProcessRegressor._fit

    def record_and_fit(self, input_data, output_data) -> None:
        use_hmat_at_fit.append(self.use_hmat)
        # HMat support is faked: fit with LAPACK.
        settings = self._settings
        self._settings = settings.model_copy(update={"use_hmat": False})
        try:
            fit(self, input_data, output_data)
        finally:
            self._settings = settings

    monkeypatch.setattr(OTGaussianProcessRegressor, "_fit", record_and_fit)
    R2Measure(model).compute_cross_validation_measure(n_folds=3)
    assert use_hmat_at_fit == [True] * 4  # The model, then the 3 folds.


@pytest.mark.parametrize(
    ("hmat_is_available_at_load", "use_hmat", "messages"),
    [
        (
            False,
            False,
            [
                (
                    "The Gaussian process regressor was saved with use_hmat=True "
                    "but OpenTURNS has been built without HMat support; "
                    "it keeps its HMAT fit and will use LAPACK at the next learn()."
                )
            ],
        ),
        (True, True, []),
    ],
    ids=["without_hmat_at_load", "with_hmat_at_load"],
)
@pytest.mark.usefixtures("hmat_is_available")
def test_kriging_unpickle_hmat(
    monkeypatch, dataset, caplog, hmat_is_available_at_load, use_hmat, messages
):
    """Check the loading of a model saved with HMAT."""
    model = OTGaussianProcessRegressor(
        dataset, OTGaussianProcessRegressor_Settings(use_hmat=True)
    )
    data = pickle.dumps(model)
    monkeypatch.setattr(
        OTGaussianProcessRegressor, "_hmat_is_available", hmat_is_available_at_load
    )
    with caplog.at_level(logging.WARNING):
        model = pickle.loads(data)

    assert model.use_hmat is use_hmat
    assert model._settings.use_hmat is use_hmat
    assert caplog.messages == messages


@pytest.mark.skipif(
    not PlatformInfo.HasFeature("hmat"),
    reason="OpenTURNS has been built without HMat support.",
)
def test_kriging_learn_and_predict_with_hmat(dataset):
    """Check that a model using HMAT can be trained and used for prediction."""
    model = OTGaussianProcessRegressor(
        dataset, OTGaussianProcessRegressor_Settings(use_hmat=True)
    )
    model.learn()
    input_data = array([0.5, 0.5])
    assert model.predict({"x": input_data})["rosen"].shape == (1,)
    assert model.predict_std(input_data).shape == (2,)
    assert model.predict_covariance(input_data).shape == (2, 2)
    assert model.compute_samples(input_data, 3).shape == (3, 2)


def test_kriging_predict_on_learning_set(dataset):
    """Check that the Kriging interpolates the learning set."""
    kriging = OTGaussianProcessRegressor(dataset)
    kriging.learn()
    for x in kriging.learning_set.get_view(
        group_names=IODataset.input_group
    ).to_numpy():
        prediction = kriging.predict({"x": x})
        assert_allclose(prediction["sum"], sum(x), atol=1e-3)
        assert_allclose(prediction["rosen"], rosen(x))


@pytest.mark.parametrize("x1", [-1, 1])
@pytest.mark.parametrize("x2", [-1, 1])
def test_kriging_predict(dataset, x1, x2):
    """Check that the Kriging is not yet good enough to extrapolate."""
    kriging = OTGaussianProcessRegressor(
        dataset,
        OTGaussianProcessRegressor_Settings(multi_start_algo_settings=None),
    )
    kriging.learn()
    x = array([x1, x2])
    prediction = kriging.predict({"x": x})
    assert prediction["sum"] != pytest.approx(sum(x))
    assert prediction["rosen"] != pytest.approx(rosen(x))


@pytest.mark.parametrize(
    "transformer",
    [{}, {"inputs": "MinMaxScaler"}, {"x": "MinMaxScaler"}],
    ids=["none", "group", "variable"],
)
def test_kriging_predict_std_on_learning_set(transformer, dataset):
    """Check that the standard deviation is correctly predicted for a learning point.

    The standard deviation should be equal to zero.
    """
    kriging = OTGaussianProcessRegressor(
        dataset, OTGaussianProcessRegressor_Settings(transformer=transformer)
    )
    kriging.learn()
    for x in kriging.learning_set.get_view(
        group_names=IODataset.input_group
    ).to_numpy():
        assert_allclose(kriging.predict_std(x), 0, atol=1e-1)


@pytest.mark.parametrize("x1", [-1, 1])
@pytest.mark.parametrize("x2", [-1, 1])
@pytest.mark.parametrize("transformer", [{}, {"inputs": "MinMaxScaler"}])
def test_kriging_predict_std(transformer, dataset, x1, x2):
    """Check that the standard deviation is correctly predicted for a validation point.

    The standard deviation should be the square root of the variance computed by the
    method getConditionalCovariance of OpenTURNS.
    """
    kriging = OTGaussianProcessRegressor(
        dataset, OTGaussianProcessRegressor_Settings(transformer=transformer)
    )
    original_method = GaussianProcessConditionalCovariance.getConditionalCovariance
    v1 = 4.0 + x1 + x2
    v2 = 9.0 + x1 + x2
    GaussianProcessConditionalCovariance.getConditionalCovariance = Mock(
        return_value=CovarianceMatrix(2, [v1, 0.5, 0.5, v2])
    )
    kriging.learn()
    assert_allclose(kriging.predict_std(array([x1, x2])), array([v1, v2]) ** 0.5)
    GaussianProcessConditionalCovariance.getConditionalCovariance = original_method


@pytest.mark.parametrize(
    ("input_data", "expected_shape"),
    [
        (array([0.0, 0.0]), (2, 2)),
        (array([[0.0, 0.0]]), (1, 2, 2)),
        (array([[0.0, 0.0], [-2.0, -2.0], [2.0, 2.0]]), (3, 2, 2)),
    ],
)
def test_kriging_predict_jacobian(kriging, input_data, expected_shape):
    """Check the shape of the Jacobian."""
    jacobian = kriging.predict_jacobian(input_data)
    assert jacobian.shape == expected_shape


@pytest.mark.parametrize(
    ("input_data", "expected_shape"),
    [
        (array([0.0, 0.0]), (2, 2, 2)),
        (array([[0.0, 0.0]]), (1, 2, 2, 2)),
        (array([[0.0, 0.0], [-2.0, -2.0], [2.0, 2.0]]), (3, 2, 2, 2)),
    ],
)
def test_kriging_predict_hessian(kriging, input_data, expected_shape):
    """Check the shape of the Hessian."""
    hessian = kriging.predict_hessian(input_data)
    assert hessian.shape == expected_shape


@pytest.mark.parametrize("output_name", ["rosen", "rosen2"])
@pytest.mark.parametrize(
    "input_data",
    [
        array([1.0, 1.0]),
        array([[1.0, 1.0]]),
        {"x": array([1.0, 1.0])},
        {"x": array([[1.0, 1.0]])},
    ],
)
def test_kriging_std_output_dimension(dataset_2, output_name, input_data):
    """Check the shape of the array returned by predict_std()."""
    model = OTGaussianProcessRegressor(
        dataset_2, OTGaussianProcessRegressor_Settings(output_names=[output_name])
    )
    model.learn()
    ndim = model.output_dimension
    if isinstance(input_data, dict):
        one_sample = input_data["x"].ndim == 1
    else:
        one_sample = input_data.ndim == 1
    shape = (ndim,) if one_sample else (1, ndim)

    assert model.predict_std(input_data).shape == shape


@pytest.mark.parametrize(
    "transformer",
    [{"inputs": "StandardScaler"}, {"x": "StandardScaler"}],
    ids=["group", "variable"],
)
def test_predict_covariance_input_transformer(transformer):
    """Check that predict_covariance() transforms the input data.

    The covariance vanishes at a training point
    only if the input data are transformed.
    """
    x = linspace(0.0, 10.0, 6)[:, None]
    dataset = IODataset()
    dataset.add_input_group(x, variable_names="x")
    dataset.add_output_group(sin(x), variable_names="y")
    model = OTGaussianProcessRegressor(
        dataset, OTGaussianProcessRegressor_Settings(transformer=transformer)
    )
    model.learn()
    covariance = model.predict_covariance(array([[2.0]]))
    assert_allclose(covariance, 0, atol=1e-6)


@pytest.mark.parametrize(
    ("trend", "shape"),
    [
        (OTTrend.CONSTANT, (2, 1)),
        (OTTrend.LINEAR, (2, 3)),
        (OTTrend.QUADRATIC, (2, 6)),
    ],
)
def test_trend_type(dataset, trend, shape):
    """Check the trend type of the Gaussian process regressor."""
    model = OTGaussianProcessRegressor(
        dataset, OTGaussianProcessRegressor_Settings(trend=trend)
    )
    model.learn()
    if version.parse(openturns.__version__) < version.parse("1.21"):
        assert array(model.algo.getTrendCoefficients()).shape == shape
    else:
        assert array(model.algo.getTrendCoefficients()).shape == (shape[0] * shape[1],)


def test_default_optimizer(dataset):
    """Check that the default optimizer is TNC."""
    model = OTGaussianProcessRegressor(
        dataset,
        OTGaussianProcessRegressor_Settings(multi_start_algo_settings=None),
    )
    with mock.patch.object(GaussianProcessFitter, "setOptimizationAlgorithm") as method:
        model.learn()

    assert method.call_args.args[0].__class__.__name__ == "TNC"


def test_custom_optimizer(dataset):
    """Check that the optimizer can be changed."""
    optimizer = NLopt("LN_NELDERMEAD")
    model = OTGaussianProcessRegressor(
        dataset,
        OTGaussianProcessRegressor_Settings(
            optimizer=optimizer, multi_start_algo_settings=None
        ),
    )
    with mock.patch.object(GaussianProcessFitter, "setOptimizationAlgorithm") as method:
        model.learn()

    assert method.call_args.args[0] == optimizer


@pytest.mark.parametrize(
    "optimization_space", [None, DesignSpace()], ids=["none", "empty"]
)
def test_default_optimization_bounds(dataset, optimization_space):
    """Check that the OpenTURNS default optimization bounds are kept without a space."""
    model = OTGaussianProcessRegressor(
        dataset,
        OTGaussianProcessRegressor_Settings(
            optimization_space=optimization_space, multi_start_algo_settings=None
        ),
    )
    get = GaussianProcessFitter.getOptimizationBounds
    default_bounds = []

    def get_and_record(fitter):
        default_bounds.append(get(fitter))
        return default_bounds[-1]

    with (
        mock.patch.object(
            GaussianProcessFitter, "getOptimizationBounds", get_and_record
        ),
        mock.patch.object(GaussianProcessFitter, "setOptimizationBounds") as setter,
    ):
        model.learn()

    bounds = setter.call_args.args[0]
    assert_equal(
        array(bounds.getLowerBound()), array(default_bounds[0].getLowerBound())
    )
    assert_equal(
        array(bounds.getUpperBound()), array(default_bounds[0].getUpperBound())
    )


@pytest.fixture(scope="module")
def dataset_with_constant_input() -> IODataset:
    """A dataset with an input variable ``x`` and a constant input variable ``z``."""
    x = linspace(0, 1, 10)[:, None]
    data = IODataset()
    data.add_input_variable("x", x)
    data.add_input_variable("z", ones((10, 1)))
    data.add_output_variable("y", x**2)
    return data


@pytest.mark.parametrize(
    "bound_x", [False, True], ids=["default", "optimization_space"]
)
def test_constant_input(dataset_with_constant_input, bound_x):
    """Check that a constant input does not make the learning fail."""
    optimization_space = None
    if bound_x:
        optimization_space = DesignSpace()
        optimization_space.add_real_variable("x", lower_bound=1e-2, upper_bound=1e2)

    model = OTGaussianProcessRegressor(
        dataset_with_constant_input,
        OTGaussianProcessRegressor_Settings(
            optimization_space=optimization_space, multi_start_algo_settings=None
        ),
    )
    model.learn()
    assert_allclose(
        model.predict(
            dataset_with_constant_input.get_view(group_names="inputs").to_numpy()
        ),
        dataset_with_constant_input.get_view(group_names="outputs").to_numpy(),
        atol=1e-2,
    )


@pytest.mark.parametrize(
    ("dataset_name", "transformer"),
    [("dataset", {}), ("dataset_2", {"outputs": ("PCA", {"n_components": 2})})],
    ids=["two_outputs", "output_dimension_reduction"],
)
def test_custom_optimization_space(request, dataset_name, transformer):
    """Check the bounds of the scales and amplitudes of an input with two outputs.

    The 4 output components of the second dataset are reduced to 2.
    """
    lower_bound = (1e-2, 1e-3, 1e-2, 1e-3)
    upper_bound = (1e1, 1e2, 1e1, 1e2)
    optimization_space = DesignSpace()
    optimization_space.add_real_variable(
        "x", size=4, lower_bound=lower_bound, upper_bound=upper_bound
    )
    model = OTGaussianProcessRegressor(
        request.getfixturevalue(dataset_name),
        OTGaussianProcessRegressor_Settings(
            optimization_space=optimization_space,
            multi_start_algo_settings=None,
            transformer=transformer,
        ),
    )
    with mock.patch.object(GaussianProcessFitter, "setOptimizationBounds") as method:
        model.learn()

    interval = method.call_args.args[0]
    assert interval.getLowerBound() == lower_bound
    assert interval.getUpperBound() == upper_bound


@pytest.mark.parametrize(
    ("variables", "expected_lower_bounds"),
    [
        ((("z", 0.2), ("x", 0.4)), {0: 0.4, 1: 0.2}),
        ((("z", 0.2),), {1: 0.2}),
    ],
    ids=["swapped_order", "subset"],
)
def test_optimization_space_by_name(variables, expected_lower_bounds):
    """Check that the variables of the optimization space bound the input scales.

    The other parameters have the default bounds.
    The OpenTURNS objects take the columns of the inputs x, c and z
    in the order x, z and c.
    """
    dataset = _create_categorical_dataset(with_z=True)
    optimization_space = DesignSpace()
    for name, lower_bound in variables:
        optimization_space.add_real_variable(
            name, lower_bound=lower_bound, upper_bound=1.0
        )

    model = OTGaussianProcessRegressor(
        dataset,
        OTGaussianProcessRegressor_Settings(
            optimization_space=optimization_space,
            multi_start_algo_settings=None,
            transformer={},
            use_hmat=False,
        ),
    )
    with mock.patch.object(GaussianProcessFitter, "setOptimizationBounds") as method:
        model.learn()

    expected = _default_lower_bounds(model, model.input_data[:, [0, 2, 1]])
    for index, lower_bound in expected_lower_bounds.items():
        expected[index] = lower_bound

    assert_equal(array(method.call_args.args[0].getLowerBound()), expected)


@pytest.mark.parametrize(
    ("with_categorical_input", "name", "size", "settings"),
    [
        (None, "w", 2, {}),
        (None, "x", 3, {}),
        (
            None,
            "x",
            2,
            {
                "covariance_model": openturns.IsotropicCovarianceModel(
                    SquaredExponential(1), 2
                )
            },
        ),
        (False, "x", 2, {"transformer": {"inputs": ("PCA", {"n_components": 2})}}),
        (True, "x", 3, {"transformer": {"x": ("PCA", {"n_components": 2})}}),
    ],
    ids=[
        "not_an_input",
        "wrong_size",
        "no_parameter",
        "group_reduction",
        "variable_reduction_with_original_size",
    ],
)
def test_wrong_optimization_space(
    dataset, with_categorical_input, name, size, settings, snapshot
):
    """Check the error raised when the optimization space is inconsistent.

    Args:
        with_categorical_input: Whether the dataset with a numeric input of size 3
            has a categorical input; if `None`, use the Rosenbrock dataset.
    """
    if with_categorical_input is not None:
        dataset = _create_dataset_with_vector_input(with_categorical_input)

    optimization_space = DesignSpace()
    optimization_space.add_real_variable(
        name, size=size, lower_bound=0.1, upper_bound=1.0
    )
    model = OTGaussianProcessRegressor(
        dataset,
        OTGaussianProcessRegressor_Settings(
            optimization_space=optimization_space,
            multi_start_algo_settings=None,
            use_hmat=False,
            **settings,
        ),
    )
    with assert_exception(ValueError, snapshot):
        model.learn()


def _create_isotropic_case() -> tuple[
    IODataset, openturns.CovarianceModelImplementation
]:
    """Create a dataset and an isotropic covariance model.

    Returns:
        The dataset and the covariance model with a single scale parameter.
    """
    rng = default_rng(1)
    x = rng.uniform(0, 1, (30, 2))
    data = IODataset()
    data.add_input_variable("x", x)
    data.add_output_variable("y", sin(6 * x[:, [0]]) + x[:, [1]])
    return data, openturns.IsotropicCovarianceModel(openturns.SquaredExponential(1), 2)


def _create_latent_variable_case() -> tuple[
    IODataset, openturns.CovarianceModelImplementation
]:
    """Create a dataset and a covariance model with latent variables.

    Returns:
        The dataset and the covariance model with latent variables.
    """
    rng = default_rng(1)
    x = rng.uniform(0, 1, (30, 1))
    c = rng.integers(0, 3, (30, 1)).astype(float)
    data = IODataset()
    data.add_input_variable("x", x)
    data.add_input_variable("c", c)
    data.add_output_variable("y", sin(6 * x) + c)
    return data, openturns.ProductCovarianceModel([
        openturns.MaternModel(1),
        openturns.LatentVariableModel(3, 2),
    ])


_custom_covariance_model_cases: Final = {
    "isotropic": (_create_isotropic_case(), 1e-2),
    "latent_variable": (_create_latent_variable_case(), 0.1),
}
"""The learning datasets, custom OpenTURNS covariance models and prediction tolerances.

The keys are the test ids.
"""


def _create_custom_covariance_model_regressor(
    data, covariance_model
) -> OTGaussianProcessRegressor:
    """Create a regressor with a custom OpenTURNS covariance model.

    Args:
        data: The learning dataset.
        covariance_model: The OpenTURNS covariance model.

    Returns:
        The regressor.
    """
    return OTGaussianProcessRegressor(
        data,
        OTGaussianProcessRegressor_Settings(
            covariance_model=covariance_model,
            multi_start_algo_settings=None,
            use_hmat=False,
        ),
    )


@pytest.mark.parametrize(
    ("data", "covariance_model", "atol"),
    [(*case, atol) for case, atol in _custom_covariance_model_cases.values()],
    ids=list(_custom_covariance_model_cases),
)
def test_custom_openturns_covariance_model(data, covariance_model, atol):
    """Check that a covariance model given as an OpenTURNS instance can be learned."""
    model = _create_custom_covariance_model_regressor(data, covariance_model)
    model.learn()
    assert_allclose(
        model.predict(data.get_view(group_names="inputs").to_numpy()),
        data.get_view(group_names="outputs"),
        atol=atol,
    )


@pytest.mark.parametrize(
    ("data", "covariance_model"),
    [case for case, _ in _custom_covariance_model_cases.values()],
    ids=list(_custom_covariance_model_cases),
)
def test_custom_openturns_covariance_model_unchanged(data, covariance_model):
    """Check that learning modifies neither the dataset nor the covariance model."""
    parameters = array(covariance_model.getFullParameter())
    values = data.to_numpy().copy()
    _create_custom_covariance_model_regressor(data, covariance_model).learn()
    assert_equal(array(covariance_model.getFullParameter()), parameters)
    assert_equal(data.to_numpy(), values)


@pytest.mark.parametrize(
    ("output_names", "transformer", "covariance_model"),
    [
        (
            ["rosen", "rosen2"],
            {"outputs": ("PCA", {"n_components": 1})},
            [OTCovarianceModel.MATERN52] * 3,
        ),
        (["rosen"], {"inputs": ("PCA", {"n_components": 1})}, MaternModel(2)),
        (
            ["rosen"],
            {},
            [OTCovarianceModel.MATERN52] * 2,
        ),
        (["rosen"], {}, [MaternModel(3)]),
        (["rosen2"], {}, TensorizedCovarianceModel([MaternModel(2)] * 2)),
        (["rosen2"], {}, [TensorizedCovarianceModel([MaternModel(2)] * 2)]),
    ],
    ids=[
        "number_of_models_after_output_reduction",
        "instance_input_dimension_after_input_reduction",
        "number_of_models_without_reduction",
        "instance_input_dimension_in_sequence",
        "instance_output_dimension",
        "instance_output_dimension_in_sequence",
    ],
)
def test_learn_inconsistent_covariance_model(
    dataset_2, output_names, transformer, covariance_model, snapshot
):
    """Check the error raised when the covariance model does not fit the data.

    The dimensions of the data are those after transformation.
    """
    model = OTGaussianProcessRegressor(
        dataset_2,
        OTGaussianProcessRegressor_Settings(
            output_names=output_names,
            transformer=transformer,
            covariance_model=covariance_model,
            multi_start_algo_settings=None,
        ),
    )
    with assert_exception(ValueError, snapshot):
        model.learn()


@pytest.fixture
def reference_length_scales(dataset) -> openturns.Point:
    """The covariance model parameters of the default optimization."""
    model = OTGaussianProcessRegressor(dataset)
    model.learn()
    return model.algo.getCovarianceModel().getFullParameter()


def test_default_optimization_is_deterministic(dataset, reference_length_scales):
    """Check that the default optimization process is deterministic."""
    model = OTGaussianProcessRegressor(dataset)
    model.learn()
    assert model.algo.getCovarianceModel().getFullParameter() == reference_length_scales


def test_multi_start_optimization_changes_solution(dataset, reference_length_scales):
    """Check that multi-start optimization leads to a different solution."""
    model = OTGaussianProcessRegressor(
        dataset,
        OTGaussianProcessRegressor_Settings(
            multi_start_algo_settings=OT_OPT_LHS_Settings(n_samples=2)
        ),
    )
    model.learn()
    assert model.algo.getCovarianceModel().getFullParameter() != reference_length_scales


def test_multi_start_optimization_is_passed_to_openturns(dataset):
    """Check that the multi_start_xxx arguments are passed to OpenTURNS."""
    model = OTGaussianProcessRegressor(
        dataset,
        OTGaussianProcessRegressor_Settings(
            multi_start_algo_settings=LHS_Settings(n_samples=9, strength=2),
        ),
    )
    with mock.patch.object(GaussianProcessFitter, "setOptimizationAlgorithm") as method:
        model.learn()

    assert method.call_args.args[0].__class__.__name__ == "MultiStart"


def test_default_covariance_model(dataset):
    """Check default covariance model is SquaredExponential."""
    model = OTGaussianProcessRegressor(dataset)
    model.learn()
    assert "Matern" in str(model.algo.getCovarianceModel())
    assert "nu=2.5" in str(model.algo.getCovarianceModel())


@pytest.mark.parametrize(
    ("covariance_model", "nu"),
    [
        (MaternModel, 1.5),
        (MaternModel(2), 1.5),
        ([MaternModel, GeneralizedExponential], 1.5),
        ([MaternModel(2), GeneralizedExponential], 1.5),
        ([MaternModel, GeneralizedExponential(2)], 1.5),
        ([MaternModel(2), GeneralizedExponential(2)], 1.5),
        (OTCovarianceModel.MATERN12, 0.5),
        (
            [
                OTCovarianceModel.MATERN12,
                GeneralizedExponential(2),
            ],
            0.5,
        ),
    ],
)
def test_custom_covariance_model(dataset, covariance_model, nu):
    """Check that the covariance model can be changed."""
    use_other_covariance_model = isinstance(covariance_model, list)
    model = OTGaussianProcessRegressor(
        dataset, OTGaussianProcessRegressor_Settings(covariance_model=covariance_model)
    )
    model.learn()
    covariance_model_str = str(model.algo.getCovarianceModel())
    assert "MaternModel" in covariance_model_str
    assert f"nu={nu}" in covariance_model_str
    if use_other_covariance_model:
        assert "GeneralizedExponential" in covariance_model_str


@pytest.mark.parametrize("kernel_type", OTCovarianceModel)
def test_covariance_kernel_type(dataset, kernel_type):
    """Check each member of OTCovarianceModel."""
    model = OTGaussianProcessRegressor(
        dataset, OTGaussianProcessRegressor_Settings(covariance_model=kernel_type)
    )
    model.learn()
    name = kernel_type.value
    covariance_model_str = str(model.algo.getCovarianceModel())
    if name.startswith("Matern"):
        assert "Matern" in covariance_model_str
        assert f"nu={name[6]}.{name[7]})"
    else:
        assert name in covariance_model_str


@pytest.mark.parametrize(
    ("init_options", "expected_shape", "expected_shape_1pt"),
    [
        ({}, (2, 3, 2), (2, 2)),
        ({"output_names": ["sum"]}, (2, 3, 1), (2, 1)),
    ],
)
@pytest.mark.parametrize("transformer", [{}, {"inputs": "Scaler", "outputs": "Scaler"}])
def test_compute_samples(
    dataset,
    init_options,
    expected_shape,
    expected_shape_1pt,
    transformer,
):
    """Check the method compute_samples."""
    model = OTGaussianProcessRegressor(
        dataset,
        OTGaussianProcessRegressor_Settings(transformer=transformer, **init_options),
    )
    model.learn()
    input_data = array([[0.23, 0.19], [0.73, 0.69], [0.13, 0.89]])
    samples = model.compute_samples(input_data, 2)
    assert samples.shape == expected_shape

    samples_1pt = model.compute_samples(input_data[0], 2)
    assert samples_1pt.shape == expected_shape_1pt

    model = OTGaussianProcessRegressor(
        dataset,
        OTGaussianProcessRegressor_Settings(transformer=transformer, **init_options),
    )
    model.learn()
    input_data = array([[0.23, 0.19], [0.73, 0.69], [0.13, 0.89]])
    assert model.compute_samples(input_data, 2, seed=1)[0, 0, 0] == samples[0, 0, 0]
    assert model.compute_samples(input_data[0], 2, seed=2)[0, 0] == samples_1pt[0, 0]

    model = OTGaussianProcessRegressor(
        dataset,
        OTGaussianProcessRegressor_Settings(transformer=transformer, **init_options),
    )
    model.learn()
    input_data = array([[0.23, 0.19], [0.73, 0.69], [0.13, 0.89]])
    assert model.compute_samples(input_data, 2, seed=123)[0, 0, 0] != samples[0, 0, 0]
    assert model.compute_samples(input_data[0], 2, seed=35)[0, 0] != samples_1pt[0, 0]


@pytest.mark.parametrize(
    ("input_data", "expected_shape"),
    [
        (array([1.0, 1.0]), (2, 2)),
        ({"x": array([1.0, 1.0])}, (2, 2)),
        (array([[1.0, 1.0], [0.2, 0.0]]), (4, 4)),
    ],
    ids=["1d_array", "1d_dict", "two_samples"],
)
def test_predict_covariance(kriging, input_data, expected_shape):
    """Check the method predict_covariance."""
    cov_matrix = kriging.predict_covariance(input_data)
    predicted_std = kriging.predict_std(input_data)
    assert cov_matrix.shape == expected_shape
    assert_allclose(diag(cov_matrix), predicted_std.ravel() ** 2)


_labels: Final[tuple[str, ...]] = ("a", "b", "c")
"""The labels of the categorical input variable."""

_offsets: Final[Mapping[str, float]] = MappingProxyType({
    "a": 0.0,
    "b": 1.0,
    "c": -1.0,
})
"""The offsets of the output bound to the labels of the categorical input."""


def _create_categorical_dataset(
    n_samples: int = 30,
    labels: Sequence[str] = _labels,
    with_z: bool = False,
    n_outputs: int = 1,
    x_scale: float = 1.0,
) -> IODataset:
    """Create a dataset with a categorical input variable.

    The output is `y = sin(6 * x / x_scale) + offset[c]` (+ `z` if `with_z`).

    Args:
        n_samples: The number of samples.
        labels: The labels of the categorical input variable.
        with_z: Whether to add a numeric input `z` after the categorical one.
        n_outputs: The number of outputs.
        x_scale: The upper bound of the numeric input `x`, whose lower bound is 0.

    Returns:
        The dataset.
    """
    rng = default_rng(0)
    x = rng.random(n_samples)
    z = rng.random(n_samples)
    positions = array([i % len(labels) for i in range(n_samples)])
    offsets = array([_offsets[label] for label in _labels])[positions]
    dataset = IODataset()
    dataset.add_input_variable("x", x_scale * x[:, None])
    dataset.add_input_variable("c", array(labels, dtype=object)[positions][:, None])
    space = DesignSpace()
    space.add_real_variable("x", lower_bound=0.0, upper_bound=x_scale)
    space.add_categorical_variable("c", labels)
    y = sin(6 * x) + offsets
    if with_z:
        dataset.add_input_variable("z", z[:, None])
        space.add_real_variable("z", lower_bound=0.0, upper_bound=1.0)
        y = y + z

    dataset.add_output_variable(
        "y", hstack([(1 + k) * y[:, None] for k in range(n_outputs)])
    )
    dataset.misc["input_space"] = space
    return dataset


def _get_kernels(
    model: OTGaussianProcessRegressor,
) -> list[openturns.CovarianceModelImplementation]:
    """Return the kernels of the covariance model of a trained model.

    Args:
        model: The trained model.

    Returns:
        The kernels of the product covariance model,
        or the covariance model itself if it is not a product.
    """
    implementation = model.algo.getCovarianceModel().getImplementation()
    if implementation.getClassName() == "ProductCovarianceModel":
        return [kernel.getImplementation() for kernel in implementation.getCollection()]

    return [implementation]


def _create_tolerant_tnc() -> openturns.TNC:
    """Create a TNC solver returning its last iterate when it fails.

    Without multi-start,
    TNC starts from the default parameters of the covariance model,
    where its line search can fail on some platforms but not on others;
    the tests using this solver check the model, not the optimum.

    Returns:
        The TNC solver.
    """
    solver = openturns.TNC()
    solver.setCheckStatus(False)
    return solver


def _create_categorical_model(
    dataset: IODataset | None = None, **settings: Any
) -> OTGaussianProcessRegressor:
    """Create and train a Gaussian process regressor on categorical data.

    Args:
        dataset: The learning dataset.
            If `None`, use the default dataset of `_create_categorical_dataset()`.
        **settings: The settings of the model,
            without multi-start optimization and with LAPACK by default.

    Returns:
        The trained model.
    """
    settings.setdefault("multi_start_algo_settings", None)
    settings.setdefault("use_hmat", False)
    settings.setdefault("optimizer", _create_tolerant_tnc())
    model = OTGaussianProcessRegressor(
        _create_categorical_dataset() if dataset is None else dataset,
        OTGaussianProcessRegressor_Settings(**settings),
    )
    model.learn()
    return model


@pytest.fixture(scope="module")
def categorical_model() -> OTGaussianProcessRegressor:
    """The default model trained on the default categorical dataset."""
    return _create_categorical_model()


@pytest.fixture(scope="module")
def categorical_model_with_z() -> OTGaussianProcessRegressor:
    """The default model with a categorical input between two numeric ones."""
    return _create_categorical_model(
        _create_categorical_dataset(with_z=True), input_names=["x", "c", "z"]
    )


@pytest.mark.parametrize(
    "transformer",
    [{}, {"inputs": "MinMaxScaler"}],
    ids=["no_transformer", "input_scaler"],
)
def test_categorical_default_prediction(transformer):
    """Check the prediction of the default model with a categorical input."""
    model = _create_categorical_model(
        _create_categorical_dataset(60),
        transformer=transformer,
        multi_start_algo_settings=OT_OPT_LHS_Settings(n_samples=10),
    )
    rng = default_rng(1)
    x = rng.random(150)
    labels = array(_labels, dtype=object)[rng.integers(0, 3, 150)]
    reference = sin(6 * x) + array([_offsets[label] for label in labels])
    prediction = model.predict({"x": x[:, None], "c": labels[:, None]})["y"]
    assert_allclose(prediction[:, 0], reference, atol=1e-2)


@pytest.mark.parametrize(
    ("labels", "latent_dimension", "expected"),
    [(("a", "b"), 2, 1), (_labels, 1, 1), (_labels, 2, 2), (_labels, 5, 2)],
    ids=["two_labels", "one", "two", "capped"],
)
def test_categorical_latent_dimension(labels, latent_dimension, expected):
    """Check the cap of the latent dimension."""
    model = _create_categorical_model(
        _create_categorical_dataset(labels=labels), latent_dimension=latent_dimension
    )
    assert _get_kernels(model)[1].getLatentDimension() == expected


@pytest.fixture(scope="module")
def categorical_model_with_z_last() -> OTGaussianProcessRegressor:
    """The default model with the categorical input after the numeric ones."""
    return _create_categorical_model(
        _create_categorical_dataset(with_z=True), input_names=["x", "z", "c"]
    )


@pytest.mark.parametrize(
    ("method_name", "n_input_axes"),
    [
        ("predict", 0),
        ("predict_std", 0),
        ("predict_jacobian", 1),
        ("predict_hessian", 2),
    ],
    ids=["prediction", "std", "jacobian", "hessian"],
)
def test_categorical_input_order_independence(
    categorical_model_with_z, categorical_model_with_z_last, method_name, n_input_axes
):
    """Check that the order of the input names does not change the model.

    The input axes of the derivatives follow the input names of each model.
    """
    # The order of the columns of the model with inputs x, z and c
    # in the input data of the model with inputs x, c and z.
    order = [0, 2, 1]
    result = getattr(categorical_model_with_z, method_name)(_data_with_z)
    for axis in range(-n_input_axes, 0):
        result = result.take(order, axis=axis)

    assert_allclose(
        getattr(categorical_model_with_z_last, method_name)(_data_with_z[:, order]),
        result,
        rtol=1e-6,
        atol=1e-8,
    )


@pytest.mark.parametrize(
    "method_name",
    ["predict", "predict_std", "predict_jacobian"],
    ids=["prediction", "std", "jacobian"],
)
def test_unpickle_model_without_input_order(kriging, method_name):
    """Check that a model saved before the support of categorical inputs predicts."""
    state = dict(kriging.__getstate__())
    for name in (
        "_categorical_inputs",
        "_OTGaussianProcessRegressor__input_order",
        "_OTGaussianProcessRegressor__inverse_input_order",
        "_OTGaussianProcessRegressor__numeric_columns",
        "_OTGaussianProcessRegressor__numeric_ranges",
    ):
        del state[name]

    restored = OTGaussianProcessRegressor.__new__(OTGaussianProcessRegressor)
    restored.__setstate__(state)
    input_data = array([[0.3, -0.5], [1.2, 0.7]])
    assert_allclose(
        getattr(restored, method_name)(input_data),
        getattr(kriging, method_name)(input_data),
        rtol=0,
        atol=0,
    )


@pytest.fixture(scope="module")
def categorical_only_model() -> OTGaussianProcessRegressor:
    """A model whose inputs are all categorical."""
    return _create_categorical_model(_create_categorical_only_dataset())


@pytest.mark.parametrize(
    ("method_name", "expected_shape"),
    [("predict_jacobian", (2, 1, 1)), ("predict_hessian", (2, 1, 1, 1))],
    ids=["jacobian", "hessian"],
)
def test_categorical_only_input_derivatives(
    categorical_only_model, method_name, expected_shape
):
    """Check that the derivatives are zero when all the inputs are categorical."""
    derivatives = getattr(categorical_only_model, method_name)(array([[0.0], [2.0]]))
    assert_equal(derivatives, zeros(expected_shape))


def test_categorical_jacobian_wrt_categorical_input(categorical_model_with_z):
    """Check that the Jacobian with respect to a categorical input is zero."""
    point = {"x": array([0.3]), "c": array(["b"]), "z": array([0.6])}
    jacobian = categorical_model_with_z.predict_jacobian(point)["y"]
    assert_equal(jacobian["c"], zeros((1, 1)))


_data_with_z: Final[ndarray] = array([[0.3, "b", 0.6], [0.5, "c", 0.1]], dtype=object)
"""Input data mixing numbers and labels, for a model with inputs x, c and z."""


@pytest.mark.parametrize(
    ("method_name", "expected_shape"),
    [("predict_jacobian", (2, 1, 3)), ("predict_hessian", (2, 1, 3, 3))],
    ids=["jacobian", "hessian"],
)
def test_categorical_derivatives_from_array(
    categorical_model_with_z, method_name, expected_shape
):
    """Check the derivatives from an array mixing labels and numbers.

    The derivatives are zero with respect to the categorical input.
    """
    derivatives = getattr(categorical_model_with_z, method_name)(_data_with_z)
    assert derivatives.shape == expected_shape
    assert_equal(derivatives[..., 1], 0.0)


def test_categorical_hessian_symmetry(categorical_model_with_z):
    """Check that the Hessian with a categorical input is symmetric."""
    hessian = categorical_model_with_z.predict_hessian(_data_with_z)
    # The cross terms are computed once and set at symmetric positions.
    assert_allclose(hessian, hessian.swapaxes(2, 3), rtol=0, atol=0)


@pytest.fixture(scope="module")
def categorical_model_with_z_and_input_scaler() -> OTGaussianProcessRegressor:
    """The default model with the inputs x, c and z, scaling the numeric inputs."""
    return _create_categorical_model(
        _create_categorical_dataset(with_z=True),
        input_names=["x", "c", "z"],
        transformer={"inputs": "MinMaxScaler"},
    )


_wrt_numeric_input_cases: Final = pytest.mark.parametrize(
    ("model_name", "data", "column"),
    [
        ("categorical_model_with_z", _data_with_z, 0),
        ("categorical_model_with_z", _data_with_z, 2),
        ("categorical_model_with_z_and_input_scaler", _data_with_z, 0),
        ("categorical_model_with_z_and_input_scaler", _data_with_z, 2),
        ("categorical_model", array([[0.3, "b"], [0.5, "c"]], dtype=object), 0),
    ],
    ids=["x", "z", "x_scaled", "z_scaled", "single_numeric_input"],
)
"""The models, input data and columns of a numeric input to differentiate."""


@_wrt_numeric_input_cases
def test_categorical_jacobian_wrt_numeric_input(request, model_name, data, column):
    """Check the Jacobian with respect to a numeric input.

    It is compared with centered finite differences of the prediction.
    """
    model = request.getfixturevalue(model_name)
    expected = _central_difference(model.predict, data, column, 1e-5)
    assert_allclose(
        model.predict_jacobian(data)[..., column], expected, rtol=1e-4, atol=1e-6
    )


@_wrt_numeric_input_cases
def test_categorical_hessian_wrt_numeric_input(request, model_name, data, column):
    """Check the Hessian with respect to a numeric input.

    It is compared with centered finite differences of the Jacobian.
    With a single numeric input, the Hessian has no cross terms.
    """
    model = request.getfixturevalue(model_name)
    expected = _central_difference(model.predict_jacobian, data, column, 1e-4)
    assert_allclose(
        model.predict_hessian(data)[..., column], expected, rtol=1e-3, atol=1e-2
    )


@pytest.fixture(scope="module", params=[1e-5, 1e7], ids=["small", "large"])
def scaled_categorical_model(
    request,
) -> tuple[OTGaussianProcessRegressor, float]:
    """A model without transformer whose numeric input has a small or large scale.

    Returns:
        The model and the scale of its numeric input.
    """
    scale = request.param
    model = _create_categorical_model(
        _create_categorical_dataset(x_scale=scale), transformer={}
    )
    return model, scale


@pytest.mark.parametrize(
    ("method_name", "reference_method_name", "rtol"),
    [
        ("predict_jacobian", "predict", 1e-4),
        ("predict_hessian", "predict_jacobian", 1e-3),
    ],
    ids=["jacobian", "hessian"],
)
def test_categorical_derivatives_input_scale(
    scaled_categorical_model, method_name, reference_method_name, rtol
):
    """Check that the finite difference step of the derivatives fits the input scale.

    The derivatives with respect to the numeric input are compared
    with centered finite differences of the lower order derivatives.
    """
    model, scale = scaled_categorical_model
    point = array([0.3 * scale, "b"], dtype=object)
    expected = _central_difference(
        getattr(model, reference_method_name), point, 0, 1e-3 * scale
    )
    assert_allclose(getattr(model, method_name)(point)[..., 0], expected, rtol=rtol)


@pytest.fixture
def categorical_data() -> ndarray:
    """Input data mixing numbers and labels."""
    return array([[0.3, "b"], [0.5, "c"], [0.1, "a"]], dtype=object)


@pytest.mark.parametrize(
    ("method_name", "kwargs", "indices", "expected_shape"),
    [
        ("predict_std", {}, slice(None), (3, 1)),
        ("predict_std", {}, 0, (1,)),
        ("predict_covariance", {}, slice(None), (3, 3)),
        ("compute_samples", {"n_samples": 4, "seed": 1}, slice(None), (4, 3, 1)),
    ],
    ids=["std", "std_one_sample", "covariance", "samples"],
)
def test_categorical_uncertainty_from_labels(
    categorical_model, categorical_data, method_name, kwargs, indices, expected_shape
):
    """Check the uncertainty from input data with labels.

    The labels are replaced by their positions before the same computation.
    """
    positions = array([[0.3, 1.0], [0.5, 2.0], [0.1, 0.0]])
    method = getattr(categorical_model, method_name)
    result = method(categorical_data[indices], **kwargs)
    assert result.shape == expected_shape
    assert_allclose(result, method(positions[indices], **kwargs), rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "dataset_settings",
    [{"n_outputs": 2}, {"labels": ("a",)}],
    ids=["multi_output", "single_label"],
)
def test_categorical_wrong_dataset(dataset_settings, snapshot):
    """Check the error raised when a dataset with categorical inputs is unsupported.

    The output dimension must be 1 and a categorical input must have several labels.
    """
    with assert_exception(ValueError, snapshot):
        _create_categorical_model(_create_categorical_dataset(**dataset_settings))


def test_empty_covariance_model_sequence(snapshot):
    """Check that an empty sequence of covariance models is rejected."""
    with assert_exception(ValidationError, snapshot):
        OTGaussianProcessRegressor_Settings(covariance_model=[])


@pytest.fixture(scope="module")
def categorical_model_with_output_pca() -> OTGaussianProcessRegressor:
    """A model with a categorical input and an output of size 3 reduced to 1."""
    return _create_categorical_model(
        _create_categorical_dataset(n_outputs=3),
        transformer={"inputs": "MinMaxScaler", "outputs": ("PCA", {"n_components": 1})},
    )


_point_with_label: Final[ndarray] = array([0.3, "b"], dtype=object)
"""An input point mixing a number and a label."""


@pytest.mark.parametrize(
    ("method_name", "reference_method_name", "expected_shape"),
    [
        ("predict_jacobian", "predict", (3, 2)),
        ("predict_hessian", "predict_jacobian", (3, 2, 2)),
    ],
    ids=["jacobian", "hessian"],
)
def test_categorical_derivatives_with_output_dimension_reduction(
    categorical_model_with_output_pca,
    method_name,
    reference_method_name,
    expected_shape,
):
    """Check the derivatives when the output transformer reduces the dimension.

    The derivatives with respect to the numeric input are compared
    with centered finite differences of the lower order derivatives.
    """
    model = categorical_model_with_output_pca
    derivatives = getattr(model, method_name)(_point_with_label)
    assert derivatives.shape == expected_shape
    expected = _central_difference(
        getattr(model, reference_method_name), _point_with_label, 0, 1e-4
    )
    # The Hessian is approximated by finite differences with a relative step 1e-4.
    assert_allclose(derivatives[..., 0], expected, rtol=1e-3, atol=1e-4)


def _create_dataset_with_vector_input(with_categorical_input: bool) -> IODataset:
    """Create a dataset with a numeric input of size 3, and a categorical one.

    Args:
        with_categorical_input: Whether to add a categorical input variable.

    Returns:
        The dataset.
    """
    rng = default_rng(2)
    x = rng.random((20, 3))
    dataset = IODataset()
    dataset.add_input_variable("x", x)
    y = x.sum(axis=1, keepdims=True)
    if with_categorical_input:
        positions = array([i % 3 for i in range(20)])
        dataset.add_input_variable(
            "c", array(_labels, dtype=object)[positions][:, None]
        )
        space = DesignSpace()
        space.add_real_variable("x", size=3, lower_bound=0.0, upper_bound=1.0)
        space.add_categorical_variable("c", _labels)
        dataset.misc["input_space"] = space
        y = y + positions[:, None]

    dataset.add_output_variable("y", y)
    return dataset


def _create_categorical_only_dataset() -> IODataset:
    """Create a dataset whose inputs are all categorical.

    Returns:
        The dataset.
    """
    dataset = IODataset()
    dataset.add_input_variable(
        "c", array([_labels[i % 3] for i in range(12)], dtype=object)[:, None]
    )
    dataset.add_output_variable(
        "y", array([[_offsets[_labels[i % 3]]] for i in range(12)])
    )
    space = DesignSpace()
    space.add_categorical_variable("c", _labels)
    dataset.misc["input_space"] = space
    return dataset


def test_categorical_default_kernels():
    """Check the kernel of the default model whose inputs are all categorical."""
    model = _create_categorical_model(_create_categorical_only_dataset())
    assert [kernel.getClassName() for kernel in _get_kernels(model)] == [
        "LatentVariableModel"
    ]


@pytest.mark.parametrize(
    "covariance_model",
    [OTCovarianceModel.SQUARED_EXPONENTIAL, SquaredExponential],
    ids=["name", "class"],
)
def test_categorical_covariance_model(covariance_model):
    """Check a covariance model name or class with a categorical input."""
    model = _create_categorical_model(covariance_model=covariance_model)
    assert [kernel.getClassName() for kernel in _get_kernels(model)] == [
        "SquaredExponential",
        "LatentVariableModel",
    ]


@pytest.mark.parametrize(
    "input_names",
    [["x", "c", "z"], ["x", "z", "c"], ["c", "x", "z"]],
    ids=["categorical_in_the_middle", "categorical_last", "categorical_first"],
)
def test_categorical_kernels_input_order(input_names):
    """Check that there is a single kernel over the numeric inputs.

    The product of kernels is the same whatever the order of the input names.
    """
    model = _create_categorical_model(
        _create_categorical_dataset(with_z=True), input_names=input_names
    )
    assert [
        (kernel.getClassName(), kernel.getInputDimension())
        for kernel in _get_kernels(model)
    ] == [("MaternModel", 2), ("LatentVariableModel", 1)]


@pytest.mark.parametrize(
    ("with_categorical_input", "transformer", "expected"),
    [
        (False, {"x": PCA(n_components=1)}, [("MaternModel", 1)]),
        (False, {"inputs": PCA(n_components=2)}, [("MaternModel", 2)]),
        (
            True,
            {"x": PCA(n_components=1)},
            [("MaternModel", 1), ("LatentVariableModel", 1)],
        ),
    ],
    ids=["variable", "group", "variable_with_categorical_input"],
)
def test_input_dimension_reduction(with_categorical_input, transformer, expected):
    """Check that the kernels have the dimensions of the transformed inputs."""
    model = _create_categorical_model(
        _create_dataset_with_vector_input(with_categorical_input),
        transformer=transformer,
    )
    assert [
        (kernel.getClassName(), kernel.getInputDimension())
        for kernel in _get_kernels(model)
    ] == expected


@pytest.mark.parametrize(
    ("variables", "expected_lower_bounds"),
    [
        ((("c", 1, 0.2),), {2: 0.2}),
        ((("x", 2, 0.3),), {0: 0.3, 1: 0.3}),
    ],
    ids=["categorical", "reduced_numeric"],
)
@pytest.mark.parametrize(
    "input_names", [("x", "c"), ("c", "x")], ids=["numeric_first", "categorical_first"]
)
def test_optimization_space_with_input_dimension_reduction(
    variables, expected_lower_bounds, input_names
):
    """Check the bounds of the scales of the inputs after a dimension reduction.

    The input x of size 3 is reduced to 2 components;
    the OpenTURNS objects take its columns before the one of the input c,
    whatever the order of the input names.
    """
    optimization_space = DesignSpace()
    for name, size, lower_bound in variables:
        optimization_space.add_real_variable(
            name, size=size, lower_bound=lower_bound, upper_bound=1.0
        )

    model = OTGaussianProcessRegressor(
        _create_dataset_with_vector_input(True),
        OTGaussianProcessRegressor_Settings(
            optimization_space=optimization_space,
            multi_start_algo_settings=None,
            transformer={"x": ("PCA", {"n_components": 2})},
            use_hmat=False,
            input_names=input_names,
        ),
    )
    with mock.patch.object(GaussianProcessFitter, "setOptimizationBounds") as method:
        model.learn()

    learning_set = model.learning_set
    expected = _default_lower_bounds(
        model,
        hstack((
            model.transformer["x"].transform(
                learning_set.get_view(variable_names="x").to_numpy()
            ),
            learning_set.get_view(variable_names="c").to_numpy(),
        )),
    )
    for index, lower_bound in expected_lower_bounds.items():
        expected[index] = lower_bound

    assert_equal(array(method.call_args.args[0].getLowerBound()), expected)


@pytest.mark.parametrize(
    "transformer",
    [{"inputs": "MinMaxScaler"}, {"inputs": "MinMaxScaler", "outputs": "MinMaxScaler"}],
    ids=["input_scaler", "input_output_scalers"],
)
def test_hessian_with_transformers(dataset, transformer):
    """Check the Hessian in the original spaces when the data are scaled."""
    model = OTGaussianProcessRegressor(
        dataset,
        OTGaussianProcessRegressor_Settings(
            transformer=transformer, multi_start_algo_settings=None
        ),
    )
    model.learn()
    input_data = array([[0.3, -0.5], [1.2, 0.7]])
    expected = stack(
        [
            _central_difference(model.predict_jacobian, input_data, column, 1e-5)
            for column in range(2)
        ],
        axis=-1,
    )
    assert_allclose(model.predict_hessian(input_data), expected, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize(
    ("trend", "with_z", "expected"),
    [
        (OTTrend.CONSTANT, False, 1),
        (OTTrend.LINEAR, False, 2),
        (OTTrend.QUADRATIC, False, 3),
        (OTTrend.LINEAR, True, 3),
    ],
    ids=["constant", "linear", "quadratic", "linear_two_numeric_inputs"],
)
def test_categorical_trend_basis_size(trend, with_z, expected):
    """Check that the trend depends on the numeric inputs only."""
    model = _create_categorical_model(
        _create_categorical_dataset(60, with_z=with_z),
        input_names=["x", "c", "z"] if with_z else ["x", "c"],
        trend=trend,
    )
    assert len(model.algo.getTrendCoefficients()) == expected


def test_regressor_chain_with_optimization_space():
    """Check that a regressor chain can include a model with an optimization space."""
    dataset = IODataset()
    x = linspace(0.0, 1.0, 10)[:, None]
    dataset.add_input_variable("x", x)
    dataset.add_output_variable("y", sin(3 * x))
    space = DesignSpace()
    space.add_real_variable("x", lower_bound=0.1, upper_bound=5.0)
    chain = RegressorChain(dataset)
    chain.add_regressor(
        OTGaussianProcessRegressor_Settings(
            optimization_space=space, multi_start_algo_settings=None, use_hmat=False
        )
    )
    chain.learn()
    assert_allclose(chain.predict(array([0.5])), sin(1.5), atol=1e-2)


def test_regressor_chain_with_categorical_input_and_input_dimension_reduction():
    """Check a regressor chain reducing a numeric input with a categorical one.

    The kernel of the model of the chain is built
    from the sizes of the inputs transformed by the chain.
    """
    dataset = _create_dataset_with_vector_input(True)
    chain = RegressorChain(
        dataset, RegressorChain_Settings(transformer={"x": PCA(n_components=1)})
    )
    chain.add_regressor(
        OTGaussianProcessRegressor_Settings(
            multi_start_algo_settings=None, use_hmat=False
        )
    )
    chain.learn()
    input_data = {
        name: dataset.get_view(variable_names=name).to_numpy()[:3]
        for name in ("x", "c")
    }
    # The model interpolates the learning data.
    assert_allclose(
        chain.predict(input_data)["y"],
        dataset.get_view(variable_names="y").to_numpy()[:3],
        rtol=1e-6,
    )


def test_hessian_from_dictionary():
    """Check the Hessian from a dictionary against the one from an array."""
    rng = default_rng(3)
    x = rng.random((20, 2))
    z = rng.random((20, 1))
    dataset = IODataset()
    dataset.add_input_variable("x", x)
    dataset.add_input_variable("z", z)
    dataset.add_output_variable(
        "y", 3 * x[:, [0]] ** 2 + x[:, [0]] * x[:, [1]] + z**2 + x[:, [1]] * z
    )
    model = OTGaussianProcessRegressor(
        dataset,
        OTGaussianProcessRegressor_Settings(
            multi_start_algo_settings=None, use_hmat=False
        ),
    )
    model.learn()
    hessian = model.predict_hessian(array([0.3, 0.6, 0.4]))
    hessian_from_dict = model.predict_hessian({
        "x": array([0.3, 0.6]),
        "z": array([0.4]),
    })
    slices = {"x": slice(0, 2), "z": slice(2, 3)}
    assert hessian_from_dict.keys() == {"y"}
    assert hessian_from_dict["y"].keys() == slices.keys()
    for name_1, slice_1 in slices.items():
        assert hessian_from_dict["y"][name_1].keys() == slices.keys()
        for name_2, slice_2 in slices.items():
            assert_allclose(
                hessian_from_dict["y"][name_1][name_2],
                hessian[:, slice_1, slice_2],
                rtol=0,
                atol=0,
            )
