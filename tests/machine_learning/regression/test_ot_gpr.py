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
from typing import TYPE_CHECKING
from typing import Final
from unittest import mock
from unittest.mock import Mock

import openturns
import pytest
from numpy import array
from numpy import diag
from numpy import hstack
from numpy import linspace
from numpy import sin
from numpy import zeros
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
from packaging import version
from scipy.optimize import rosen

from gemseo import execute_algo
from gemseo.core.function.array_function import ArrayFunction
from gemseo.dataset.io_dataset import IODataset
from gemseo.doe.factory import doe_library_factory
from gemseo.doe.openturns.settings.ot_opt_lhs import OT_OPT_LHS_Settings
from gemseo.doe.scipy.settings.lhs import LHS_Settings
from gemseo.machine_learning.regression.model.ot_gpr import OTGaussianProcessRegressor
from gemseo.machine_learning.regression.model.ot_gpr_settings import CovarianceModel
from gemseo.machine_learning.regression.model.ot_gpr_settings import (
    OTGaussianProcessRegressor_Settings,
)
from gemseo.machine_learning.regression.model.ot_gpr_settings import Trend
from gemseo.machine_learning.regression.quality import R2Measure
from gemseo.problem.optimization.rosenbrock import Rosenbrock
from gemseo.space.design import DesignSpace
from gemseo.util.testing.helper import assert_exception

if TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy import ndarray

OTGaussianProcessRegressor.hmatrix_assembly_epsilon = 1e-10
OTGaussianProcessRegressor.hmatrix_recompression_epsilon = 1e-10
# The EPSILONs are reduced to make the HMAT-based Kriging interpolating.

OTGaussianProcessRegressor.max_size_for_lapack = 9


# The maximum learning sample size to use LAPACK is reduced to accelerate the tests.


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
        (True, OTGaussianProcessRegressor.max_size_for_lapack, False),
        (True, OTGaussianProcessRegressor.max_size_for_lapack + 1, True),
        (False, OTGaussianProcessRegressor.max_size_for_lapack + 1, False),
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
        "gemseo.machine_learning.regression.model.ot_gpr.GaussianProcessFitter", fail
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
        (Trend.CONSTANT, (2, 1)),
        (Trend.LINEAR, (2, 3)),
        (Trend.QUADRATIC, (2, 6)),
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
    "optimization_space_type",
    [None, "empty", "full"],
)
def test_custom_optimization_space(dataset, optimization_space_type):
    """Check that the optimization bounds can be changed."""
    template = "GeneralLinearModelAlgorithm-DefaultOptimization{}Bound"
    ResourceMap.GetAsScalar(template.format("Upper"))
    lower_bound = [ResourceMap.GetAsScalar(template.format("Lower"))] * 4
    upper_bound = [ResourceMap.GetAsScalar(template.format("Upper"))] * 4

    optimization_space = DesignSpace()
    if optimization_space_type is None:
        optimization_space = None
    elif optimization_space_type == "full":
        lower_bound = (1e-2, 1e-3, 1e-2, 1e-3)
        upper_bound = (1e1, 1e2, 1e1, 1e2)
        optimization_space.add_real_variable(
            "x",
            size=4,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
        )

    model = OTGaussianProcessRegressor(
        dataset,
        OTGaussianProcessRegressor_Settings(
            optimization_space=optimization_space, multi_start_algo_settings=None
        ),
    )
    with mock.patch.object(GaussianProcessFitter, "setOptimizationBounds") as method:
        model.learn()

    interval = method.call_args.args[0]
    assert interval.getLowerBound() == lower_bound
    assert interval.getUpperBound() == upper_bound


def test_multi_start_optimization(dataset):
    """Check that the multi-start optimization works."""
    model = OTGaussianProcessRegressor(dataset)
    model.learn()
    reference_length_scales = model.algo.getCovarianceModel().getFullParameter()
    model.algo.getTrendCoefficients()

    # Here we check that the optimization process is deterministic.
    model = OTGaussianProcessRegressor(dataset)
    model.learn()
    assert model.algo.getCovarianceModel().getFullParameter() == reference_length_scales

    # Here we check that multi-start optimization leads to a different solution.
    model = OTGaussianProcessRegressor(
        dataset,
        OTGaussianProcessRegressor_Settings(
            multi_start_algo_settings=OT_OPT_LHS_Settings(n_samples=2)
        ),
    )
    model.learn()
    assert model.algo.getCovarianceModel().getFullParameter() != reference_length_scales

    # Here we check that the multi_start_xxx arguments are passed to OpenTURNS.
    model = OTGaussianProcessRegressor(
        dataset,
        OTGaussianProcessRegressor_Settings(
            multi_start_algo_settings=LHS_Settings(n_samples=9, strength=2),
        ),
    )
    with mock.patch.object(GaussianProcessFitter, "setOptimizationAlgorithm") as method:
        model.learn()

    optimizer = method.call_args.args[0]
    assert optimizer.__class__.__name__ == "MultiStart"
    doe = array(optimizer.getStartingSample())
    ot_interval = model._OTGaussianProcessRegressor__optimization_space
    design_space = DesignSpace()
    design_space.add_real_variable(
        "x",
        ot_interval.getDimension(),
        lower_bound=ot_interval.getLowerBound(),
        upper_bound=ot_interval.getUpperBound(),
    )
    doe_algo = doe_library_factory.create("LHS")
    assert_equal(
        doe,
        doe_algo.sample_space(
            design_space, settings=LHS_Settings(n_samples=9, strength=2)
        ),
    )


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
        (CovarianceModel.MATERN12, 0.5),
        (
            [
                CovarianceModel.MATERN12,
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


@pytest.mark.parametrize("kernel_type", CovarianceModel)
def test_covariance_kernel_type(dataset, kernel_type):
    """Check the attribute CovarianceModel."""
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
        (array([[1.0, 1.0], [0.2, 0.0]]), (4, 4)),
    ],
)
def test_predict_covariance(kriging, input_data, expected_shape):
    """Check the method predict_covariance."""
    cov_matrix = kriging.predict_covariance(input_data)
    predicted_std = kriging.predict_std(input_data)
    assert cov_matrix.shape == expected_shape
    assert_allclose(diag(cov_matrix), predicted_std.ravel() ** 2)
