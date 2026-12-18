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
#                           documentation
#        :author: Syver Doving Agdestein
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
"""Test mean squared error measure."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING

import pytest
from numpy import allclose
from numpy.testing import assert_array_equal

from gemseo.discipline.analytic import AnalyticDiscipline
from gemseo.doe.pydoe.settings.pydoe_fullfact import PYDOE_FULLFACT_Settings
from gemseo.machine_learning.regression.model.polyreg import PolynomialRegressor
from gemseo.machine_learning.regression.model.polyreg_settings import (
    PolynomialRegressor_Settings,
)
from gemseo.machine_learning.regression.quality.mse_measure import MSEMeasure
from gemseo.machine_learning.regression.quality.rmse_measure import RMSEMeasure
from gemseo.machine_learning.transformer.scaler.min_max_scaler import MinMaxScaler
from gemseo.scenario.mdo import MDOScenario
from gemseo.space.design import DesignSpace
from gemseo.util.testing.helper import concretize_classes

from ..core.test_base_ml_model import DummyMLModel

if TYPE_CHECKING:
    from gemseo.dataset.dataset import Dataset

model = AnalyticDiscipline({"y": "1+x+x**2"})
model.set_cache(model.CacheType.MEMORY_FULL)

tol_deg_1 = 0.03
tol_deg_2 = 0.001
atol = 1e-12


@pytest.fixture
def dataset() -> Dataset:
    """The dataset used to train the regression models."""
    model.cache.clear()
    design_space = DesignSpace()
    design_space.add_real_variable("x", lower_bound=0.0, upper_bound=1.0)
    scenario = MDOScenario([model], design_space)
    scenario.add_objective("y")
    scenario.execute(PYDOE_FULLFACT_Settings(n_samples=20))
    return model.cache.to_dataset()


@pytest.fixture
def dataset_test() -> Dataset:
    """The dataset used to test the performance of the regression models."""
    model.cache.clear()
    design_space = DesignSpace()
    design_space.add_real_variable("x", lower_bound=0.0, upper_bound=1.0)
    scenario = MDOScenario([model], design_space)
    scenario.add_objective("y")
    scenario.execute(PYDOE_FULLFACT_Settings(n_samples=5))
    return model.cache.to_dataset()


def test_constructor(dataset) -> None:
    """Test construction."""
    with concretize_classes(DummyMLModel):
        model = DummyMLModel(dataset)

    measure = MSEMeasure(model)
    assert measure.model is not None
    assert measure.model.learning_set is dataset


def test_compute_learning_measure(dataset) -> None:
    """Test evaluate learn method."""
    model = PolynomialRegressor(dataset, PolynomialRegressor_Settings(degree=2))
    measure = MSEMeasure(model)
    mse_train = measure.compute_learning_measure()
    assert mse_train < tol_deg_2
    measure = RMSEMeasure(model)
    rmse_train = measure.compute_learning_measure()
    assert abs(mse_train**0.5 - rmse_train) < 1e-6

    model = PolynomialRegressor(dataset, PolynomialRegressor_Settings(degree=1))
    measure = MSEMeasure(model)
    mse_train = measure.compute_learning_measure()
    assert mse_train < tol_deg_1

    model = PolynomialRegressor(
        dataset,
        PolynomialRegressor_Settings(
            degree=2, transformer={"inputs": MinMaxScaler(), "outputs": MinMaxScaler()}
        ),
    )
    measure = MSEMeasure(model)
    mse_train = measure.compute_learning_measure()
    assert mse_train < tol_deg_2


def test_compute_test_measure(dataset, dataset_test) -> None:
    """Test evaluate test method."""
    model = PolynomialRegressor(dataset, PolynomialRegressor_Settings(degree=2))
    mse_test = MSEMeasure(model).compute_test_measure(dataset_test)
    assert mse_test < tol_deg_2
    assert (
        abs(mse_test**0.5 - RMSEMeasure(model).compute_test_measure(dataset_test))
        < 1e-6
    )

    model = PolynomialRegressor(dataset, PolynomialRegressor_Settings(degree=1))
    assert MSEMeasure(model).compute_test_measure(dataset_test) < tol_deg_1

    model = PolynomialRegressor(
        dataset,
        PolynomialRegressor_Settings(
            degree=2, transformer={"inputs": MinMaxScaler(), "outputs": MinMaxScaler()}
        ),
    )
    assert MSEMeasure(model).compute_test_measure(test_data=dataset_test) < tol_deg_2


def test_compute_leave_one_out_measure(dataset) -> None:
    """Test evaluate leave one out method."""
    model = PolynomialRegressor(dataset, PolynomialRegressor_Settings(degree=2))
    measure = MSEMeasure(model)
    mse_loo = measure.compute_leave_one_out_measure()
    assert mse_loo < tol_deg_2
    measure = RMSEMeasure(model)
    rmse_loo = measure.compute_leave_one_out_measure()
    assert abs(mse_loo**0.5 - rmse_loo) < 1e-6

    model = PolynomialRegressor(dataset, PolynomialRegressor_Settings(degree=1))
    measure = MSEMeasure(model)
    mse_loo = measure.compute_leave_one_out_measure()
    assert mse_loo < tol_deg_1


def test_compute_cross_validation_measure(dataset) -> None:
    """Test evaluate k-folds method."""
    model = PolynomialRegressor(dataset, PolynomialRegressor_Settings(degree=2))
    measure = MSEMeasure(model)
    mse_kfolds = measure.compute_cross_validation_measure()
    assert mse_kfolds < tol_deg_2
    measure = RMSEMeasure(model)
    rmse_kfolds = measure.compute_cross_validation_measure()
    assert abs(mse_kfolds**0.5 - rmse_kfolds) < 1e-6

    model = PolynomialRegressor(dataset, PolynomialRegressor_Settings(degree=1))
    measure = MSEMeasure(model)
    mse_kfolds = measure.compute_cross_validation_measure()
    assert mse_kfolds < tol_deg_1

    model = PolynomialRegressor(
        dataset,
        PolynomialRegressor_Settings(
            degree=2, transformer={"inputs": MinMaxScaler(), "outputs": MinMaxScaler()}
        ),
    )
    measure = MSEMeasure(model, fit_transformers=True)
    mse_kfolds = measure.compute_cross_validation_measure()
    assert mse_kfolds < tol_deg_2


def test_compute_bootstrap_measure(dataset) -> None:
    """Test evaluate bootstrap method."""
    model = PolynomialRegressor(dataset, PolynomialRegressor_Settings(degree=2))
    measure = MSEMeasure(model)
    mse_bootstrap = measure.compute_bootstrap_measure()
    assert mse_bootstrap < tol_deg_2
    measure = RMSEMeasure(model)
    rmse_bootstrap = measure.compute_bootstrap_measure()
    rmse_bootstrap_2 = measure.compute_bootstrap_measure(samples=list(range(20)))
    assert abs(rmse_bootstrap - rmse_bootstrap_2) < 1e-6
    assert abs(mse_bootstrap**0.5 - rmse_bootstrap) < 1e-6

    model = PolynomialRegressor(dataset, PolynomialRegressor_Settings(degree=1))
    measure = MSEMeasure(model)
    mse_bootstrap = measure.compute_bootstrap_measure()
    assert mse_bootstrap < tol_deg_1


@pytest.mark.parametrize(
    ("method_name", "class_name"),
    [
        ("compute_bootstrap_measure", "Bootstrap"),
        ("compute_cross_validation_measure", "CrossValidation"),
    ],
)
@pytest.mark.parametrize("fit", [False, True])
def test_fit_transformers(model_for_transformer, class_name, method_name, fit) -> None:
    """Check that the user can fit the transformers with the sub-datasets.

    Otherwise, use the transformers of the assessed models as they are.
    """
    mse = MSEMeasure(model_for_transformer)
    method = getattr(mse, method_name)
    method(seed=0, store_resampling_result=True)
    model = model_for_transformer.resampling_results[class_name][1][0]
    mse = MSEMeasure(model_for_transformer, fit_transformers=fit)
    method = getattr(mse, method_name)
    method(seed=0, store_resampling_result=True)
    new_model = model_for_transformer.resampling_results[class_name][1][0]
    assert (model.algo.y_train_.sum() == new_model.algo.y_train_.sum()) is not fit


@pytest.mark.parametrize(
    "method", ["compute_bootstrap_measure", "compute_cross_validation_measure"]
)
@pytest.mark.parametrize("seed", [None, 0])
def test_seed(model_for_transformer, method, seed) -> None:
    """Check that the seed is correctly used."""
    m = MSEMeasure(model_for_transformer)
    evaluate = getattr(m, method)
    kwargs = {"seed": seed}
    if method == "kfolds":
        kwargs["randomize"] = True

    assert allclose(evaluate(**kwargs), evaluate(**kwargs)) is (seed is not None)


@pytest.mark.parametrize(
    ("method_name", "kwargs"),
    [
        ("compute_leave_one_out_measure", {}),
        ("compute_cross_validation_measure", {"seed": 0}),
        ("compute_bootstrap_measure", {"seed": 0}),
    ],
    ids=["leave_one_out", "cross_validation", "bootstrap"],
)
def test_resampling_keeps_predictions(
    model_for_transformer, method_name, kwargs
) -> None:
    """Check that a resampling method keeps the predictions of the evaluated model."""
    model = deepcopy(model_for_transformer)
    input_data = model.learning_set.get_view(
        group_names=model.learning_set.INPUT_GROUP
    ).to_numpy()
    before = model.predict(input_data)
    getattr(MSEMeasure(model), method_name)(**kwargs)
    assert_array_equal(model.predict(input_data), before)
