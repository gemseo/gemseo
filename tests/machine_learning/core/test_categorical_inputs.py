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
"""Test the categorical input variables of the supervised machine learning models."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Final

import pytest
from numpy import array
from numpy import linspace
from numpy.testing import assert_allclose
from numpy.testing import assert_equal

from gemseo.dataset import IODataset
from gemseo.discipline import SurrogateDiscipline
from gemseo.machine_learning import LinearRegressor_Settings
from gemseo.machine_learning import RBFRegressor_Settings
from gemseo.machine_learning.regression.model import LinearRegressor
from gemseo.machine_learning.regression.model import RBFRegressor
from gemseo.machine_learning.transformer.dimension_reduction.pca import PCA
from gemseo.machine_learning.transformer.pipeline import Pipeline
from gemseo.machine_learning.transformer.scaler.min_max_scaler import MinMaxScaler
from gemseo.space import DesignSpace
from gemseo.util.testing.helper import assert_exception

if TYPE_CHECKING:
    from numpy import ndarray

_labels: Final[tuple[str, ...]] = ("a", "b", "c")
"""The labels of the categorical input variable."""


def _create_dataset(storage: str) -> IODataset:
    """Create a dataset whose categorical input is read from a design space.

    The output is `y = 1 + 2 * x + position(c)`.

    Args:
        storage: How the categorical input is stored,
            either `"labels"`, `"positions"` (integers)
            or `"float_positions"`.

    Returns:
        The dataset.
    """
    x = linspace(0.0, 1.0, 12)
    positions = array([i % 3 for i in range(12)])
    dataset = IODataset(dataset_name="categorical")
    dataset.add_input_variable("x", x[:, None])
    if storage == "labels":
        dataset.add_input_variable(
            "c", array(_labels, dtype=object)[positions][:, None]
        )
    elif storage == "positions":
        dataset.add_input_variable("c", positions[:, None])
    else:
        dataset.add_input_variable("c", positions[:, None].astype(float))

    dataset.add_output_variable("y", (1.0 + 2.0 * x + positions)[:, None])
    space = DesignSpace()
    space.add_real_variable("x", lower_bound=0.0, upper_bound=1.0)
    space.add_categorical_variable("c", _labels)
    dataset.misc["input_space"] = space
    return dataset


@pytest.fixture(params=["labels", "positions", "float_positions"])
def dataset(request) -> IODataset:
    """A dataset with a categorical input stored as labels or as positions."""
    return _create_dataset(request.param)


@pytest.fixture
def regressor(dataset) -> LinearRegressor:
    """A trained linear regressor with the default (empty) transformers."""
    model = LinearRegressor(dataset, LinearRegressor_Settings(transformer={}))
    model.learn()
    return model


def test_learning_set_is_encoded(dataset) -> None:
    """Check that the labels are encoded as float positions in the learning set."""
    model = LinearRegressor(dataset, LinearRegressor_Settings(transformer={}))
    column = model.learning_set["inputs", "c", 0]
    assert column.dtype == float
    assert_equal(column.to_numpy(), [i % 3 for i in range(12)])


def test_user_dataset_is_unchanged(dataset) -> None:
    """Check that the encoding does not modify the dataset of the user."""
    original = dataset.copy()
    LinearRegressor(dataset, LinearRegressor_Settings(transformer={}))
    column = ("inputs", "c", 0)
    assert dataset[column].dtype == original[column].dtype
    assert_equal(dataset[column].to_numpy(), original[column].to_numpy())


def test_learning_set_shares_input_space(dataset) -> None:
    """Check that the encoded learning set keeps the input space of the user."""
    model = LinearRegressor(dataset, LinearRegressor_Settings(transformer={}))
    assert model.learning_set.misc["input_space"] is dataset.misc["input_space"]


def test_validity_domain(regressor) -> None:
    """Check the validity domain: the numeric variable is bounded by its data."""
    expected = DesignSpace()
    expected.add_real_variable("x", lower_bound=0.0, upper_bound=1.0)
    expected.add_categorical_variable("c", _labels)
    assert regressor.validity_domain == expected


@pytest.mark.parametrize(
    ("name", "expected"), [("x", [0.5]), ("c", [0.0])], ids=["numeric", "categorical"]
)
def test_input_space_center(regressor, name, expected) -> None:
    """Check the center of the input space, the first label for a categorical one."""
    assert_allclose(regressor.input_space_center[name], expected, atol=1e-12)


@pytest.mark.parametrize(
    ("input_data", "expected"),
    [
        ({"x": array([0.5]), "c": array(["c"])}, [4.0]),
        ({"x": array([0.5]), "c": array([2.0])}, [4.0]),
        ({"x": array([[0.0], [1.0]]), "c": array([["a"], ["b"]])}, [[1.0], [4.0]]),
    ],
    ids=["label", "position", "many_samples"],
)
def test_predict_dict(regressor, input_data, expected) -> None:
    """Check the prediction from a dictionary with labels or positions."""
    # The linear model fits the linear data up to rounding errors.
    assert_allclose(regressor.predict(input_data)["y"], expected, atol=1e-10)


@pytest.mark.parametrize(
    ("input_data", "expected"),
    [
        (array([[0.5, "c"], [0.0, "b"]], dtype=object), [[4.0], [2.0]]),
        (array([[0.5, 2.0], [0.0, 1.0]]), [[4.0], [2.0]]),
        (array([[0.5, "c"], [0.0, 1.0]], dtype=object), [[4.0], [2.0]]),
        (array([0.5, "c"], dtype=object), [4.0]),
    ],
    ids=["labels", "positions", "mixed", "one_sample"],
)
def test_predict_array(regressor, input_data, expected) -> None:
    """Check the prediction from an array with labels or positions."""
    # The linear model fits the linear data up to rounding errors.
    assert_allclose(regressor.predict(input_data), expected, atol=1e-10)


@pytest.mark.parametrize(
    "input_data",
    [
        {"x": array([0.5]), "c": array(["z"])},
        {"x": array([0.5]), "c": array([None])},
        array([0.5, None], dtype=object),
        array([0.5, b"a"], dtype=object),
        {"x": array([0.5]), "c": array([3])},
        {"x": array([0.5]), "c": array([1.5])},
        {"x": array([0.5]), "c": array([-1.0])},
        array([0.5, 3.0]),
        array([0.5, 1.5], dtype=object),
    ],
    ids=[
        "unknown_label",
        "none",
        "none_in_array",
        "bytes_in_array",
        "dict_too_large",
        "dict_not_integral",
        "dict_negative",
        "array",
        "mixed",
    ],
)
def test_predict_invalid_categorical_value(input_data, snapshot) -> None:
    """Check that a value that is neither a label nor a label position is rejected.

    The error names the categorical input variable.
    """
    regressor = LinearRegressor(
        _create_dataset("labels"), LinearRegressor_Settings(transformer={})
    )
    regressor.learn()
    with assert_exception(ValueError, snapshot) as exception_info:
        regressor.predict(input_data)

    assert exception_info.value.__notes__ == [
        "The categorical input variable 'c' has a wrong value."
    ]


@pytest.mark.parametrize(
    ("name", "expected"),
    [("x", [[2.0]]), ("c", [[0.0]])],
    ids=["numeric", "categorical"],
)
def test_predict_jacobian(regressor, name, expected) -> None:
    """Check that the Jacobian can be predicted with labels."""
    jacobian = regressor.predict_jacobian({"x": array([0.5]), "c": array(["b"])})
    assert_allclose(jacobian["y"][name], expected, atol=1e-10)


@pytest.mark.parametrize(
    "values",
    [[0.0, 0.5, 2.0], [0.0, 1.0, 3.0]],
    ids=["not_integral", "out_of_range"],
)
def test_float_positions_not_label_positions(values, snapshot) -> None:
    """Check that float positions of the learning set must be label positions."""
    dataset = IODataset()
    dataset.add_input_variable("x", array([[0.0], [0.5], [1.0]]))
    dataset.add_input_variable("c", array(values)[:, None])
    dataset.add_output_variable("y", array([[0.0], [1.0], [2.0]]))
    space = DesignSpace()
    space.add_real_variable("x", lower_bound=0.0, upper_bound=1.0)
    space.add_categorical_variable("c", _labels)
    dataset.misc["input_space"] = space
    with assert_exception(ValueError, snapshot):
        LinearRegressor(dataset, LinearRegressor_Settings(transformer={}))


def test_other_models_work(dataset) -> None:
    """Check that a model with default transformers learns on categorical data."""
    model = RBFRegressor(dataset, RBFRegressor_Settings())
    model.learn()
    assert_allclose(
        model.predict({"x": array([0.5]), "c": array(["b"])})["y"], [3.0], atol=0.2
    )


@pytest.fixture
def scaled_regressor(dataset) -> LinearRegressor:
    """A linear regressor scaling the inputs and the outputs."""
    return LinearRegressor(
        dataset,
        LinearRegressor_Settings(
            transformer={"inputs": "MinMaxScaler", "outputs": "MinMaxScaler"}
        ),
    )


def test_group_transformer_fitted_on_numeric_input(scaled_regressor) -> None:
    """Check that the transformer of the numeric input is fitted on its data."""
    scaled_regressor.learn()
    transformed_x = scaled_regressor.transformer["x"].transform(array([[0.5]]))
    assert_allclose(transformed_x, [[0.5]], atol=1e-12)


def test_group_transformer_leaves_categorical_input(scaled_regressor) -> None:
    """Check that the categorical column is not scaled.

    The model is then exact on the positions.
    """
    scaled_regressor.learn()
    prediction = scaled_regressor.predict({"x": array([0.5]), "c": array(["c"])})
    assert_allclose(prediction["y"], [4.0], atol=1e-10)


def _create_fitted_scaler() -> MinMaxScaler:
    """Create a scaler fitted on data with two columns.

    Returns:
        The fitted scaler.
    """
    transformer = MinMaxScaler()
    transformer.fit(array([[0.0, 0.0], [1.0, 2.0]]))
    return transformer


@pytest.mark.parametrize(
    "transformer",
    [
        {"inputs": PCA(n_components=1)},
        {"inputs": Pipeline(transformers=[MinMaxScaler(), PCA(n_components=1)])},
        {"inputs": _create_fitted_scaler()},
        {"c": "MinMaxScaler"},
    ],
    ids=[
        "group_dimension_reduction",
        "group_pipeline",
        "group_fitted_transformer",
        "categorical_input",
    ],
)
def test_wrong_transformer(transformer, snapshot) -> None:
    """Check the error raised when a transformer is unsupported.

    With categorical inputs,
    the input group can be neither reduced nor transformed by a fitted transformer,
    and a categorical input cannot have a transformer.
    """
    with assert_exception(ValueError, snapshot):
        LinearRegressor(
            _create_dataset("labels"),
            LinearRegressor_Settings(transformer=transformer),
        )


@pytest.fixture
def categorical_only_regressor() -> LinearRegressor:
    """A linear regressor whose inputs are all categorical."""
    dataset = IODataset()
    dataset.add_input_variable("c", array(["a", "b", "a", "b"], dtype=object)[:, None])
    dataset.add_output_variable("y", array([[0.0], [1.0], [0.0], [1.0]]))
    space = DesignSpace()
    space.add_categorical_variable("c", _labels)
    dataset.misc["input_space"] = space
    return LinearRegressor(
        dataset, LinearRegressor_Settings(transformer={"inputs": "MinMaxScaler"})
    )


def test_predict_without_numeric_input(categorical_only_regressor) -> None:
    """Check the prediction when all the inputs are categorical."""
    categorical_only_regressor.learn()
    assert_allclose(
        categorical_only_regressor.predict({"c": array(["b"])})["y"], [1.0], atol=1e-8
    )


@pytest.fixture
def numeric_dataset() -> IODataset:
    """A dataset without input space."""
    dataset = IODataset()
    dataset.add_input_variable("x", array([[0.0], [1.0], [2.0]]))
    dataset.add_output_variable("y", array([[0.0], [1.0], [2.0]]))
    return dataset


@pytest.fixture
def numeric_regressor(numeric_dataset) -> LinearRegressor:
    """A linear regressor scaling the inputs, trained without input space."""
    return LinearRegressor(
        numeric_dataset,
        LinearRegressor_Settings(transformer={"inputs": "MinMaxScaler"}),
    )


@pytest.mark.parametrize(
    ("fixture_name", "expected"),
    [
        ("scaled_regressor", {"x", "outputs"}),
        ("categorical_only_regressor", set()),
        ("numeric_regressor", {"inputs"}),
    ],
    ids=["numeric_and_categorical", "categorical_only", "no_input_space"],
)
@pytest.mark.parametrize("dataset", ["labels"], indirect=True)
def test_group_transformer_split(dataset, request, fixture_name, expected) -> None:
    """Check the split of the input group transformer on the numeric inputs.

    The input group transformer is replaced by one transformer per numeric input,
    dropped without numeric input
    and kept without input space.
    The parametrized fixture `dataset` is requested
    so that `request.getfixturevalue` can build `scaled_regressor`.
    """
    assert set(request.getfixturevalue(fixture_name).transformer) == expected


def test_no_input_space_keeps_learning_set(numeric_dataset, numeric_regressor) -> None:
    """Check that a model without input space uses the dataset of the user."""
    assert numeric_regressor.learning_set is numeric_dataset


def test_unpickle_model_without_categorical_attributes() -> None:
    """Check that a model saved before the support of categorical inputs predicts."""
    dataset = IODataset()
    dataset.add_input_variable("x", array([[0.0], [1.0], [2.0]]))
    dataset.add_output_variable("y", array([[0.0], [1.0], [2.0]]))
    model = LinearRegressor(
        dataset, LinearRegressor_Settings(transformer={"x": "MinMaxScaler"})
    )
    model.learn()
    state = model.__getstate__()
    del state["_categorical_inputs"]
    restored = LinearRegressor.__new__(LinearRegressor)
    restored.__setstate__(state)
    assert_allclose(restored.predict_jacobian(array([1.5])), [[1.0]], atol=1e-12)


@pytest.fixture
def surrogate_discipline(dataset) -> SurrogateDiscipline:
    """A surrogate discipline with a categorical input."""
    return SurrogateDiscipline.from_settings(LinearRegressor_Settings(), dataset)


@pytest.mark.parametrize(
    ("input_data", "expected"),
    [({}, [2.0]), ({"x": array([0.5]), "c": array(["c"])}, [4.0])],
    ids=["default", "label"],
)
def test_surrogate_discipline_execution(
    surrogate_discipline, input_data, expected
) -> None:
    """Check that a surrogate discipline can be executed with a label."""
    assert_allclose(surrogate_discipline.execute(input_data)["y"], expected, atol=1e-10)


_point: Final[dict[str, ndarray]] = {"x": array([0.5]), "c": array(["b"])}
"""An input point of the surrogate discipline."""


@pytest.fixture(
    params=[{}, {"y": "MinMaxScaler"}], ids=["analytic", "finite_differences"]
)
def differentiated_surrogate_discipline(request) -> SurrogateDiscipline:
    """A surrogate discipline with a categorical input.

    The Jacobian is either analytic
    or approximated by finite differences
    since the regressor cannot predict it with an output variable transformer.
    """
    return SurrogateDiscipline.from_settings(
        LinearRegressor_Settings(), _create_dataset("labels"), transformer=request.param
    )


@pytest.mark.parametrize("compute_all_jacobians", [False, True], ids=["default", "all"])
def test_surrogate_discipline_jacobian(
    differentiated_surrogate_discipline, compute_all_jacobians
) -> None:
    """Check the Jacobian of a surrogate, differentiated wrt its numeric input only."""
    jacobian = differentiated_surrogate_discipline.linearize(
        _point, compute_all_jacobians=compute_all_jacobians
    )
    assert jacobian["y"].keys() == {"x"}
    # The finite differences of the linear model have rounding errors only.
    assert_allclose(jacobian["y"]["x"], [[2.0]], atol=1e-6)
