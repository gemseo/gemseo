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
#    INITIAL AUTHORS - API and implementation and/or documentation
#        :author: Matthias De Lozzo
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
from __future__ import annotations

import pytest
from numpy import array
from numpy import concatenate
from numpy import linspace
from numpy.testing import assert_allclose
from numpy.testing import assert_equal

from gemseo.core.parallel_execution.discipline_execution import DiscParallelExecution
from gemseo.dataset.io_dataset import IODataset
from gemseo.discipline.surrogate import SurrogateDiscipline
from gemseo.machine_learning.regression.model.gpr_settings import (
    GaussianProcessRegressor_Settings,
)
from gemseo.machine_learning.regression.model.linreg import LinearRegressor
from gemseo.machine_learning.regression.model.linreg_settings import (
    LinearRegressor_Settings,
)
from gemseo.machine_learning.regression.quality.r2_measure import R2Measure
from gemseo.machine_learning.transformer.dimension_reduction.pca import PCA
from gemseo.machine_learning.transformer.pipeline import Pipeline
from gemseo.machine_learning.transformer.scaler.min_max_scaler import MinMaxScaler
from gemseo.post.machine_learning.ml_regressor_quality_viewer import (
    MLRegressorQualityViewer,
)
from gemseo.space import DesignSpace
from gemseo.util.comparison import compare_dict_of_arrays
from gemseo.util.pickle import from_pickle
from gemseo.util.pickle import to_pickle
from gemseo.util.repr_html import repr_html_wrapper
from gemseo.util.testing.helper import assert_exception


@pytest.fixture(scope="module")
def dataset():
    """The input-output dataset to train the surrogate discipline."""
    x_1 = array([[0, 0, 0, 0.5, 0.5, 0.5, 1, 1, 1]]).T
    x_2 = array([[0, 0.5, 1, 0, 0.5, 1, 0, 0.5, 1]]).T
    y_1 = 1 + 2 * x_1 + 3 * x_2
    y_2 = -1 - 2 * x_1 - 3 * x_2
    dataset = IODataset(dataset_name="func")
    dataset.add_input_variable("x_1", x_1)
    dataset.add_input_variable("x_2", x_2)
    dataset.add_output_variable("y_1", y_1)
    dataset.add_output_variable("y_2", y_2)
    return dataset


@pytest.fixture(scope="module")
def linear_discipline(dataset) -> SurrogateDiscipline:
    """A surrogate discipline relying on a linear regressor."""
    return SurrogateDiscipline.from_settings(LinearRegressor_Settings(), dataset)


@pytest.mark.parametrize("kwargs", [{}, {"name": "foo"}])
def test_name(dataset, kwargs):
    """Check the name argument."""
    surrogate = SurrogateDiscipline.from_settings(
        LinearRegressor_Settings(), dataset, **kwargs
    )
    assert surrogate.name == ("foo" if kwargs else "LinReg_func")


def test_linearization_mode_with_gradient(linear_discipline) -> None:
    """Check the attribute linearization_mode for a model with gradient."""
    assert linear_discipline.linearization_mode == "auto"


@pytest.fixture(scope="module")
def dataset_with_vector_input() -> IODataset:
    """The dataset whose input variable ``x_2`` has two components."""
    x_1 = array([[0.0], [0.5], [1.0], [0.2], [0.7], [0.9]])
    x_2 = array([
        [0.0, 0.1],
        [0.5, 0.4],
        [1.0, 0.2],
        [0.3, 0.9],
        [0.8, 0.6],
        [0.1, 0.5],
    ])
    dataset = IODataset(dataset_name="vector")
    dataset.add_input_variable("x_1", x_1)
    dataset.add_input_variable("x_2", x_2)
    dataset.add_output_variable("y_1", 1 + 2 * x_1 + x_2.sum(axis=1)[:, None])
    dataset.add_output_variable("y_2", 1 - 2 * x_1 - x_2.sum(axis=1)[:, None])
    return dataset


@pytest.mark.parametrize(
    ("settings", "kwargs", "dataset_name"),
    [
        (GaussianProcessRegressor_Settings(), {}, "dataset"),
        (
            LinearRegressor_Settings(),
            {"transformer": {"x_2": PCA(n_components=1)}},
            "dataset_with_vector_input",
        ),
        (
            LinearRegressor_Settings(),
            {
                "transformer": {
                    "x_2": Pipeline(transformers=[MinMaxScaler(), PCA(n_components=1)])
                }
            },
            "dataset_with_vector_input",
        ),
    ],
    ids=[
        "no_gradient",
        "input_dimension_reduction",
        "input_dimension_reduction_pipeline",
    ],
)
def test_linearization_mode_without_gradient(
    request, settings, kwargs, dataset_name
) -> None:
    """Check the attribute linearization_mode for a model without gradient.

    Either the model cannot predict its Jacobian
    or a transformer of an input variable reduces its dimension.
    """
    dataset = request.getfixturevalue(dataset_name)
    discipline = SurrogateDiscipline.from_settings(settings, dataset, **kwargs)
    assert discipline.linearization_mode == "finite_differences"
    assert {"x_1", "x_2"} == set(discipline.io.input_grammar)
    assert {"y_1", "y_2"} == set(discipline.io.output_grammar)


def test_instantiation_from_model(dataset) -> None:
    """Check the instantiation from a BaseRegressor."""
    model = LinearRegressor(dataset)
    model.learn()
    discipline = SurrogateDiscipline(model)
    assert discipline.linearization_mode == "auto"
    assert {"x_1", "x_2"} == set(discipline.io.input_grammar)
    assert {"y_1", "y_2"} == set(discipline.io.output_grammar)


def test_repr_str(linear_discipline) -> None:
    """Check the __repr__ and __str__ of a surrogate discipline."""
    expected = """Surrogate discipline: LinReg_func
   Dataset name: func
   Dataset size: 9
   Surrogate model: LinearRegressor
   Inputs: x_1, x_2
   Outputs: y_1, y_2
   Linearization mode: auto"""
    assert repr(linear_discipline) == expected
    assert str(linear_discipline) == "LinReg_func"


def test_execute(linear_discipline) -> None:
    """Check the execution of a surrogate discipline."""
    linear_discipline.execute()
    assert compare_dict_of_arrays(
        linear_discipline.io.get_output_data(),
        {"y_1": array([3.5]), "y_2": array([-3.5])},
        tolerance=1e-6,
    )


def test_execute_warning(linear_discipline, caplog):
    """Check the execution of a surrogate discipline outside its domain of validity."""
    linear_discipline.execute({"x_1": array([1000.0])})
    assert caplog.record_tuples[0] == (
        "gemseo.discipline.surrogate",
        30,
        (
            "The surrogate discipline LinReg_func is used at an input point "
            "outside its domain of validity: "
            "{'x_1': array([1000.]), 'x_2': array([0.5])}."
        ),
    )


def test_execute_unknown_label(caplog, snapshot):
    """Check that an unknown label raises its own error and no domain warning."""
    dataset = IODataset()
    dataset.add_input_variable("x", array([[0.0], [0.5], [1.0], [0.2]]))
    dataset.add_input_variable("c", array([["a"], ["b"], ["a"], ["b"]], dtype=object))
    dataset.add_output_variable("y", array([[0.0], [1.0], [2.0], [1.5]]))
    space = DesignSpace()
    space.add_real_variable("x", lower_bound=0.0, upper_bound=1.0)
    space.add_categorical_variable("c", ("a", "b"))
    dataset.misc["input_space"] = space
    discipline = SurrogateDiscipline.from_settings(LinearRegressor_Settings(), dataset)
    caplog.clear()
    with assert_exception(ValueError, snapshot):
        discipline.execute({"x": array([0.5]), "c": array(["foo"], dtype=object)})

    assert not [record for record in caplog.record_tuples if record[1] == 30]


def test_linearize(linear_discipline) -> None:
    """Check the computation of the Jacobian of a surrogate discipline."""
    assert compare_dict_of_arrays(
        linear_discipline.linearize(),
        {
            "y_1": {"x_1": array([[2.0]]), "x_2": array([[3.0]])},
            "y_2": {"x_1": array([[-2.0]]), "x_2": array([[-3.0]])},
        },
        tolerance=1e-6,
    )


def test_linearize_warning(linear_discipline, caplog):
    """Check the linearization of a surrogate outside its domain of validity."""
    linear_discipline.linearize({"x_1": array([1000.0])})
    assert caplog.record_tuples[0] == (
        "gemseo.discipline.surrogate",
        30,
        (
            "The surrogate discipline LinReg_func is used at an input point "
            "outside its domain of validity: "
            "{'x_1': array([1000.]), 'x_2': array([0.5])}."
        ),
    )


def test_parallel_execute(linear_discipline, dataset) -> None:
    """Test the execution of the surrogate discipline in parallel."""
    other_linear_discipline = SurrogateDiscipline.from_settings(
        LinearRegressor_Settings(), dataset
    )

    parallel_execution = DiscParallelExecution(
        [linear_discipline, other_linear_discipline], n_processes=2
    )
    parallel_execution.execute([
        {"x_1": array([0.5]), "x_2": array([0.5])},
        {"x_1": array([1.0]), "x_2": array([1.0])},
    ])

    local_data = linear_discipline.io.get_merged_data(as_dict=False)
    assert_allclose(
        concatenate((local_data["y_1"], local_data["y_2"])),
        array([3.5, -3.5]),
        atol=1e-3,
    )

    local_data = other_linear_discipline.io.get_merged_data(as_dict=False)
    assert_allclose(
        concatenate((local_data["y_1"], local_data["y_2"])),
        array([6.0, -6.0]),
        atol=1e-3,
    )


def test_serialize(linear_discipline, tmp_wd) -> None:
    """Check the serialization of a surrogate discipline."""
    file_path = "discipline.pkl"
    to_pickle(linear_discipline, file_path)

    loaded_discipline = from_pickle(file_path)
    loaded_discipline.execute()

    assert linear_discipline.io.get_merged_data(
        as_dict=False
    ) == loaded_discipline.io.get_merged_data(as_dict=False)


def test_get_error_measure(linear_discipline) -> None:
    """Check that get_error_measure returns an instance of BaseRegressorQuality."""
    error_measure = linear_discipline.get_error_measure("R2Measure")
    assert isinstance(error_measure, R2Measure)
    assert error_measure.model == linear_discipline.regressor


def test_repr_html(dataset) -> None:
    """Check SurrogateDiscipline._repr_html_."""
    discipline = SurrogateDiscipline.from_settings(LinearRegressor_Settings(), dataset)
    assert discipline._repr_html_() == repr_html_wrapper.format(
        "Surrogate discipline: LinReg_func<br/>"
        "<ul>"
        "<li>Dataset name: func</li>"
        "<li>Dataset size: 9</li>"
        "<li>Surrogate model: LinearRegressor</li>"
        "<li>Inputs: x_1, x_2</li>"
        "<li>Outputs: y_1, y_2</li>"
        "<li>Linearization mode: auto</li>"
        "</ul>"
    )


def test_get_quality_viewer(dataset) -> None:
    """Check the method get_quality_viewer()."""
    discipline = SurrogateDiscipline.from_settings(LinearRegressor_Settings(), dataset)
    quality_viewer = discipline.get_quality_viewer()
    assert isinstance(quality_viewer, MLRegressorQualityViewer)
    assert quality_viewer._MLRegressorQualityViewer__regressor == discipline.regressor


@pytest.fixture(scope="module")
def categorical_dataset() -> IODataset:
    """The dataset with a categorical input variable ``c`` defined by its labels."""
    dataset = IODataset(dataset_name="categorical")
    dataset.add_input_variable("x", linspace(0.0, 1.0, 6)[:, None])
    dataset.add_input_variable("c", array(["a", "b", "c"] * 2, dtype=object)[:, None])
    dataset.add_output_variable("y", linspace(0.0, 1.0, 6)[:, None])
    space = DesignSpace()
    space.add_real_variable("x", lower_bound=0.0, upper_bound=1.0)
    space.add_categorical_variable("c", ("a", "b", "c"))
    dataset.misc["input_space"] = space
    return dataset


@pytest.mark.parametrize(
    ("dataset_name", "expected"),
    [
        ("dataset", {"x_1": array([0.5]), "x_2": array([0.5])}),
        ("categorical_dataset", {"x": array([0.5]), "c": array(["a"])}),
    ],
    ids=["average", "categorical"],
)
def test_default_input_data(request, dataset_name, expected):
    """Check the default input values.

    The average training input values are used as default numeric input values
    and the first label as default value of a categorical input variable.
    """
    discipline = SurrogateDiscipline.from_settings(
        LinearRegressor_Settings(), request.getfixturevalue(dataset_name)
    )
    assert_equal(dict(discipline.input_grammar.defaults), expected)
