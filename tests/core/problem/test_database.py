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
#    INITIAL AUTHORS - initial API and implementation and/or
#                        initial documentation
#        :author: Francois Gallard
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
#        :author: Benoit Pauwels - stacked data ; docstrings
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from numpy import array
from numpy import full
from numpy import ones
from numpy.linalg import norm
from numpy.testing import assert_almost_equal
from numpy.testing import assert_array_equal
from pandas import NA
from scipy.optimize import rosen
from scipy.optimize import rosen_der

from gemseo.core.problem.database import Database
from gemseo.core.problem.database import HashableNdarray
from gemseo.dataset.dataset import Dataset
from gemseo.optimization.factory import optimization_library_factory
from gemseo.optimization.scipy_local.settings.lbfgsb import L_BFGS_B_Settings
from gemseo.problem.optimization.rosenbrock import Rosenbrock
from gemseo.space.design import DesignSpace
from gemseo.space.random import RandomSpace
from gemseo.uncertainty.distribution.openturns.uniform_settings import (
    OTUniformDistribution_Settings,
)
from gemseo.util.testing.helper import assert_exception

if TYPE_CHECKING:
    from gemseo.optimization.result import OptimizationResult

dirname = Path(__file__).parent
fail_hdf = dirname / "fail.hdf5"


def rel_err(to_test, ref):
    """Compute the relative error.

    Args:
        to_test: The value to be tested.
        ref: The reference value.
    """
    n_ref = norm(ref)
    err = norm(to_test - ref)
    if n_ref > 1e-14:
        return err / n_ref
    return err


@pytest.fixture
def problem_and_result() -> tuple[Rosenbrock, OptimizationResult]:
    """The Rosenbrock problem solved with L_BFGS_B and the optimization result."""
    rosenbrock = Rosenbrock()
    result = optimization_library_factory.execute(
        rosenbrock, settings=L_BFGS_B_Settings()
    )
    return rosenbrock, result


@pytest.fixture
def problem(problem_and_result) -> Rosenbrock:
    """The Rosenbrock problem solved with L_BFGS_B."""
    return problem_and_result[0]


@pytest.fixture(scope="module")
def simple_database_with_large_x_vect() -> Database:
    """A database with a single element."""
    design_space = DesignSpace()
    design_space.add_real_variable("variable_1")
    design_space.add_real_variable("foo_bar", size=3)
    design_space.add_real_variable("tata", size=2)
    database = Database(input_space=design_space)
    database.store(
        array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0]),
        {"w": 1.0, "x": [2], "y": array([3.0]), "z": array([4.0, 5.0])},
    )
    database.store(
        array([5.0, 4.0, 3.0, 2.0, 1.0, 0.0]),
        {"w": 5.0, "x": [4], "y": array([3.0]), "z": array([2.0, 1.0])},
    )
    database.store(
        array([2.0, 4.0, 6.0, 8.0, 10.0, 12.0]),
        {"w": 2.0, "x": [4], "y": array([6.0]), "z": array([8.0, 10.0])},
    )
    return database


def test_correct_store_unstore(problem) -> None:
    """Test the storage of objective function values and gradient values."""
    database = problem.database
    fname = problem.objective.name
    for x_var in database:
        x_var = x_var.unwrap()
        func_value = database.get_function_value(fname, x_var)
        gname = database.get_gradient_name(fname)
        func_rel_err = rel_err(func_value, rosen(x_var))
        assert_almost_equal(func_rel_err, 0.0, decimal=14)
        grad_value = database.get_function_value(gname, x_var)
        if grad_value is not None:
            grad_rel_err = rel_err(grad_value, rosen_der(x_var))
            assert_almost_equal(grad_rel_err, 0.0, decimal=14)


def test_write_read(tmp_wd, problem) -> None:
    """Test the writing of objective function values and gradient values."""
    database = problem.database
    hdf_file = "rosen.hdf"
    database.to_hdf(hdf_file)
    assert Path(hdf_file).exists()
    fname = problem.objective.name

    loaded_db = Database.from_hdf(hdf_file)

    for x_var in database:
        x_var = x_var.unwrap()
        f_ref = database.get_function_value(fname, x_var)
        gname = database.get_gradient_name(fname)
        df_ref = database.get_function_value(gname, x_var)

        f_loaded = loaded_db.get_function_value(fname, x_var)

        f_rel_err = rel_err(f_ref, f_loaded)
        assert_almost_equal(f_rel_err, 0.0, decimal=14)

        df_loaded = loaded_db.get_function_value(gname, x_var)
        if df_ref is None:
            assert df_loaded is None
        else:
            df_rel_err = rel_err(df_ref, df_loaded)
            assert_almost_equal(df_rel_err, 0.0, decimal=14)


def test_get_output_names() -> None:
    database = Database()
    fname = "f"
    gname = database.get_gradient_name(fname)
    database.store(array([1.0]), {fname: 1, gname: array([1.0])})

    assert database.get_function_names(True) == [fname]
    assert database.get_function_names(False) == [gname, fname]

    assert database.get_function_names() == [fname]
    assert database.get_function_names(False) == [
        gname,
        fname,
    ]


def test_get_f_hist() -> None:
    """Test the objective history extraction."""
    problem = Rosenbrock()
    database = problem.database
    problem.bind_functions()
    for x_vec in (array([0.0, 1.0]), array([1, 2.0])):
        problem.objective.evaluate(x_vec)
        problem.objective.jac(x_vec)

    hist_x = database.get_x_vect_history()
    fname = problem.objective.name
    hist_f = database.get_function_history(fname)
    gname = Database.get_gradient_name(fname)
    hist_g = database.get_function_history(gname)
    hist_g2 = database.get_gradient_history(fname)
    assert len(hist_f) == 2
    assert len(hist_g) == 2
    assert (hist_g == hist_g2).all()
    assert len(hist_f) == len(hist_x)


def test_get_f_hist_rosen(problem) -> None:
    """Test the objective history extraction."""
    database = problem.database
    hist_x = database.get_x_vect_history()
    fname = problem.objective.name
    hist_f = database.get_function_history(fname)
    gname = Database.get_gradient_name(fname)
    hist_g = database.get_function_history(gname)
    hist_g2 = database.get_gradient_history(fname)
    assert len(hist_f) > 2
    assert (hist_g == hist_g2).all()
    assert len(hist_f) == len(hist_x)


def test_clean_from_iteration(problem) -> None:
    """Tests access to design variables by iteration index."""
    database = problem.database
    # clean after iteration 13
    database.clear_from_iteration(13)
    assert len(database) == 13
    # Add another point that cannot already exist
    x_test = array([10.0, -100.0])
    database.store(x_test, {})


def test_get_x_at_iteration() -> None:
    """Tests access to design variables by iteration index."""
    problem = Rosenbrock()
    database = problem.database
    with pytest.raises(ValueError):
        database.get_x_vect(1)
    optimization_library_factory.execute(problem, settings=L_BFGS_B_Settings())
    hist_g2 = database.get_x_vect(21)
    assert database.get_iteration(hist_g2) - 1 == 20
    with pytest.raises(KeyError):
        database.get_iteration(array([123.456]))
    assert_almost_equal(hist_g2[0], 0.92396186, decimal=6)
    assert_almost_equal(hist_g2[1], 0.85259476, decimal=6)
    assert all(database.get_x_vect(-1) == database.get_x_vect(29))


def test_scipy_df0_rosenbrock(problem_and_result) -> None:
    """Tests the storage of optimization solutions."""
    problem, result = problem_and_result
    database = problem.database
    assert result.f_opt < 6.5e-11
    assert norm(database.get_x_vect_history()[-1] - ones(2)) < 2e-5
    assert database.get_function_history("rosen")[-1] < 6.2e-11


@pytest.mark.parametrize("each_iter", [True, False])
@pytest.mark.parametrize("node", ["test_node", ""])
def test_append_export(tmp_wd, each_iter, node) -> None:
    """Test that a database is correctly exported when it is appended.

    Test either after each storage call, or after each iteration, with or without hdf
    node.
    """

    database = Database()
    file_path_db = "db.hdf5"

    n_calls = 20
    outputs = [
        {"y1": array([10.0, 10])},
        {"y2": 20.0},
        {"@y2": array([30.0, 30])},
        {"y3": array([40.0, 40, 40])},
        {"y4": 50.0},
    ]

    def listener(x):
        return database.to_hdf(file_path_db, append=True, hdf_node_path=node)

    if each_iter:
        database.add_new_iter_listener(listener)
    else:
        database.add_store_listener(listener)

    for i in range(n_calls):
        for output in outputs:
            database.store(full(2, i), output)

    if node:
        with pytest.raises(KeyError):
            Database.from_hdf(file_path_db)
    with pytest.raises(KeyError):
        Database.from_hdf(file_path_db, hdf_node_path="wrong_node")

    new_database = Database.from_hdf(file_path_db, hdf_node_path=node)
    assert len(new_database) == len(database)

    for i in range(n_calls):
        x = full(2, i)
        for key, value in database[x].items():
            assert value == pytest.approx(new_database[x][key])


def test_append_export_after_reload(tmp_wd) -> None:
    """Check that appending to a reloaded database writes each entry at its index."""
    n_entries = 50
    database = Database()
    for i in range(n_entries):
        database.store(full(2, i), {"y": float(i)})

    file_path = "db.hdf5"
    database.to_hdf(file_path)
    reloaded_database = Database.from_hdf(file_path)
    reloaded_database.store(full(2, n_entries), {"y": float(n_entries)})
    reloaded_database.to_hdf(file_path, append=True)

    new_database = Database.from_hdf(file_path)
    assert len(new_database) == n_entries + 1
    for i in range(n_entries + 1):
        assert new_database[full(2, i)]["y"] == i


@pytest.fixture
def database_with_ten_entries() -> Database:
    """A database with ten entries, whose input values are 0., ..., 9. in order."""
    database = Database()
    for i in range(10):
        database.store(full(1, i), {})
    return database


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ((9,), [9]),
        ((8, 9), [8, 9]),
        ((9, 8), [9, 8]),
        ((2, 7, 2), [2, 7, 2]),
        (range(10), list(range(10))),
        ((), []),
    ],
    ids=["last", "last two", "last two reversed", "duplicate", "all", "none"],
)
def test_get_indices(database_with_ten_entries, values, expected) -> None:
    """Check that the indices of input values are returned in their order."""
    input_values = [HashableNdarray(full(1, i)) for i in values]
    assert database_with_ten_entries._get_indices(input_values) == expected


def test_get_indices_stops_at_earliest_input_value(monkeypatch) -> None:
    """Check that the scan of the keys stops at the earliest input value."""
    database = Database()
    for i in range(1000):
        database.store(full(1, i), {})

    input_values = [HashableNdarray(full(1, i)) for i in (998, 999)]
    n_hashes = 0
    hash_ = HashableNdarray.__hash__

    def count_hashes(self):
        nonlocal n_hashes
        n_hashes += 1
        return hash_(self)

    monkeypatch.setattr(HashableNdarray, "__hash__", count_hashes)
    assert database._get_indices(input_values) == [998, 999]
    assert n_hashes < 100


def test_get_indices_missing_input_value(database_with_ten_entries, snapshot) -> None:
    """Check that a missing input value raises a KeyError."""
    with assert_exception(KeyError, snapshot):
        database_with_ten_entries._get_indices([HashableNdarray(full(1, 10))])


def test_get_indices_first_missing_input_value(
    database_with_ten_entries, snapshot
) -> None:
    """Check that the error mentions the first missing input value."""
    input_values = [HashableNdarray(full(1, i)) for i in (3, 12, 11)]
    with assert_exception(KeyError, snapshot):
        database_with_ten_entries._get_indices(input_values)


def test_get_x_at_iteration_except(problem) -> None:
    """Tests exception in get_x_vect."""
    with pytest.raises(ValueError):
        problem.database.get_x_vect(1000)


def test_contains_dataname(problem) -> None:
    """Tests data name belonging check."""
    database = problem.database
    assert "toto" not in database.get_function_names(False)


def test_get_history_array(problem) -> None:
    """Tests history extraction into an array."""
    database = problem.database
    values_array, _, _ = database.get_history_array(input_names=["x_1", "x_2"])
    assert_almost_equal(values_array[-1, 1], 1)
    # Test special case with only one iteration:
    database = Database()
    database.store(array([1.0, 1.0]), {"Rosenbrock": 0.0})
    values_array, values_array_names, function_names = database.get_history_array()
    assert_array_equal(values_array, array([[0.0, 1.0, 1.0]]))
    assert values_array_names == ["Rosenbrock", "x_1", "x_2"]
    assert function_names == ["Rosenbrock"]


@pytest.mark.parametrize("input_names", ["label_1", ["label_1"]])
def test_get_history_array_wrong_dimension(
    simple_database_with_large_x_vect,
    input_names,
    snapshot,
) -> None:
    """Check the exception raised when the input names have the wrong dimension."""
    with assert_exception(ValueError, snapshot):
        simple_database_with_large_x_vect.get_history_array(input_names=input_names)


@pytest.mark.parametrize(
    (
        "function_names",
        "input_names",
        "expected_values_array",
        "expected_values_array_names",
        "expected_function_names",
    ),
    [
        (
            "z",
            (),
            array([
                [4.0, 5.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                [2.0, 1.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
                [8.0, 10.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
            ]),
            ["z[0]", "z[1]", "x_1", "x_2", "x_3", "x_4", "x_5", "x_6"],
            "z",
        ),
        (
            "z",
            (
                "variable_1",
                "foo_bar[0]",
                "foo_bar[1]",
                "foo_bar[2]",
                "tata[0]",
                "tata[1]",
            ),
            array([
                [4.0, 5.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                [2.0, 1.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
                [8.0, 10.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
            ]),
            [
                "z[0]",
                "z[1]",
                "variable_1",
                "foo_bar[0]",
                "foo_bar[1]",
                "foo_bar[2]",
                "tata[0]",
                "tata[1]",
            ],
            "z",
        ),
        (
            ("z", "w"),
            (),
            array([
                [4.0, 5.0, 1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                [2.0, 1.0, 5.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
                [8.0, 10.0, 2.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
            ]),
            ["z[0]", "z[1]", "w", "x_1", "x_2", "x_3", "x_4", "x_5", "x_6"],
            ("z", "w"),
        ),
        (
            ("z", "w"),
            (
                "variable_1",
                "foo_bar[0]",
                "foo_bar[1]",
                "foo_bar[2]",
                "tata[0]",
                "tata[1]",
            ),
            array([
                [4.0, 5.0, 1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                [2.0, 1.0, 5.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
                [8.0, 10.0, 2.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
            ]),
            [
                "z[0]",
                "z[1]",
                "w",
                "variable_1",
                "foo_bar[0]",
                "foo_bar[1]",
                "foo_bar[2]",
                "tata[0]",
                "tata[1]",
            ],
            ("z", "w"),
        ),
    ],
)
def test_get_history_array_names(
    simple_database_with_large_x_vect,
    function_names,
    input_names,
    expected_values_array,
    expected_values_array_names,
    expected_function_names,
) -> None:
    """Check that get_history_array works with input names."""
    values_array, values_array_names, function_names = (
        simple_database_with_large_x_vect.get_history_array(
            function_names=function_names, input_names=input_names
        )
    )
    assert_array_equal(values_array, expected_values_array)
    assert values_array_names == expected_values_array_names
    assert function_names == expected_function_names


def test_get_history_array_wrong_f_name(problem, snapshot) -> None:
    """Check that get_history_array raises an error with an unknown function name."""
    with assert_exception(ValueError, snapshot):
        problem.database.get_history_array(function_names=["foo"])

    with assert_exception(ValueError, snapshot):
        problem.database.get_history_array(function_names=["foo", "bar"])


def test_ggobi_export(tmp_wd, problem) -> None:
    """Tests export to GGobi."""
    file_path = "opt_hist.xml"
    problem.database.to_ggobi(file_path=file_path)
    assert Path(file_path).exists()


def test_hdf_grad_export(tmp_wd, problem) -> None:
    """Tests export into HDF."""
    database = problem.database
    f_database_ref, x_database_ref = database.get_history()
    hdf_file = "rosen_grad_test.hdf5"
    database.to_hdf(hdf_file)

    database_read = Database.from_hdf(hdf_file)
    f_database, x_database = database_read.get_history()
    assert array(f_database) == pytest.approx(array(f_database_ref), rel=1e-16)
    assert array(x_database) == pytest.approx(array(x_database_ref), rel=1e-16)
    assert len(database) == len(database_read)


def test_hdf_import() -> None:
    """Tests import from HDF."""
    database = Database.from_hdf(dirname / "rosen_grad.hdf5")
    fname = "rosen"
    gname = Database.get_gradient_name(fname)
    hist_x = database.get_x_vect_history()
    hist_f = database.get_function_history(fname)
    hist_g = database.get_function_history(gname)
    hist_g2 = database.get_gradient_history(fname)
    assert len(hist_f) > 2
    assert len(hist_f) == len(hist_g)
    assert (hist_g == hist_g2).all()
    assert len(hist_f) == len(hist_x)


def test_hdf_import_sob() -> None:
    """Tests import from HDF."""
    database = Database.from_hdf(dirname / "mdf_backup.h5")
    hist_x = database.get_x_vect_history()
    assert len(hist_x) == 5
    for func in ("-y_4", "g_1", "g_2", "g_3"):
        hist_f = database.get_function_history(func)
        assert len(hist_f) == 5
        hist_g = database.get_function_history(Database.get_gradient_name(func))
        assert len(hist_g) == 5


def test_opendace_import(tmp_wd) -> None:
    """Tests import from Opendace."""
    database = Database()
    inf = dirname / "rae2822_cl075_085_mach_068_074.xml"
    database.update_from_opendace(inf)
    outfpath = Path("rae2822_cl075_085_mach_068_074_cp.hdf5")
    database.to_hdf(outfpath)
    assert outfpath.exists()


def test_missing_tag() -> None:
    """Tests the missing tag insertion."""
    database = Database()
    # Store a point with the associated objective function value and
    # gradient value:
    x_vect = array([1.9, 8.9])
    value = rosen(x_vect)
    gradient = rosen_der(x_vect)
    database.store(x_vect, {"Rosenbrock": value, "@Rosenbrock": gradient})
    # Store another point with the associated objective function value
    # only:
    database.store(array([1.0, 1.0]), {"Rosenbrock": 0.0})
    # Check that a missing tag is added during history extraction:
    functions = ["Rosenbrock", Database.get_gradient_name("Rosenbrock")]
    f_history, _ = database.get_history(functions, add_missing_tag=True)
    assert f_history == [[value, gradient], [0.0, "NA"]]


def test__str__database() -> None:
    """Test that the string representation of the database is correct."""
    database = Database()
    x1 = array([1.0, 2.0])
    x2 = array([3.0, 4.5])
    value1 = rosen(x1)
    value2 = rosen(x2)
    database.store(x1, {"Rosenbrock": value1})
    database.store(x2, {"Rosenbrock": value2})

    ref = "{[1. 2.]: {'Rosenbrock': 100.0}, [3.  4.5]: {'Rosenbrock': 2029.0}}"

    assert str(database) == ref


def test_filter_database() -> None:
    """Test that the database is correctly filtered."""
    database = Database()
    x1 = array([1.0, 2.0])
    x2 = array([3.0, 4.5])
    value1 = rosen(x1)
    der_value1 = rosen_der(x1)
    value2 = rosen(x2)
    der_value2 = rosen_der(x2)
    database.store(x1, {"Rosenbrock": value1, "@Rosenbrock": der_value1})
    database.store(x2, {"Rosenbrock": value2, "@Rosenbrock": der_value2})

    # before filter
    assert database[x1] == {"Rosenbrock": value1, "@Rosenbrock": der_value1}
    assert database[x2] == {"Rosenbrock": value2, "@Rosenbrock": der_value2}

    database.filter(["Rosenbrock"])

    # after filter
    assert database[x1] == {"Rosenbrock": value1}
    assert database[x2] == {"Rosenbrock": value2}


def test_fail_import() -> None:
    with pytest.raises(KeyError):
        Database.from_hdf(fail_hdf)


def test_remove_empty_entries() -> None:
    database = Database()
    database.store(array([1.0]), {})
    database.store(array([2.0]), {"f": array([1.0])})
    database.remove_empty_entries()
    assert len(database) == 1
    assert array([2.0]) in database


def test_get_last_n_x() -> None:
    database = Database()
    database.store(ones(1), {})
    database.store(2 * ones(1), {})
    database.store(3 * ones(1), {})
    assert database.get_last_n_x_vect(3) == [ones(1), 2 * ones(1), 3 * ones(1)]
    assert database.get_last_n_x_vect(2) == [2 * ones(1), 3 * ones(1)]

    with pytest.raises(ValueError):
        database.get_last_n_x_vect(4)


def test_name() -> None:
    """Check the name of the database."""

    class NewDatabase(Database):
        pass

    assert NewDatabase().name == "NewDatabase"
    assert Database(name="my_database").name == "my_database"


def test_input_space_explicit_empty_design_space() -> None:
    """Check the description of an explicitly-passed empty design space.

    An explicitly-passed empty [DesignSpace][gemseo.space.design.DesignSpace]
    must be described from the stored input values,
    exactly as the default design space created when no input space is passed.
    """
    database = Database(input_space=DesignSpace())
    database.store(array([1.0, 2.0]), {"y": 3.0})

    input_space = database.input_space
    assert isinstance(input_space, DesignSpace)
    assert tuple(input_space.variables) == (Database.default_input_name,)
    assert input_space.dimension == 2

    dataset = database.to_dataset()
    assert_array_equal(dataset.to_numpy(), array([[1.0, 2.0, 3.0]]))


def test_input_space_random_space_untouched() -> None:
    """Check that a RandomSpace input space is not augmented with a variable.

    Contrary to a [DesignSpace][gemseo.space.design.DesignSpace],
    a [RandomSpace][gemseo.space.random.RandomSpace] cannot hold
    a deterministic, unnamed variable,
    so the input space must be returned unmodified.
    """
    random_space = RandomSpace(name="random_space")
    random_space.add_variable("x", OTUniformDistribution_Settings())
    database = Database(input_space=random_space)
    database.store(array([1.0]), {"y": 2.0})

    input_space = database.input_space
    assert input_space is random_space
    assert list(input_space.variables) == ["x"]


def test_input_space_empty_random_space_untouched() -> None:
    """Check that an empty RandomSpace input space stays empty.

    The unnamed variable is added from a name and a size only,
    which only a [DesignSpace][gemseo.space.design.DesignSpace] accepts,
    so an empty space of another kind must be returned as it is.
    """
    random_space = RandomSpace(name="random_space")
    database = Database(input_space=random_space)
    database.store(array([1.0]), {"y": 2.0})

    input_space = database.input_space
    assert input_space is random_space
    assert not input_space
    assert input_space.dimension == 0


def test_notify_newiter_store_listeners() -> None:
    """Check that notify_new_iter_listeners and notify_store_listeners works
    properly."""
    database = Database()
    database.x_sum = 0

    def add(x) -> None:
        database.x_sum += x

    database.store(array([1]), {"y": 0})
    assert database.notify_new_iter_listeners() is None
    database.add_new_iter_listener(add)
    database.add_store_listener(add)
    database.notify_new_iter_listeners()
    assert database.x_sum == 1
    database.notify_new_iter_listeners(HashableNdarray(array([2])))
    assert database.x_sum == 3
    database.notify_store_listeners()
    assert database.x_sum == 4
    database.notify_store_listeners(HashableNdarray(array([2])))
    assert database.x_sum == 6


@pytest.fixture
def simple_database():
    """A database with a single element."""
    database = Database()
    database.store(
        array([0.0]), {"w": 1.0, "x": [2], "y": array([3.0]), "z": array([4.0, 5.0])}
    )
    return database


def test_clear(simple_database) -> None:
    """Check the Database.clear method."""
    simple_database.clear()
    assert len(simple_database) == 0


def test_last_item(simple_database) -> None:
    """Check that the property last_item is the last item stored in the database."""
    assert simple_database.last_item["y"] == 3.0


def test_get_history_array_with_simple_database(simple_database) -> None:
    """Check get_history_array with a simple database."""
    values_array, variable_names, functions = simple_database.get_history_array()
    assert_almost_equal(values_array, array([[1.0, 2.0, 3.0, 4.0, 5.0, 0.0]]))
    assert variable_names == ["w", "x", "y", "z[0]", "z[1]", "x_1"]
    assert functions == ["w", "x", "y", "z"]


def test_get_output_value(snapshot) -> None:
    """Check get_output()."""
    database = Database()
    input_value = array([1.0])
    output_value = {"y": array([2.0])}
    database.store(input_value, output_value)

    other_input_value = input_value + 0.01
    assert database._Database__get_output(other_input_value) is None
    with assert_exception(ValueError, snapshot):
        database._Database__get_output(2)

    assert database._Database__get_output(1) == output_value
    assert database._Database__get_output(input_value) == output_value
    assert database._Database__get_output(HashableNdarray(input_value)) == output_value

    assert (
        database._Database__get_output(other_input_value, tolerance=0.1) == output_value
    )
    assert (
        database._Database__get_output(
            HashableNdarray(other_input_value), tolerance=0.1
        )
        == output_value
    )


def test_check_output_history_is_empty() -> None:
    """Check check_output_history_is_empty."""
    database = Database()
    database.store(array([1.0]), {"f": array([2.0])})
    assert not database.check_output_history_is_empty("f")
    assert database.check_output_history_is_empty("g")


def test_get_hashable_ndarray(snapshot) -> None:
    """Check get_hashable_ndarray."""
    with assert_exception(KeyError, snapshot):
        Database.get_hashable_ndarray(12)


def test_delitem() -> None:
    """Check __delitem__."""
    database = Database()
    database.store(array([1.0]), {"f": array([2.0])})
    database.store(array([2.0]), {"f": array([3.0])})
    del database[array([1.0])]
    assert len(database) == 1
    assert not database.get(array([1.0]))
    assert database.get(array([2.0]))


@pytest.mark.parametrize("name", ["store_listener", "new_iter_listener"])
def test_add_listener_twice(name):
    """Check that a listener cannot be added twice."""
    database = Database()
    listeners = getattr(database, f"_Database__{name}s")
    assert not listeners

    method = getattr(database, f"add_{name}")
    assert method(sum)
    assert listeners == [sum]
    assert not method(sum)
    assert listeners == [sum]


def test_clear_listeners():
    """Check default clear_listeners."""
    database = Database()
    database.add_new_iter_listener(sum)
    database.add_store_listener(sorted)
    assert database._Database__new_iter_listeners == [sum]
    assert database._Database__store_listeners == [sorted]

    new_iter_listeners, store_listeners = database.clear_listeners()
    assert database._Database__new_iter_listeners == []
    assert database._Database__store_listeners == []
    assert new_iter_listeners == {sum}
    assert store_listeners == {sorted}


@pytest.mark.parametrize(
    ("store_listeners", "new_iter_listeners", "expected"),
    [
        (None, None, (set(), set())),
        ((), None, (set(), {sum, sorted})),
        (None, (), ({sum, sorted}, set())),
        ((), (), ({sum, sorted}, {sum, sorted})),
        ([sum], [sorted], ({sorted}, {sum})),
    ],
)
def test_clear_listeners_arguments(store_listeners, new_iter_listeners, expected):
    """Check the arguments of clear_listeners."""
    database = Database()
    for func in [sum, sorted]:
        database.add_new_iter_listener(func)
        database.add_store_listener(func)
    assert (
        database.clear_listeners(
            store_listeners=store_listeners, new_iter_listeners=new_iter_listeners
        )
        == expected
    )


def test_get_function_history(snapshot):
    """Check that get_function_history raises a KeyError when the name is missing."""
    with assert_exception(KeyError, snapshot):
        Database("foo").get_function_history("g")


@pytest.mark.parametrize(
    "store_orders", [[0, 1, 2, 3], [1, 3, 2, 0], [3, 1, 0, 2], [3, 2, 1, 0]]
)
def test_store_append(tmp_wd, store_orders):
    """Verify the export in append mode with successive store.

    A particular case is treated, store empty values, then store values one at a time,
    versus storing a complete dict.
    """
    db1 = Database()
    db2 = Database()
    bk_file_1 = Path("out_1.h5")
    bk_file_2 = Path("out_2.h5")
    x0 = array([1.0, 2.0])
    x1 = array([2.0, 2.0])

    def _store(x, in_db1, store_z=True, store_t=True, store_s=True):
        values = {}
        if in_db1:
            db = db1
            out_file = bk_file_1
        else:
            db = db2
            out_file = bk_file_2
        if store_z:
            values["z"] = array([sum(x0)])
        if store_t:
            values["t"] = 2 * x0 + 3
        if store_s:
            values["s"] = x0[0]
        db.store(x, values)
        db.to_hdf(out_file, append=True)

    db1.store(x0, {"z": array([sum(x0)])})
    db1.to_hdf(bk_file_1, append=True)
    _store(x0, True, store_z=True, store_t=False)
    _store(x0, True, store_z=False, store_t=True)
    _store(x1, True, store_z=True, store_t=True)

    # Test various orders for storing the data z, t, s
    args_store = [
        [False, False, False],
        [True, False, False],
        [False, True, False],
        [False, False, True],
    ]

    for args in [args_store[i] for i in store_orders]:
        _store(x0, False, *args)
    _store(x1, store_z=True, store_t=True, store_s=True, in_db1=False)

    db_read_1 = Database.from_hdf(bk_file_1)
    db_read_2 = Database.from_hdf(bk_file_2)
    for func in ["z", "t", "s"]:
        f_s = db_read_1.get_function_history(func, with_x_vect=False)
        f_p = db_read_2.get_function_history(func, with_x_vect=False)
        assert_array_equal(f_s, f_p, strict=True)


def test_store_twice(tmp_wd) -> None:
    """Check that store twice the same data in hdf only stores once."""
    database = Database()
    x_vect = array([1.0, 1.0])
    item = {"foo": 0.0}
    database.store(x_vect, item)
    database.store(x_vect, item)
    path = Path("foo.hdf5")
    database.to_hdf(path)
    assert len(Database.from_hdf(path)) == 1


def test_to_dataset_with_missing_integer() -> None:
    """Test the dataset export when there is an integer missing."""
    database = Database()
    database.store(array([1.0]), {"foo": 0, "toto": 1.0})
    database.store(array([0.0]), {"toto": 3.0})
    dataset = database.to_dataset()

    expected_dataset = Dataset()
    expected_dataset.add_variable("input", array([1.0, 0.0]))
    expected_dataset.add_variable(
        "foo",
        array([0, NA]),
    )
    expected_dataset.add_variable("toto", array([1.0, 3.0]))
    expected_dataset["parameters", "foo", 0] = expected_dataset[
        "parameters", "foo", 0
    ].astype("Int64")

    assert dataset.equals(expected_dataset)


def test_to_dataset_exports_a_relaxed_variable_as_float() -> None:
    """Check that a relaxed variable is exported as a float column.

    The dtype is decided from `relaxed_variable_names`,
    the relaxation a driver recorded,
    and not from the values,
    which happen to be integral here even though the run relaxed the
    variable.
    """
    space = DesignSpace()
    space.add_integer_variable("i", lower_bound=0, upper_bound=10)
    database = Database(input_space=space)
    database.store(array([2.0]), {"f": array([1.0])})
    database.store(array([3.0]), {"f": array([2.0])})
    database.relaxed_variable_names = {"i"}

    dataset = database.to_dataset()

    assert dataset["parameters", "i", 0].dtype.kind == "f"


def test_to_dataset_exports_a_non_relaxed_integer_as_integer() -> None:
    """Check that an integer variable the run did not relax stays integer.

    The same values as
    `test_to_dataset_exports_a_relaxed_variable_as_float`,
    but with an empty `relaxed_variable_names`,
    export as an integer column.
    """
    space = DesignSpace()
    space.add_integer_variable("i", lower_bound=0, upper_bound=10)
    database = Database(input_space=space)
    database.store(array([2.0]), {"f": array([1.0])})
    database.store(array([3.0]), {"f": array([2.0])})

    dataset = database.to_dataset()

    assert dataset["parameters", "i", 0].dtype.name == "Int64"


def test_merge_function_histories_copies_matching_functions() -> None:
    """Check that the history of the named functions is copied over."""
    space = DesignSpace()
    space.add_real_variable("x", lower_bound=0.0, upper_bound=10.0)
    database = Database(input_space=space)
    other = Database(input_space=space)
    other.store(array([1.0]), {"f": array([1.0]), "g": array([2.0])})
    other.store(array([2.0]), {"f": array([3.0])})

    database.merge_function_histories(other, ["f", "h"])

    f_history, x_history = database.get_function_history("f", with_x_vect=True)
    assert_almost_equal(f_history, array([1.0, 3.0]))
    assert_almost_equal(x_history, array([[1.0], [2.0]]))
    assert "g" not in database.get_function_names()


def test_merge_function_histories_tolerates_a_function_absent_from_the_other() -> None:
    """Check that a function the other database never evaluated is skipped."""
    space = DesignSpace()
    space.add_real_variable("x", lower_bound=0.0, upper_bound=10.0)
    database = Database(input_space=space)
    other = Database(input_space=space)
    other.store(array([1.0]), {"f": array([1.0])})

    database.merge_function_histories(other, ["f", "unknown"])

    assert len(database) == 1


def test_merge_function_histories_restricts_relaxed_names_to_own_inputs() -> None:
    """Check that only the relaxed names this database itself has are carried over."""
    space = DesignSpace()
    space.add_real_variable("x", lower_bound=0.0, upper_bound=10.0)
    database = Database(input_space=space)

    other_space = DesignSpace()
    other_space.add_real_variable("x", lower_bound=0.0, upper_bound=10.0)
    other_space.add_real_variable("t", lower_bound=0.0, upper_bound=1.0)
    other = Database(input_space=other_space)
    other.relaxed_variable_names = {"x", "t"}

    database.merge_function_histories(other, ())

    assert database.relaxed_variable_names == {"x"}


def test_relaxed_variable_names_default_empty() -> None:
    """Check that a database starts, and clears, with no relaxed variable."""
    database = Database()
    assert database.relaxed_variable_names == set()

    database.relaxed_variable_names = {"i"}
    database.clear()

    assert database.relaxed_variable_names == set()


def test_relaxed_variable_names_hdf_round_trip(tmp_wd) -> None:
    """Check that `relaxed_variable_names` survives an HDF round trip."""
    space = DesignSpace()
    space.add_integer_variable("i", lower_bound=0, upper_bound=10)
    database = Database(input_space=space)
    database.store(array([2.0]), {"f": array([1.0])})
    database.relaxed_variable_names = {"i"}
    path = Path("relaxed.h5")

    database.to_hdf(path)
    loaded = Database.from_hdf(path)

    assert loaded.relaxed_variable_names == {"i"}


def test_relaxed_variable_names_missing_attribute_reads_as_empty(tmp_wd) -> None:
    """Check that a file with no such attribute, e.g. an older one, loads as empty."""
    database = Database()
    database.store(array([1.0]), {"f": array([1.0])})
    path = Path("no_relaxed_names.h5")

    database.to_hdf(path)
    loaded = Database.from_hdf(path)

    assert loaded.relaxed_variable_names == set()


def test_relaxed_variable_names_merged_on_append(tmp_wd) -> None:
    """Check that appending merges the relaxed names instead of overwriting them."""
    space = DesignSpace()
    space.add_integer_variable("i", lower_bound=0, upper_bound=10)
    space.add_integer_variable("j", lower_bound=0, upper_bound=10)
    database = Database(input_space=space)
    database.store(array([2.0, 3.0]), {"f": array([1.0])})
    database.relaxed_variable_names = {"i"}
    path = Path("merged.h5")
    database.to_hdf(path)

    database.store(array([4.0, 5.0]), {"f": array([2.0])})
    database.relaxed_variable_names = {"j"}
    database.to_hdf(path, append=True)

    loaded = Database.from_hdf(path)

    assert loaded.relaxed_variable_names == {"i", "j"}


@pytest.mark.parametrize("string_value", ["some_string", array(["some_string"])])
def test_to_hdf_from_hdf_str(tmp_wd, string_value):
    """Test that a database with str variables is correctly exported and imported."""
    database = Database()
    database.store(array([1.0, 2.0]), {"foo": 0, "toto": string_value})
    database.to_hdf("database.h5")
    loaded_database = Database.from_hdf("database.h5")
    assert loaded_database.last_item == database.last_item


def test_to_hdf_from_hdf_random_space(tmp_wd, caplog) -> None:
    """Check the export to HDF of a database whose input space is a RandomSpace.

    A [RandomSpace][gemseo.space.random.RandomSpace] cannot be serialized to HDF,
    so `to_hdf` must warn and write the database without its input space,
    and `from_hdf` must then rebuild the default one-variable
    [DesignSpace][gemseo.space.design.DesignSpace].
    """
    random_space = RandomSpace()
    random_space.add_variable("x", OTUniformDistribution_Settings())
    database = Database(input_space=random_space)
    database.store(array([1.0]), {"y": 2.0})

    file_path = "database.h5"
    database.to_hdf(file_path)

    assert (
        "The RandomSpace cannot be written to the HDF file "
        f"{file_path} because it is not a design space; "
        "the database is written without it." in caplog.text
    )

    loaded_database = Database.from_hdf(file_path)
    input_space = loaded_database.input_space
    assert isinstance(input_space, DesignSpace)
    assert tuple(input_space.variables) == (Database.default_input_name,)
    assert input_space.dimension == 1
    assert loaded_database.last_item == database.last_item


def test_to_hdf_random_space_warns_once(tmp_wd, caplog) -> None:
    """Check that the non-design space warning is emitted only once.

    A [RandomSpace][gemseo.space.random.RandomSpace] cannot be serialized to HDF,
    so `to_hdf` must warn about it, but only on the first call, even when the
    database is exported several times with `append=True`.
    """
    random_space = RandomSpace(name="random_space")
    random_space.add_variable("x", OTUniformDistribution_Settings())
    database = Database(input_space=random_space)
    database.store(array([1.0]), {"y": 2.0})

    file_path = "database.h5"
    database.to_hdf(file_path)
    database.store(array([2.0]), {"y": 3.0})
    database.to_hdf(file_path, append=True)

    message = (
        "The RandomSpace cannot be written to the HDF file "
        f"{file_path} because it is not a design space; "
        "the database is written without it."
    )
    assert caplog.text.count(message) == 1
