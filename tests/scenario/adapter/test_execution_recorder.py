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
"""Tests for the recorder of the executions of a scenario adapter."""

from __future__ import annotations

import pickle
from typing import TYPE_CHECKING

import pytest
from numpy import array
from numpy.testing import assert_array_equal

from gemseo.core.parallel_execution.base_worker_state_owner import BaseWorkerStateOwner
from gemseo.core.parallel_execution.base_worker_state_owner import _worker_state_owners
from gemseo.core.parallel_execution.base_worker_state_owner import (
    enable_pickling_for_workers,
)
from gemseo.core.problem.database import Database
from gemseo.scenario.adapter._execution_recorder import ExecutionRecorder
from gemseo.scenario.adapter._execution_recorder import _ExecutionMark
from gemseo.util.testing.helper import assert_exception

if TYPE_CHECKING:
    from pathlib import Path


def make_database() -> Database:
    """Create a database with one point.

    Returns:
        The database.
    """
    database = Database()
    database.store(array([1.0]), {"f": array([2.0])})
    return database


def make_file(tmp_path: Path, name: str) -> Path:
    """Create an empty file.

    Args:
        tmp_path: The directory of the file.
        name: The name of the file.

    Returns:
        The path of the file.
    """
    path = tmp_path / name
    path.write_text("")
    return path


def record(
    recorder: ExecutionRecorder,
    tmp_path: Path,
    value: float,
    database=False,
    file=False,
) -> None:
    """Record an execution.

    Args:
        recorder: The recorder.
        tmp_path: The directory of the file to be created.
        value: The input value of the execution.
        database: Whether to record a database.
        file: Whether to record a file.
    """
    recorder.record_execution(
        {"x": array([value])},
        make_database() if database else None,
        make_file(tmp_path, f"database_{value}.h5") if file else None,
    )


def test_new_recorder_is_registered() -> None:
    """Check that a new recorder is registered as an owner of a worker state."""
    recorder = ExecutionRecorder()
    assert isinstance(recorder, BaseWorkerStateOwner)
    assert _worker_state_owners[recorder.worker_state_id] is recorder


def test_new_recorder_is_empty() -> None:
    """Check the initial state of a recorder."""
    recorder = ExecutionRecorder()
    assert recorder.input_data_history == []
    assert recorder.databases == []
    assert recorder.database_file_paths == []
    assert recorder.database_file_mtimes == []
    assert recorder.n_local_executions == 0
    assert recorder.last_local_execution_index is None


def test_record_execution_with_input_data_only() -> None:
    """Check that an execution with only input data records only the input data."""
    recorder = ExecutionRecorder()
    recorder.record_execution({"x": array([1.0])})
    assert len(recorder.input_data_history) == 1
    assert_array_equal(recorder.input_data_history[0]["x"], array([1.0]))
    assert recorder.databases == []
    assert recorder.database_file_paths == []
    assert recorder.database_file_mtimes == []


def test_record_execution_with_database() -> None:
    """Check that the database is stored as given."""
    recorder = ExecutionRecorder()
    database = make_database()
    recorder.record_execution({"x": array([1.0])}, database)
    assert recorder.databases == [database]
    assert recorder.databases[0] is database
    assert recorder.database_file_paths == []


def test_record_execution_with_file_path(tmp_path) -> None:
    """Check that the path of the file and its modification time are recorded."""
    recorder = ExecutionRecorder()
    path = make_file(tmp_path, "database.h5")
    recorder.record_execution({"x": array([1.0])}, file_path=path)
    assert recorder.database_file_paths == [path]
    assert recorder.database_file_mtimes == [path.stat().st_mtime_ns]
    assert recorder.databases == []


def test_record_execution_counters(tmp_path) -> None:
    """Check the counter and the index of the executions."""
    recorder = ExecutionRecorder()
    record(recorder, tmp_path, 1.0)
    assert recorder.n_local_executions == 1
    assert recorder.last_local_execution_index == 0
    record(recorder, tmp_path, 2.0)
    record(recorder, tmp_path, 3.0)
    assert recorder.n_local_executions == 3
    assert recorder.last_local_execution_index == 2


def test_mark_worker_state(tmp_path) -> None:
    """Check that the mark has the length of each list and the counters."""
    recorder = ExecutionRecorder()
    record(recorder, tmp_path, 1.0, database=True)
    record(recorder, tmp_path, 2.0, database=True, file=True)
    assert recorder.mark_worker_state() == _ExecutionMark(2, 2, 1, 1, 2, 1)


def test_export_worker_state_without_new_record(tmp_path) -> None:
    """Check that the export is None when nothing was recorded after the mark."""
    recorder = ExecutionRecorder()
    record(recorder, tmp_path, 1.0)
    assert recorder.export_worker_state(recorder.mark_worker_state()) is None
    assert len(recorder.input_data_history) == 1


def test_export_worker_state_of_an_empty_recorder() -> None:
    """Check that the export of an empty recorder is None."""
    recorder = ExecutionRecorder()
    assert recorder.export_worker_state(recorder.mark_worker_state()) is None


@pytest.mark.parametrize("keep_databases", [False, True], ids=["no-keep", "keep"])
def test_export_worker_state(tmp_path, keep_databases) -> None:
    """Check that the export returns the delta since the mark and rolls back."""
    recorder = ExecutionRecorder()
    record(recorder, tmp_path, 1.0, keep_databases, True)
    mark = recorder.mark_worker_state()
    record(recorder, tmp_path, 2.0, keep_databases, True)
    record(recorder, tmp_path, 3.0, keep_databases, True)
    paths = recorder.database_file_paths.copy()
    mtimes = recorder.database_file_mtimes.copy()

    state = recorder.export_worker_state(mark)

    # The recorder is rolled back to the mark.
    assert len(recorder.input_data_history) == 1
    assert len(recorder.database_file_paths) == 1
    assert len(recorder.database_file_mtimes) == 1
    assert len(recorder.databases) == (1 if keep_databases else 0)
    assert recorder.n_local_executions == 1
    assert recorder.last_local_execution_index == 0
    assert_array_equal(recorder.input_data_history[0]["x"], array([1.0]))

    # The exported state is the delta since the mark, with aligned lists.
    assert len(state.input_data_history) == 2
    assert_array_equal(state.input_data_history[0]["x"], array([2.0]))
    assert_array_equal(state.input_data_history[1]["x"], array([3.0]))
    assert state.database_file_paths == paths[1:]
    assert state.database_file_mtimes == mtimes[1:]
    assert len(state.databases) == (2 if keep_databases else 0)


def test_export_worker_state_can_be_pickled(tmp_path) -> None:
    """Check that the exported state can be pickled."""
    recorder = ExecutionRecorder()
    mark = recorder.mark_worker_state()
    record(recorder, tmp_path, 1.0, database=True, file=True)
    state = recorder.export_worker_state(mark)
    copy = pickle.loads(pickle.dumps(state))
    assert len(copy.input_data_history) == 1
    assert len(copy.databases) == 1
    assert copy.database_file_paths == state.database_file_paths


def test_export_worker_state_clears_listeners_without_copy() -> None:
    """Check that the databases are exported without listeners and without copy."""
    recorder = ExecutionRecorder()
    mark = recorder.mark_worker_state()
    database = make_database()
    database.add_new_iter_listener(print)
    recorder.record_execution({"x": array([1.0])}, database)
    state = recorder.export_worker_state(mark)
    assert state.databases[0] is database
    assert database.clear_listeners() == (set(), set())


def test_rollback_worker_state(tmp_path) -> None:
    """Check that the rollback truncates all the records and restores the counters."""
    recorder = ExecutionRecorder()
    record(recorder, tmp_path, 1.0, True, True)
    mark = recorder.mark_worker_state()
    record(recorder, tmp_path, 2.0, True, True)
    record(recorder, tmp_path, 3.0, True, True)
    recorder.rollback_worker_state(mark)
    assert len(recorder.input_data_history) == 1
    assert len(recorder.databases) == 1
    assert len(recorder.database_file_paths) == 1
    assert len(recorder.database_file_mtimes) == 1
    assert recorder.n_local_executions == 1
    assert recorder.last_local_execution_index == 0


def test_rollback_worker_state_misaligned_lists(tmp_path) -> None:
    """Check that each list is truncated at its own mark."""
    recorder = ExecutionRecorder()
    record(recorder, tmp_path, 1.0, database=True)
    # The files are now recorded too, so the lists have different lengths.
    record(recorder, tmp_path, 2.0, database=True, file=True)
    mark = recorder.mark_worker_state()
    assert mark.n_input_data == mark.n_databases == 2
    assert mark.n_database_file_paths == mark.n_database_file_mtimes == 1

    record(recorder, tmp_path, 3.0, database=True, file=True)
    state = recorder.export_worker_state(mark)

    assert len(state.input_data_history) == 1
    assert len(state.databases) == 1
    assert len(state.database_file_paths) == 1
    assert len(state.database_file_mtimes) == 1
    assert len(recorder.input_data_history) == 2
    assert len(recorder.databases) == 2
    assert len(recorder.database_file_paths) == 1
    assert len(recorder.database_file_mtimes) == 1
    assert recorder.n_local_executions == 2
    assert recorder.last_local_execution_index == 1


def make_exported_state(tmp_path: Path, values: list[float]):
    """Export the records of executions made by a worker.

    Args:
        tmp_path: The directory of the files.
        values: The input values of the executions.

    Returns:
        The exported state.
    """
    worker = ExecutionRecorder()
    mark = worker.mark_worker_state()
    for value in values:
        record(worker, tmp_path, value, database=True, file=True)

    return worker.export_worker_state(mark)


def test_import_worker_state(tmp_path) -> None:
    """Check that the import appends the records after the existing ones."""
    recorder = ExecutionRecorder()
    record(recorder, tmp_path, 1.0, database=True, file=True)
    state = make_exported_state(tmp_path, [2.0, 3.0])

    recorder.import_worker_state(state)

    assert [data["x"][0] for data in recorder.input_data_history] == [1.0, 2.0, 3.0]
    assert len(recorder.databases) == 3
    assert recorder.database_file_paths[1:] == state.database_file_paths
    assert recorder.database_file_mtimes[1:] == state.database_file_mtimes
    assert len(recorder.database_file_paths) == 3
    assert len(recorder.database_file_mtimes) == 3


def test_import_worker_state_keeps_the_counters(tmp_path) -> None:
    """Check that the imported records are not executions of this process."""
    recorder = ExecutionRecorder()
    record(recorder, tmp_path, 1.0)
    recorder.import_worker_state(make_exported_state(tmp_path, [2.0, 3.0]))
    assert recorder.n_local_executions == 1
    assert recorder.last_local_execution_index == 0


def test_record_execution_after_import_worker_state(tmp_path) -> None:
    """Check that a local execution is appended after the imported records."""
    recorder = ExecutionRecorder()
    record(recorder, tmp_path, 1.0)
    recorder.import_worker_state(make_exported_state(tmp_path, [2.0, 3.0]))
    record(recorder, tmp_path, 4.0)
    assert recorder.n_local_executions == 2
    assert recorder.last_local_execution_index == 3
    assert len(recorder.input_data_history) == 4


@pytest.mark.parametrize(
    "same_delta", [False, True], ids=["already-recorded", "within-delta"]
)
def test_import_worker_state_duplicate_files(tmp_path, same_delta, snapshot) -> None:
    """Check that records writing the same HDF5 file are not imported."""
    recorder = ExecutionRecorder()
    path = make_file(tmp_path, "database_1.h5")
    state = make_exported_state(tmp_path, [2.0, 3.0])
    if same_delta:
        # Both executions of the worker wrote the same file.
        state.database_file_paths[:] = [path] * 2
    else:
        # The recorder already has the file of the first execution of the worker.
        recorder.record_execution({"x": array([1.0])}, file_path=path)
        state.database_file_paths[0] = path

    with assert_exception(ValueError, snapshot):
        recorder.import_worker_state(state)

    # Nothing is imported.
    assert len(recorder.input_data_history) == (0 if same_delta else 1)
    assert len(recorder.database_file_paths) == (0 if same_delta else 1)
    assert recorder.databases == []


def test_pickle_keeps_the_records(tmp_path) -> None:
    """Check that a normal pickle keeps the records and the counters."""
    recorder = ExecutionRecorder()
    record(recorder, tmp_path, 1.0, True, True)
    record(recorder, tmp_path, 2.0, True, True)

    copy = pickle.loads(pickle.dumps(recorder))

    assert len(copy.input_data_history) == 2
    assert len(copy.databases) == 2
    assert copy.database_file_paths == recorder.database_file_paths
    assert copy.database_file_mtimes == recorder.database_file_mtimes
    assert copy.n_local_executions == 2
    assert copy.last_local_execution_index == 1
    assert recorder.__getstate__()["_worker_state_id"] == recorder.worker_state_id


def test_pickle_for_workers_strips_the_records(tmp_path) -> None:
    """Check that the records are emptied and the counters reset for the workers."""
    recorder = ExecutionRecorder()
    record(recorder, tmp_path, 1.0, True, True)
    record(recorder, tmp_path, 2.0, True, True)

    with enable_pickling_for_workers():
        state = recorder.__getstate__()
        copy = pickle.loads(pickle.dumps(recorder))

    assert state["input_data_history"] == []
    assert state["databases"] == []
    assert state["database_file_paths"] == []
    assert state["database_file_mtimes"] == []
    assert state["n_local_executions"] == 0
    assert state["last_local_execution_index"] is None
    # The identifier is kept, so that the worker is identified by the parent.
    assert state["_worker_state_id"] == recorder.worker_state_id
    assert copy.mark_worker_state() == _ExecutionMark(0, 0, 0, 0, 0, None)
    # The recorder is untouched.
    assert len(recorder.input_data_history) == 2
    assert recorder.n_local_executions == 2


def test_deserialized_recorder_is_registered() -> None:
    """Check that a deserialized recorder is registered under its own identifier."""
    recorder = ExecutionRecorder()
    copy = pickle.loads(pickle.dumps(recorder))
    # The original is still alive, so the copy gets another identifier.
    assert copy.worker_state_id != recorder.worker_state_id
    assert _worker_state_owners[recorder.worker_state_id] is recorder
    assert _worker_state_owners[copy.worker_state_id] is copy
