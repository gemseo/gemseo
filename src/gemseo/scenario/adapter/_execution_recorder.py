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
"""The recorder of the executions of a scenario adapter."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from typing import TYPE_CHECKING
from typing import Any

from gemseo.core.parallel_execution.base_worker_state_owner import BaseWorkerStateOwner
from gemseo.core.parallel_execution.base_worker_state_owner import (
    is_pickling_for_workers,
)
from gemseo.core.parallel_execution.base_worker_state_owner import (
    register_worker_state_owner,
)
from gemseo.util.string import pretty_repr

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from gemseo.core.problem.database import Database


@dataclass
class _ExecutionRecords:
    """The records of executions made by an adapter in a worker process.

    The lists are aligned as the corresponding ones of the adapter.
    """

    input_data_history: list[dict[str, Any]] = field(default_factory=list)
    """The input values of each execution."""

    databases: list[Database] = field(default_factory=list)
    """The listener-free copies of the databases after each execution, if kept."""

    database_file_paths: list[Path] = field(default_factory=list)
    """The paths of the HDF5 files exported after each execution, if saved."""

    database_file_mtimes: list[int] = field(default_factory=list)
    """The modification times (ns) of the HDF5 files right after their export."""


@dataclass(frozen=True)
class _ExecutionMark:
    """The state of the records of an adapter at the start of a task in a worker.

    Each list has its own length,
    as the options `keep_databases` and `save_databases` can change between runs,
    which misaligns the lists.
    """

    n_input_data: int
    """The length of `input_data_history`."""

    n_databases: int
    """The length of `databases`."""

    n_database_file_paths: int
    """The length of `database_file_paths`."""

    n_database_file_mtimes: int
    """The length of `database_file_mtimes`."""

    n_local_executions: int
    """The value of `n_local_executions`."""

    last_local_execution_index: int | None
    """The value of `last_local_execution_index`."""


class ExecutionRecorder(BaseWorkerStateOwner):
    """The recorder of the executions of an `EvaluationScenarioAdapter`.

    It also synchronizes these records from the worker processes
    in which the adapter is executed.
    """

    input_data_history: list[dict[str, Any]]
    """The input values of each execution."""

    databases: list[Database]
    """The copies of the databases after each execution, if kept."""

    database_file_paths: list[Path]
    """The paths of the HDF5 files exported after each execution, if saved."""

    database_file_mtimes: list[int]
    """The modification times (ns) of the HDF5 files right after their export."""

    n_local_executions: int
    """The number of executions recorded in the current process."""

    last_local_execution_index: int | None
    """The index in `input_data_history` of the last execution of this process."""

    def __init__(self) -> None:  # noqa: D107
        self.input_data_history = []
        self.databases = []
        self.database_file_paths = []
        self.database_file_mtimes = []
        self.n_local_executions = 0
        self.last_local_execution_index = None
        register_worker_state_owner(self)

    def record_execution(
        self,
        input_data: dict[str, Any],
        database: Database | None = None,
        file_path: Path | None = None,
    ) -> None:
        """Record an execution made in the current process.

        Args:
            input_data: The input values of the execution.
            database: The database after the execution, if kept.
                It is stored as given, so the caller must pass a copy.
            file_path: The path of the HDF5 file exported after the execution,
                if saved.
                The file must have just been written,
                as its modification time is recorded.
        """
        self.input_data_history.append(input_data)
        self.n_local_executions += 1
        self.last_local_execution_index = len(self.input_data_history) - 1
        if database is not None:
            self.databases.append(database)

        if file_path is not None:
            self.database_file_paths.append(file_path)
            self.database_file_mtimes.append(file_path.stat().st_mtime_ns)

    def mark_worker_state(self) -> _ExecutionMark:  # noqa: D102
        return _ExecutionMark(
            len(self.input_data_history),
            len(self.databases),
            len(self.database_file_paths),
            len(self.database_file_mtimes),
            self.n_local_executions,
            self.last_local_execution_index,
        )

    def export_worker_state(self, mark: _ExecutionMark) -> _ExecutionRecords | None:
        """Export the executions recorded after a mark and roll back to this mark.

        Args:
            mark: The mark of the records.

        Returns:
            The records made after the mark,
            where the kept databases are copies without listeners,
            or `None` if there is none.
        """
        if len(self.input_data_history) <= mark.n_input_data:
            return None

        # The kept databases are copies made at the end of the executions
        # and are removed from the recorder below, so they are not copied again.
        databases = self.databases[mark.n_databases :]
        for database in databases:
            database.clear_listeners()

        records = _ExecutionRecords(
            self.input_data_history[mark.n_input_data :],
            databases,
            self.database_file_paths[mark.n_database_file_paths :],
            self.database_file_mtimes[mark.n_database_file_mtimes :],
        )
        self.rollback_worker_state(mark)
        return records

    def rollback_worker_state(self, mark: _ExecutionMark) -> None:  # noqa: D102
        del self.input_data_history[mark.n_input_data :]
        del self.databases[mark.n_databases :]
        del self.database_file_paths[mark.n_database_file_paths :]
        del self.database_file_mtimes[mark.n_database_file_mtimes :]
        self.n_local_executions = mark.n_local_executions
        self.last_local_execution_index = mark.last_local_execution_index

    def import_worker_state(self, state: _ExecutionRecords) -> None:
        """Append the executions recorded by a worker process.

        Neither `n_local_executions` nor `last_local_execution_index` change.

        Args:
            state: The records exported by the worker process.

        Raises:
            ValueError: If an HDF5 file of the records was already written
                by another execution.
                Nothing is imported in this case.
        """
        paths = state.database_file_paths
        duplicates = set(paths).intersection(self.database_file_paths)
        duplicates.update(path for path in paths if paths.count(path) > 1)
        if duplicates:
            msg = (
                "Several executions of the adapter wrote the same HDF5 files, named "
                f"{pretty_repr(sorted({path.name for path in duplicates}))}. "
                "This happens with the NUMBERED naming "
                "when the adapter is executed in worker processes, "
                "as each of them numbers its files from 1; "
                "use naming=NameGenerator.Naming.UUID instead."
            )
            raise ValueError(msg)

        self.input_data_history.extend(state.input_data_history)
        self.databases.extend(state.databases)
        self.database_file_paths.extend(paths)
        self.database_file_mtimes.extend(state.database_file_mtimes)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        if is_pickling_for_workers():
            # The worker only reports the executions that it makes,
            # as the delta since its mark.
            # With a pool created at each iteration, e.g. by a system-level DOE
            # in a BiLevel formulation, sending the records collected so far
            # would make the pickling quadratic in the number of iterations.
            # The counters are reset to stay consistent with the empty lists.
            state["input_data_history"] = []
            state["databases"] = []
            state["database_file_paths"] = []
            state["database_file_mtimes"] = []
            state["n_local_executions"] = 0
            state["last_local_execution_index"] = None
        return state

    def __setstate__(self, state: Mapping[str, Any]) -> None:
        self.__dict__.update(state)
        register_worker_state_owner(self)
