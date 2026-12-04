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
"""Synchronization of the state of objects mutated in process-pool workers.

An object that is mutated in a worker process of a process pool loses its new state
when the pool dies.
The objects that want to report this state to the calling process derive from
[BaseWorkerStateOwner][gemseo.core.parallel_execution.base_worker_state_owner.BaseWorkerStateOwner]
and are registered with
[register_worker_state_owner][gemseo.core.parallel_execution.base_worker_state_owner.register_worker_state_owner].

Each task run in a worker process:

1. takes a mark of the state of every registered owner before running,
2. exports the delta of state since the marks after running,
   and rolls the owners back to the marks,
   so that a worker handling several tasks does not accumulate state,
3. returns these deltas beside its output.

The calling process then imports the deltas in the order of the tasks.

As a worker reports only the delta of state made by its tasks,
an owner does not need to send the state accumulated before the pool starts.
The owners can skip it when they are pickled to be sent to the workers,
which is told by
[is_pickling_for_workers][gemseo.core.parallel_execution.base_worker_state_owner.is_pickling_for_workers].
"""

from __future__ import annotations

from abc import ABC
from abc import abstractmethod
from contextlib import contextmanager
from contextvars import ContextVar
from logging import getLogger
from typing import TYPE_CHECKING
from typing import Any
from typing import Final
from uuid import uuid4
from weakref import WeakValueDictionary

if TYPE_CHECKING:
    from collections.abc import Generator
    from collections.abc import Iterable
    from collections.abc import Mapping

logger = getLogger(__name__)


class BaseWorkerStateOwner(ABC):
    """An abstract base class for the objects whose worker-mutated state is reported.

    The subclasses must implement
    [mark_worker_state][gemseo.core.parallel_execution.base_worker_state_owner.BaseWorkerStateOwner.mark_worker_state],
    [export_worker_state][gemseo.core.parallel_execution.base_worker_state_owner.BaseWorkerStateOwner.export_worker_state]
    and
    [import_worker_state][gemseo.core.parallel_execution.base_worker_state_owner.BaseWorkerStateOwner.import_worker_state],
    and call
    [register_worker_state_owner][gemseo.core.parallel_execution.base_worker_state_owner.register_worker_state_owner]
    at creation and after unpickling.
    """

    _worker_state_id: str | None = None
    """The identifier of the owner in the registry, shared by its copies in workers.

    `None` until the owner is registered.
    As the identifier is stored in the instance dictionary once set,
    it is pickled with the owner.
    """

    @property
    def worker_state_id(self) -> str:
        """The identifier of the owner in the registry of worker state owners.

        Raises:
            RuntimeError: If the owner is not registered yet.
        """
        if self._worker_state_id is None:
            msg = (
                f"The worker state owner {self.__class__.__name__} is not registered; "
                "call register_worker_state_owner at its creation and after unpickling."
            )
            raise RuntimeError(msg)
        return self._worker_state_id

    @abstractmethod
    def mark_worker_state(self) -> Any:
        """Take a snapshot of the state at the start of a task.

        Returns:
            The mark, to be passed to `export_worker_state`.
        """

    @abstractmethod
    def export_worker_state(self, mark: Any) -> Any | None:
        """Export the delta of state since a mark and roll the state back to the mark.

        The rollback prevents a pool worker from accumulating state across tasks.

        Args:
            mark: The mark returned by `mark_worker_state`.

        Returns:
            The delta of state since the mark, or `None` if nothing changed.
        """

    def rollback_worker_state(self, mark: Any) -> None:
        """Roll the state back to a mark, discarding the delta since this mark.

        This is used when a task failed.
        By default, the delta is exported and dropped;
        the subclasses can override this method to avoid computing it.

        Args:
            mark: The mark returned by `mark_worker_state`.
        """
        self.export_worker_state(mark)

    @abstractmethod
    def import_worker_state(self, state: Any) -> None:
        """Apply a delta of state exported in a worker process.

        This method is called in the calling process.

        Args:
            state: The delta returned by `export_worker_state`.
        """


_pickling_for_workers: Final[ContextVar[bool]] = ContextVar(
    "pickling_for_workers", default=False
)
"""Whether the current thread is starting workers, which pickles their callables."""


@contextmanager
def enable_pickling_for_workers() -> Generator[None, None, None]:
    """Tell the owners that what is pickled in this context is sent to workers.

    The executor uses it around the start of the workers,
    when the callables to run, and so the owners, are pickled to spawned processes.
    It only concerns the current thread.
    """
    token = _pickling_for_workers.set(True)
    try:
        yield
    finally:
        _pickling_for_workers.reset(token)


def is_pickling_for_workers() -> bool:
    """Return whether what is pickled in the current thread is sent to workers.

    An owner can use it in `__getstate__`
    to skip the state that its copy in a worker does not need,
    as the worker only reports the delta of state made by its tasks.

    Returns:
        Whether the pickling is done to start workers.
    """
    return _pickling_for_workers.get()


_worker_state_owners: Final[WeakValueDictionary[str, BaseWorkerStateOwner]] = (
    WeakValueDictionary()
)
"""The registered owners, by identifier.

The owners are weakly referenced, so the registry does not keep them alive.
"""


def register_worker_state_owner(owner: BaseWorkerStateOwner) -> None:
    """Register an owner so that its state is synchronized.

    The identifier of the owner is kept when it is set and free,
    so that a copy created in a spawned worker keeps the identifier
    of the object of the calling process.
    A new one is generated when the owner has none
    or when the identifier is already used by a different live object,
    e.g. a copy made in the same process.

    Args:
        owner: The owner to register.
    """
    worker_state_id = owner._worker_state_id
    registered_owner = (
        None if worker_state_id is None else _worker_state_owners.get(worker_state_id)
    )
    if worker_state_id is None or (
        registered_owner is not None and registered_owner is not owner
    ):
        owner._worker_state_id = worker_state_id = uuid4().hex
    _worker_state_owners[worker_state_id] = owner


def mark_worker_states() -> dict[str, Any]:
    """Take the mark of the state of all the registered owners.

    Returns:
        The marks, by owner identifier.
    """
    return {
        worker_state_id: owner.mark_worker_state()
        for worker_state_id, owner in list(_worker_state_owners.items())
    }


def export_worker_states(marks: Mapping[str, Any]) -> list[tuple[str, Any]]:
    """Export the delta of state of the owners since their marks.

    The state of each owner is rolled back to its mark.

    Args:
        marks: The marks returned by `mark_worker_states`.

    Returns:
        The pairs (owner identifier, delta) of the owners whose state changed.
    """
    states = []
    for worker_state_id, mark in marks.items():
        owner = _worker_state_owners.get(worker_state_id)
        if owner is None:
            continue
        state = owner.export_worker_state(mark)
        if state is not None:
            states.append((worker_state_id, state))
    return states


def rollback_worker_states(marks: Mapping[str, Any]) -> None:
    """Roll the state of the owners back to their marks, without exporting it.

    Args:
        marks: The marks returned by `mark_worker_states`.
    """
    for worker_state_id, mark in marks.items():
        owner = _worker_state_owners.get(worker_state_id)
        if owner is not None:
            owner.rollback_worker_state(mark)


def import_worker_states(states: Iterable[tuple[str, Any]]) -> None:
    """Apply the deltas of state exported in worker processes.

    The deltas of the owners that are no longer registered are ignored.
    A failure of an owner does not prevent the import of the other deltas;
    the first failure is raised at the end.

    Args:
        states: The pairs (owner identifier, delta), in the order of application.

    Raises:
        Exception: The first exception raised by an owner.
    """
    first_error = None
    for worker_state_id, state in states:
        owner = _worker_state_owners.get(worker_state_id)
        if owner is None:
            continue
        try:
            owner.import_worker_state(state)
        except Exception as error:
            if first_error is None:
                first_error = error
            else:
                logger.exception("Failed to import a worker state.")
    if first_error is not None:
        raise first_error
