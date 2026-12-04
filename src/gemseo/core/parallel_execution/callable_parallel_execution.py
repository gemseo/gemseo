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
#        :author: Charlie Vanaret, Francois Gallard, Gilberto Ruiz
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
"""Parallel execution of disciplines and functions using multiprocessing."""

from __future__ import annotations

import logging
import pickle
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import as_completed
from os import getpid
from pathlib import Path
from threading import get_native_id
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar
from typing import Generic
from typing import TypeVar

from docstring_inheritance import GoogleDocstringInheritanceMeta

from gemseo.core.parallel_execution.base_worker_state_owner import (
    enable_pickling_for_workers,
)
from gemseo.core.parallel_execution.base_worker_state_owner import export_worker_states
from gemseo.core.parallel_execution.base_worker_state_owner import import_worker_states
from gemseo.core.parallel_execution.base_worker_state_owner import mark_worker_states
from gemseo.core.parallel_execution.base_worker_state_owner import (
    rollback_worker_states,
)
from gemseo.util._worker_context import tag_process_worker
from gemseo.util._worker_context import tag_thread_worker
from gemseo.util.constant import _enable_parallel_execution
from gemseo.util.constant import n_cpus
from gemseo.util.multiprocessing import start_method
from gemseo.util.multiprocessing.process_pool import check_start_method
from gemseo.util.multiprocessing.process_pool import create_process_pool_executor
from gemseo.util.multiprocessing.process_pool import get_number_of_processes
from gemseo.util.multiprocessing.start_method import MultiProcessingStartMethod

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Sequence
    from concurrent.futures import Executor
    from concurrent.futures import Future

logger = logging.getLogger(__name__)


CallbackType = Callable[[int, Any], None]
"""The type of a callback function."""

ArgT = TypeVar("ArgT")
ReturnT = TypeVar("ReturnT")

CallableType = Callable[[ArgT], ReturnT]


class _TaskCallables(Generic[ArgT, ReturnT]):
    """Manage the call of one callable among callables."""

    callables: Sequence[CallableType[ArgT, ReturnT]]
    """The callables."""

    preprocessors: Iterable[Callable[[int], None]]
    """The preprocessors."""

    def __init__(
        self,
        callables: Sequence[CallableType[ArgT, ReturnT]],
        preprocessors: Iterable[Callable[[int], None]],
    ) -> None:
        """
        Args:
            callables: The callables.
            preprocessors: The functions called before the execution,
                whose unique argument is the task index.
        """  # noqa: D205, D212, D415
        self.callables = callables
        self.preprocessors = preprocessors

    def __call__(self, task_index: int, input_: ArgT) -> ReturnT:
        """Call a callable.

        Args:
            task_index: The index of the callable to call.
            input_: The input to pass to the callable.

        Returns:
            The output of callable.
        """
        index = task_index if len(self.callables) > 1 else 0
        for preprocessor in self.preprocessors:
            preprocessor(index)
        return self.callables[index](input_)


def _uninitialized_worker_task_callables(task_index: int, input_: Any) -> Any:
    """Sentinel raised when ``_init_worker`` did not run in the worker."""
    del task_index, input_
    msg = (
        "The worker task callables are not initialized; "
        "_init_worker did not run in this worker."
    )
    raise RuntimeError(msg)


_worker_task_callables: Callable[[int, Any], Any] = _uninitialized_worker_task_callables
"""The task callables stashed in the worker on pool initialization.

This module global is per worker process: each
[ProcessPoolExecutor][concurrent.futures.ProcessPoolExecutor] worker has its own
copy, set by ``_init_worker`` during pool startup. The parent process never sets
it (the thread-pool path dispatches through ``task_callables`` directly to keep
parent state untouched and avoid clobbering by a nested process pool's workers
inside the same interpreter).

Stashing the callables once per worker lets every
[executor.submit][concurrent.futures.Executor.submit] ship only the task index and
the input through the dispatch queue, instead of re-pickling the workers and
preprocessors for every task.

With the [`fork`][multiprocessing.get_context] start method this also preserves the
parent's shared-memory references (e.g. [Synchronized][multiprocessing.Value]
counters), because the initializer arguments are inherited through ``fork`` without
going through pickle.
"""


def _init_worker(task_callables: _TaskCallables[Any, Any]) -> None:
    """Stash the task callables into a worker module global."""
    global _worker_task_callables
    _worker_task_callables = task_callables


def _init_process_worker(
    task_callables: _TaskCallables[Any, Any],
    parent_id: int,
    parent_path: Path,
) -> None:
    """Initialize a process-pool worker.

    Stash the task callables into a worker module global via ``_init_worker`` and
    tag the worker process with its parent metadata. The metadata is read in the
    worker by the directory manager and the workflow observers, via
    [current_process][multiprocessing.current_process], to resolve the working
    directory of the worker and to rebuild the parent-child execution tree.

    Args:
        task_callables: The task callables to stash in the worker.
        parent_id: The process id of the parent process.
        parent_path: The working directory of the parent at submission time.
    """
    _init_worker(task_callables)
    tag_process_worker(parent_id, parent_path)


def _init_thread_worker(parent_id: int, parent_path: Path) -> None:
    """Initialize a thread-pool worker.

    Tag the worker thread with its parent metadata. The metadata is read in the
    worker by the directory manager and the workflow observers, via
    [current_thread][threading.current_thread], to resolve the working directory
    of the worker and to rebuild the parent-child execution tree. The thread-pool
    path does not stash the task callables in a worker global (it dispatches
    through ``task_callables`` directly), so this initializer only sets metadata.

    Args:
        parent_id: The native id of the parent thread.
        parent_path: The working directory of the parent at submission time.
    """
    tag_thread_worker(parent_id, parent_path)


def _run_task(task_index: int, input_: Any) -> tuple[Any, bytes]:
    """Run a task from the worker module global and export the state changes.

    The state of the
    [BaseWorkerStateOwner][gemseo.core.parallel_execution.base_worker_state_owner.BaseWorkerStateOwner]
    objects changed by the task is exported beside the output,
    and rolled back so that the worker does not accumulate it across tasks.

    Args:
        task_index: The index of the task.
        input_: The input of the task.

    Returns:
        The output of the task and the pickled list of pairs
        (owner identifier, state delta).
        If the states cannot be pickled,
        they are dropped with an error log
        so that the output of the successful task is not lost.
    """
    marks = mark_worker_states()
    try:
        output = _worker_task_callables(task_index, input_)
        states = export_worker_states(marks)
    except BaseException:
        # Roll the state back and discard it, as the task or the export failed,
        # so that the worker does not accumulate state across the next tasks.
        # A failure of the rollback must not replace the original error.
        try:
            rollback_worker_states(marks)
        except Exception:
            logger.exception("Failed to roll back the worker states.")
        raise
    try:
        return output, pickle.dumps(states)
    except Exception:
        logger.exception(
            "Failed to serialize the worker states of task indexed %s; "
            "they are dropped.",
            task_index,
        )
        return output, pickle.dumps([])


class CallableParallelExecution(
    Generic[ArgT, ReturnT],
    metaclass=GoogleDocstringInheritanceMeta,
):
    """Perform a parallel execution of callables.

    The inputs must be independent objects.

    When the tasks run in worker processes,
    the state of the
    [BaseWorkerStateOwner][gemseo.core.parallel_execution.base_worker_state_owner.BaseWorkerStateOwner]
    objects that they changed is reported to the calling process
    once all the tasks are done, in the order of the tasks.
    A task that fails reports no state:
    what it changed before failing is discarded,
    unlike in a serial run where the changes are kept.
    This is not needed with threads, as the memory is shared.
    """

    MultiProcessingStartMethod = MultiProcessingStartMethod
    """An alias of
    [MultiProcessingStartMethod][gemseo.util.multiprocessing.start_method.MultiProcessingStartMethod]."""

    multi_processing_start_method: ClassVar[MultiProcessingStartMethod] = (
        start_method.multi_processing_start_method
    )
    """The start method used for multiprocessing."""

    enable_parallel_execution: ClassVar[bool] = _enable_parallel_execution
    """Whether to parallelize the execution by default.

    When `False`,
    an instance created without `n_processes` uses a single process.
    This class attribute is shared by all the subclasses that do not override it
    and is set by the `enable_parallel_execution` option of the global configuration.
    """

    workers: Sequence[CallableType[ArgT, ReturnT]]
    """The objects that perform the tasks."""

    n_processes: int
    """The maximum simultaneous number of threads or processes.

    When 1,
    the tasks are run one after another in the calling process,
    without any executor.
    """

    use_threading: bool
    """Whether to use threads instead of processes to parallelize the execution."""

    wait_time_between_fork: float
    """The time to wait between two forks of the process/thread.

    Ignored when `n_processes` is 1, as nothing is forked.
    """

    __exceptions_to_re_raise: tuple[type[Exception], ...]
    """The exception from a worker to be raised."""

    def __init__(
        self,
        workers: Sequence[CallableType[ArgT, ReturnT]],
        n_processes: int | None = None,
        use_threading: bool = False,
        wait_time_between_fork: float = 0.0,
        exceptions_to_re_raise: Sequence[type[Exception]] = (),
    ) -> None:
        """
        Args:
            workers: The objects that perform the tasks.
                Either pass one worker, and it will be forked in multiprocessing.
                Or, when using multithreading or different workers, pass one worker
                per input data.
            n_processes: The maximum simultaneous number of threads,
                if `use_threading` is True, or processes otherwise,
                used to parallelize the execution.
                If `None`,
                use the number of CPUs when `enable_parallel_execution` is `True`
                and 1 otherwise.
                When 1,
                the tasks are run one after another in the calling process.
            use_threading: Whether to use threads instead of processes
                to parallelize the execution.
                Multiprocessing will copy (serialize) all the disciplines,
                while threading will share all the memory.
                This is important to note if you want to execute the same
                discipline multiple times, in which case you shall use
                multiprocessing.
            wait_time_between_fork: The time to wait between two forks of the
                process/thread.
                Ignored when `n_processes` is 1, as nothing is forked.
            exceptions_to_re_raise: The exceptions that should be raised again
                when caught inside a worker. If `None`, all exceptions coming from
                workers are caught and the execution is allowed to continue.

        Raises:
            ValueError: If there are duplicated workers in `workers` when
                using multithreading.
        """  # noqa: D205, D212, D415
        self.workers = workers
        if n_processes is None:
            n_processes = n_cpus if self.enable_parallel_execution else 1

        self.n_processes = n_processes
        self.use_threading = use_threading
        self.wait_time_between_fork = wait_time_between_fork
        self.__exceptions_to_re_raise = tuple(exceptions_to_re_raise)
        self._check_unicity(workers)
        self.__check_multiprocessing_start_method()

    @property
    def _is_serial(self) -> bool:
        """Whether the tasks are run one after another in the calling process."""
        return self.n_processes == 1

    def _check_unicity(self, objects: Any) -> None:
        """Check that the objects are unique.

        Args:
            objects: The objects to check.
        """
        if self.use_threading:
            ids = {id(obj) for obj in objects}
            if len(ids) != len(objects):
                msg = (
                    "When using multithreading, all workers shall be different objects."
                )
                raise ValueError(msg)

    def execute(
        self,
        inputs: Sequence[ArgT],
        exec_callbacks: Iterable[CallbackType] = (),
        task_submitted_callback: Callable[[], None] | None = None,
        preprocessors: Iterable[Callable[[int], None]] = (),
    ) -> list[ReturnT | None]:
        """Execute all the processes.

        Args:
            inputs: The input values.
            exec_callbacks: Callback functions called with the
                pair (index, outputs) as arguments when an item is retrieved
                from the processing. Index is the associated index
                in inputs of the input used to compute the outputs.
                If empty, no function is called.
            task_submitted_callback: A callback function called when all the
                tasks are submitted, but not done yet. If `None`, no function
                is called.
            preprocessors: The functions called before the execution,
                whose unique argument is the task index.

        Returns:
            The computed outputs.

        Note:
            With worker processes,
            the state of the
            [BaseWorkerStateOwner][gemseo.core.parallel_execution.base_worker_state_owner.BaseWorkerStateOwner]
            objects changed by the tasks is imported in the calling process
            after all the tasks, in the order of the task indices,
            even when a task raised an exception to be re-raised.
            A failure of the import is logged, and the outputs are still returned.
            This is neither done with threads, where the memory is shared,
            nor with a single process, where the tasks run in the calling process.

        Warning:
            This class relies on multiprocessing features, it is therefore
            necessary to protect its execution with an `if __name__ == '__main__':`
            statement when working on Windows.
        """
        n_tasks = len(inputs)
        if n_tasks == 0:
            return []

        task_callables = _TaskCallables(self.workers, preprocessors)
        if self._is_serial:
            return self.__execute_in_calling_process(
                inputs, task_callables, exec_callbacks, task_submitted_callback
            )

        ordered_outputs: list[ReturnT | None] = [None] * n_tasks
        re_raise: Exception | None = None
        states_by_task: dict[int, list[tuple[str, Any]]] = {}

        try:
            with self._build_executor(task_callables, n_tasks) as executor:
                futures: dict[Future[Any], int] = {}
                # For threading, dispatch through ``task_callables`` directly so that
                # concurrently-running parallel pools in the same process do not
                # clobber each other through the worker module global.
                fn: Callable[[int, Any], Any] = (
                    task_callables if self.use_threading else _run_task
                )
                for task_index, input_ in enumerate(inputs):
                    # Delay the next processes execution after the first one.
                    if self.wait_time_between_fork > 0 and task_index > 0:
                        time.sleep(self.wait_time_between_fork)
                    # Under spawn and forkserver, the workers are started
                    # by the first submission, which pickles the task callables.
                    with enable_pickling_for_workers():
                        future = executor.submit(fn, task_index, input_)
                    futures[future] = task_index

                if task_submitted_callback is not None:
                    task_submitted_callback()

                for future in as_completed(futures):
                    index = futures[future]
                    try:
                        result = future.result()
                    except Exception as err:
                        logger.exception("Failed to execute task indexed %s", index)
                        # Stop the execution only for required exceptions.
                        # Otherwise, keep retrieving the remaining outputs.
                        if isinstance(err, self.__exceptions_to_re_raise):
                            re_raise = err
                            for pending in futures:
                                pending.cancel()
                            break
                    else:
                        if self.use_threading:
                            output = result
                        else:
                            output, serialized_states = result
                            try:
                                states_by_task[index] = pickle.loads(  # noqa: S301
                                    serialized_states
                                )
                            except Exception:
                                # Drop the states but keep the output of the task.
                                logger.exception(
                                    "Failed to deserialize the worker states "
                                    "of task indexed %s; they are dropped.",
                                    index,
                                )
                        ordered_outputs[index] = output
                        for callback in exec_callbacks:
                            callback(index, output)
        finally:
            # Report the states received so far, even when an exception is raised.
            # A failure of the import is logged and neither replaces the exception
            # in flight nor discards the outputs.
            try:
                import_worker_states(
                    state
                    for _, states in sorted(states_by_task.items())
                    for state in states
                )
            except Exception:
                logger.exception("Failed to import the worker states.")

        if re_raise is not None:
            raise re_raise

        return ordered_outputs

    def __execute_in_calling_process(
        self,
        inputs: Sequence[ArgT],
        task_callables: _TaskCallables[ArgT, ReturnT],
        exec_callbacks: Iterable[CallbackType],
        task_submitted_callback: Callable[[], None] | None,
    ) -> list[ReturnT | None]:
        """Run the tasks one after another in the calling process.

        No executor is built,
        so the workers are neither serialized nor run in a child process or thread;
        this is what asking for a single process means.
        For the same reason,
        `wait_time_between_fork` is ignored,
        as nothing is forked.

        Args:
            inputs: The input values.
            task_callables: The callables performing the tasks.
            exec_callbacks: The functions called with the pair (index, outputs)
                once a task is done.
            task_submitted_callback: The function called before running the tasks,
                if any.

        Returns:
            The computed outputs.

        Raises:
            Exception: When a task raises one of the exceptions to be re-raised.
        """
        ordered_outputs: list[ReturnT | None] = [None] * len(inputs)

        if task_submitted_callback is not None:
            task_submitted_callback()

        for task_index, input_ in enumerate(inputs):
            try:
                output = task_callables(task_index, input_)
            except Exception as err:
                logger.exception("Failed to execute task indexed %s", task_index)
                # Stop the execution only for required exceptions.
                # Otherwise, keep running the remaining tasks.
                if isinstance(err, self.__exceptions_to_re_raise):
                    raise
            else:
                ordered_outputs[task_index] = output
                for callback in exec_callbacks:
                    callback(task_index, output)

        return ordered_outputs

    def _build_executor(
        self, task_callables: _TaskCallables[ArgT, ReturnT], n_tasks: int
    ) -> Executor:
        """Return the executor used to dispatch the tasks.

        Args:
            task_callables: The task callables stashed in the worker on initialization.
            n_tasks: The number of tasks to dispatch.

        Returns:
            The configured executor.
        """
        # Capture the parent metadata in the parent context; the pool initializer
        # sets it on each worker, where it is read by the directory manager and
        # the workflow observers (via current_thread()/current_process()) to
        # resolve per-worker working directories and rebuild the execution tree.
        parent_path = Path.cwd()
        if self.use_threading:
            # Never spawn more workers than tasks.
            return ThreadPoolExecutor(
                max_workers=min(n_tasks, self.n_processes),
                initializer=_init_thread_worker,
                initargs=(get_native_id(), parent_path),
            )
        # Never spawn more workers than tasks: extra workers cost a process
        # creation and a pickling of ``task_callables`` (via ``initargs``) for no work.
        return create_process_pool_executor(
            get_number_of_processes(self.n_processes, n_tasks),
            self.multi_processing_start_method,
            _init_process_worker,
            (task_callables, getpid(), parent_path),
        )

    def __check_multiprocessing_start_method(self) -> None:
        """Check the multiprocessing start method with respect to the platform.

        Raises:
            ValueError: If the start method is different from `spawn` on
                Windows platform.
        """
        if not self.use_threading:
            check_start_method(self.multi_processing_start_method)
