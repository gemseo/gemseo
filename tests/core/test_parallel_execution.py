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
#                         documentation
#        :author: Francois Gallard
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
from __future__ import annotations

import logging
import pickle
from copy import copy
from copy import deepcopy
from os import getpid
from threading import get_native_id
from time import sleep
from timeit import default_timer as timer
from typing import Any

import pytest
from numpy import array
from numpy import complex128
from numpy import equal
from scipy.optimize import rosen

from gemseo import create_design_space
from gemseo import create_scenario
from gemseo.core.function.discipline_adapter_generator import DisciplineAdapterGenerator
from gemseo.core.parallel_execution.base_worker_state_owner import BaseWorkerStateOwner
from gemseo.core.parallel_execution.base_worker_state_owner import _worker_state_owners
from gemseo.core.parallel_execution.base_worker_state_owner import (
    enable_pickling_for_workers,
)
from gemseo.core.parallel_execution.base_worker_state_owner import export_worker_states
from gemseo.core.parallel_execution.base_worker_state_owner import import_worker_states
from gemseo.core.parallel_execution.base_worker_state_owner import (
    is_pickling_for_workers,
)
from gemseo.core.parallel_execution.base_worker_state_owner import mark_worker_states
from gemseo.core.parallel_execution.base_worker_state_owner import (
    register_worker_state_owner,
)
from gemseo.core.parallel_execution.base_worker_state_owner import (
    rollback_worker_states,
)
from gemseo.core.parallel_execution.callable_parallel_execution import (
    CallableParallelExecution,
)
from gemseo.core.parallel_execution.callable_parallel_execution import _init_worker
from gemseo.core.parallel_execution.callable_parallel_execution import _run_task
from gemseo.core.parallel_execution.callable_parallel_execution import _TaskCallables
from gemseo.core.parallel_execution.discipline_execution import DiscParallelExecution
from gemseo.core.parallel_execution.discipline_linearization import (
    DiscParallelLinearization,
)
from gemseo.doe.scipy.settings.lhs import LHS_Settings
from gemseo.problem.mdo.sellar.sellar_1 import Sellar1
from gemseo.problem.mdo.sellar.sellar_2 import Sellar2
from gemseo.problem.mdo.sellar.sellar_system import SellarSystem
from gemseo.problem.mdo.sellar.util import get_initial_data
from gemseo.problem.mdo.sellar.util import with_2d_array
from gemseo.problem.mdo.sellar.variable import x_shared
from gemseo.problem.mdo.sellar.variable import y_1
from gemseo.util.multiprocessing import start_method
from gemseo.util.platform import platform_is_windows
from gemseo.util.testing.helper import assert_exception

_execution_logger = "gemseo.core.parallel_execution.callable_parallel_execution"
_owner_logger = "gemseo.core.parallel_execution.base_worker_state_owner"


class CallableWorker:
    """Callable worker."""

    def __call__(self, counter):
        """Callable."""
        return 2 * counter


def function_raising_exception(_) -> None:
    """Raises an Exception."""
    msg = "This is an Exception"
    raise RuntimeError(msg)


def _double(x: float) -> float:
    """Return ``2 * x``; lightweight worker for fast tests."""
    return 2 * x


def _get_worker_ids(x: Any) -> tuple[int, int]:
    """Return the ids of the process and of the thread running the task."""
    del x
    return getpid(), get_native_id()


def test_functional() -> None:
    """Test the execution of functions in parallel."""
    n = 10
    parallel_execution = CallableParallelExecution([rosen])
    output_list = parallel_execution.execute([[0.5] * i for i in range(1, n + 1)])
    assert output_list == [rosen([0.5] * i) for i in range(1, n + 1)]


def test_callback() -> None:
    """Test the execution of callbacks."""

    class Counter:
        def __init__(self):
            self.total = 0

        def callback(self, index, data):
            self.total += 2 * index + (data == 0)

    counter = Counter()
    parallel_execution = CallableParallelExecution([rosen])
    output_data = parallel_execution.execute(
        [[1.0, 1.0], [1.0, 1.0, 1.0]], exec_callbacks=(counter.callback,)
    )
    assert output_data == [0.0, 0.0]
    assert counter.total == 4.0


def test_callback_error(snapshot) -> None:
    parallel_execution = CallableParallelExecution([rosen])
    with assert_exception(TypeError, snapshot):
        parallel_execution.execute(
            [[0.5] * i for i in range(1, 3)], exec_callbacks="toto"
        )


def test_callable() -> None:
    """Test CallableParallelExecution with a Callable worker."""
    n = 2
    function_list = [CallableWorker(), CallableWorker()]
    parallel_execution = CallableParallelExecution(function_list, use_threading=True)
    output_list = parallel_execution.execute([1] * n)
    assert output_list == [2] * n


def test_callable_exception(caplog) -> None:
    """A non-re-raised exception is logged and the failing slot is ``None``."""
    function_list = [function_raising_exception, CallableWorker()]
    parallel_execution = CallableParallelExecution(function_list, use_threading=True)
    outputs = parallel_execution.execute([1, 1])
    assert outputs == [None, 2]
    assert "This is an Exception" in caplog.text


def test_disc_parallel_doe_scenario() -> None:
    s_1 = Sellar1()
    design_space = create_design_space()
    design_space.add_real_variable("x_1", lower_bound=0.0, value=1.0, upper_bound=10.0)
    scenario = create_scenario(
        s_1, y_1, design_space, formulation_name="DisciplinaryOpt"
    )
    n_samples = 20
    scenario.execute(LHS_Settings(n_samples=n_samples, eval_jac=True, n_processes=2))
    assert (
        len(scenario.formulation.problem.database.get_function_history(y_1))
        == n_samples
    )


def test_disc_parallel_doe(
    sellar_with_2d_array, sellar_disciplines, enable_discipline_statistics
) -> None:
    """Test the execution of disciplines in parallel."""
    s_1 = sellar_disciplines.sellar1
    n = 10
    wait_time = 0.02
    parallel_execution = DiscParallelExecution(
        [s_1], n_processes=2, wait_time_between_fork=wait_time
    )
    input_list = []
    for i in range(n):
        inputs = get_initial_data()
        if with_2d_array:  # pragma: no cover
            inputs[x_shared][0][0] = i
        else:
            inputs[x_shared][0] = i
        input_list.append(inputs)

    t_0 = timer()
    outs = parallel_execution.execute(input_list)
    t_f = timer()

    elapsed_time = t_f - t_0
    assert elapsed_time > wait_time * (n - 1)

    assert s_1.execution_statistics.n_executions == n

    func_gen = DisciplineAdapterGenerator(s_1)
    y_0_func = func_gen.get_function([x_shared], [y_1])

    parallel_execution = CallableParallelExecution([y_0_func.evaluate])
    input_list = [array([i, 0], dtype=complex128) for i in range(n)]
    output_list = parallel_execution.execute(input_list)

    for i in range(n):
        inputs = get_initial_data()
        if with_2d_array:
            inputs[x_shared][0][0] = i
        else:
            inputs[x_shared][0] = i
        s_1.execute(inputs)
        assert s_1.io.output_data[y_1] == outs[i][y_1]
        assert s_1.io.output_data[y_1] == output_list[i]


def test_parallel_lin() -> None:
    disciplines = [Sellar1(), Sellar2(), SellarSystem()]
    parallel_execution = DiscParallelLinearization(disciplines)

    input_list = []
    for i in range(3):
        inpts = get_initial_data()
        inpts[x_shared][0] = i + 1
        input_list.append(inpts)
    outs = parallel_execution.execute(input_list)

    disciplines2 = [Sellar1(), Sellar2(), SellarSystem()]

    for i, disc in enumerate(disciplines):
        inpts = get_initial_data()
        inpts[x_shared][0] = i + 1

        j_ref = disciplines2[i].linearize(inpts)

        for f, jac_loc in disc.jac.items():
            for x, dfdx in jac_loc.items():
                assert (dfdx == j_ref[f][x]).all()
                assert (dfdx == outs[i][f][x]).all()


def test_disc_parallel_threading_proc(
    sellar_with_2d_array, sellar_disciplines, snapshot
) -> None:
    disciplines = copy(sellar_disciplines)
    parallel_execution = DiscParallelExecution(
        disciplines, n_processes=2, use_threading=True
    )
    outs1 = parallel_execution.execute([None] * 3)

    disciplines = copy(sellar_disciplines)
    parallel_execution = DiscParallelExecution(disciplines, n_processes=2)
    outs2 = parallel_execution.execute([None] * 3)

    for out_d1, out_d2 in zip(outs1, outs2, strict=False):
        for name, val in out_d2.items():
            assert equal(out_d1[name], val).all()

    disciplines = [sellar_disciplines.sellar1] * 2

    with assert_exception(ValueError, snapshot):
        DiscParallelExecution(
            disciplines,
            n_processes=2,
            use_threading=True,
        )


def test_task_submitted_callback() -> None:
    """The ``task_submitted_callback`` runs once between submit and gather."""
    seen = []

    def on_submitted() -> None:
        seen.append("submitted")

    par = CallableParallelExecution(
        [CallableWorker(), CallableWorker()], n_processes=2, use_threading=True
    )
    outputs = par.execute([3, 4], task_submitted_callback=on_submitted)
    assert outputs == [6, 8]
    assert seen == ["submitted"]


def test_not_worker(caplog) -> None:
    """Test that an exception is shown when a worker is not acceptable.

    The `TypeError` exception is caught by `worker`, but the execution continues.
    However, an error message has to be shown to the user.
    """
    parallel_execution = CallableParallelExecution(["toto"])
    parallel_execution.execute([[0.5]])
    assert "'str' object is not callable" in caplog.text


def f(x: float = 0.0) -> float:
    """A function that raises an exception on certain conditions."""
    if x == 0:
        msg = "Undefined"
        raise ValueError(msg)
    return x + 1


@pytest.mark.parametrize(
    ("exceptions", "raises_exception"),
    [((), False), ((ValueError,), True), ((RuntimeError,), False)],
)
def test_re_raise_exceptions(exceptions, raises_exception, snapshot) -> None:
    """Test that exceptions inside workers are properly handled.

    Args:
        exceptions: The exceptions that should not be ignored.
        raises_exception: Whether the input exception matches the one in the
            reference function.
    """
    parallel_execution = CallableParallelExecution(
        [f],
        n_processes=2,
        exceptions_to_re_raise=exceptions,
        wait_time_between_fork=0.1,
    )

    input_list = [array([1.0]), array([0.0])]

    if raises_exception:
        with assert_exception(ValueError, snapshot):
            parallel_execution.execute(input_list)
    else:
        assert parallel_execution.execute(input_list) == [array([2.0]), None]


@pytest.fixture
def reset_default_multiproc_method():
    """Restore the default multiprocessing start method."""
    yield
    CallableParallelExecution.multi_processing_start_method = (
        start_method.multi_processing_start_method
    )


@pytest.mark.parametrize(
    ("parallel_class", "n_calls_attr", "add_diff", "expected_n_calls"),
    [
        (DiscParallelExecution, "n_executions", False, 2),
        (DiscParallelLinearization, "n_linearizations", False, 0),
        (DiscParallelLinearization, "n_linearizations", True, 2),
    ],
)
@pytest.mark.parametrize(
    "mp_start_method",
    [
        CallableParallelExecution.MultiProcessingStartMethod.SPAWN,
        "threading",
        *(
            ()
            if platform_is_windows
            else (CallableParallelExecution.MultiProcessingStartMethod.FORK,)
        ),
    ],
)
def test_multiprocessing_context(
    parallel_class,
    n_calls_attr,
    mp_start_method,
    add_diff,
    expected_n_calls,
    reset_default_multiproc_method,
    enable_discipline_statistics,
) -> None:
    """Test the multiprocessing where the method for the context is changed.

    The test is applied on both parallel execution and linearization, with and without
    the definition of differentiated I/O.
    """
    # Just for the test purpose, we consider multithreading as a mp_start_method
    # and set the boolean `use_threading` from this.
    use_threading = mp_start_method == "threading"
    if not use_threading:
        CallableParallelExecution.multi_processing_start_method = mp_start_method

    sellar = Sellar1()
    if add_diff:
        sellar.add_differentiated_inputs()
        sellar.add_differentiated_outputs()
    workers = [sellar, deepcopy(sellar)] if use_threading else [sellar]

    parallel_execution = parallel_class(workers, use_threading=use_threading)

    atom_inputs = get_initial_data()
    del atom_inputs[y_1]
    atom_inputs_half = atom_inputs.copy()
    for name, value in atom_inputs_half.items():
        atom_inputs_half[name] = value / 2

    input_list = [atom_inputs, atom_inputs_half]

    parallel_execution.execute(input_list)
    if use_threading:
        expected_n_calls /= 2
    assert getattr(sellar.execution_statistics, n_calls_attr) == expected_n_calls


def test_task_submitted_callback_error(snapshot) -> None:
    function_list = [rosen] * 3
    parallel_execution = CallableParallelExecution(function_list)

    with assert_exception(TypeError, snapshot):
        parallel_execution.execute(
            [[0.5] * i for i in range(1, 3)],
            task_submitted_callback="not_callable",
        )


@pytest.mark.parametrize("use_threading", [True, False])
def test_execute_empty_inputs(use_threading) -> None:
    """An empty input list yields an empty output list."""
    par = CallableParallelExecution([_double], use_threading=use_threading)
    assert par.execute([]) == []


@pytest.mark.parametrize("use_threading", [True, False])
@pytest.mark.parametrize(
    ("n_processes", "n_tasks", "expected"),
    [(8, 2, 2), (2, 8, 2), (4, 4, 4)],
)
def test_executor_caps_workers_at_n_tasks(
    use_threading, n_processes, n_tasks, expected
) -> None:
    """The executor never spawns more workers than tasks.

    Spawning more workers than tasks wastes a process/thread creation and, for the
    process pool, a pickling of the task callables through ``initargs`` for no work.
    """
    par = CallableParallelExecution(
        [_double], n_processes=n_processes, use_threading=use_threading
    )
    task_callables = _TaskCallables([_double], ())
    with par._build_executor(task_callables, n_tasks) as executor:
        assert executor._max_workers == expected


def test_preprocessors_receive_task_index() -> None:
    """Preprocessors are called with the task index of each input."""
    seen = []

    def preprocessor(index: int) -> None:
        seen.append(index)

    par = CallableParallelExecution([_double], use_threading=True)
    outputs = par.execute([10, 20, 30], preprocessors=(preprocessor,))
    assert outputs == [20, 40, 60]
    # With a single worker the index is always ``0``.
    assert sorted(seen) == [0, 0, 0]


def test_preprocessors_per_worker_index() -> None:
    """With several workers the preprocessor is called with the worker index."""
    seen = []

    def preprocessor(index: int) -> None:
        seen.append(index)

    workers = [CallableWorker(), CallableWorker(), CallableWorker()]
    par = CallableParallelExecution(workers, use_threading=True)
    par.execute([1, 1, 1], preprocessors=(preprocessor,))
    assert sorted(seen) == [0, 1, 2]


def test_multiple_exec_callbacks_all_run() -> None:
    """Every callback in ``exec_callbacks`` is invoked for each result."""
    a_calls: list[tuple[int, float]] = []
    b_calls: list[tuple[int, float]] = []

    par = CallableParallelExecution([_double], use_threading=True)
    outputs = par.execute(
        [1, 2, 3],
        exec_callbacks=(
            lambda i, v: a_calls.append((i, v)),
            lambda i, v: b_calls.append((i, v)),
        ),
    )
    assert outputs == [2, 4, 6]
    assert sorted(a_calls) == [(0, 2), (1, 4), (2, 6)]
    assert sorted(b_calls) == [(0, 2), (1, 4), (2, 6)]


def test_uninitialized_worker_sentinel(snapshot) -> None:
    """Calling ``_run_task`` outside a worker raises a clear error."""
    with assert_exception(RuntimeError, snapshot):
        _run_task(0, None)


def test_init_worker_stashes_callables(monkeypatch) -> None:
    """``_init_worker`` stashes the task callables into the module global."""
    from gemseo.core.parallel_execution import callable_parallel_execution as module

    monkeypatch.setattr(
        module, "_worker_task_callables", module._uninitialized_worker_task_callables
    )
    task_callables = _TaskCallables([_double], ())
    _init_worker(task_callables)
    assert module._worker_task_callables is task_callables
    assert _run_task(0, 5) == (10, pickle.dumps([]))


def test_worker_count_mismatch_raises(snapshot) -> None:
    """Out-of-range task index from a worker is surfaced as ``IndexError``."""
    par = CallableParallelExecution(
        [CallableWorker(), CallableWorker()],
        n_processes=2,
        use_threading=True,
        exceptions_to_re_raise=(IndexError,),
    )
    # Three inputs but two workers: the third task uses index 2 → out of range.
    with assert_exception(IndexError, snapshot):
        par.execute([1, 2, 3])


def test_check_method_in_init(monkeypatch, snapshot) -> None:
    """The Windows-only start-method check runs at construction time."""
    from gemseo.util.multiprocessing import process_pool as module

    monkeypatch.setattr(module, "platform_is_windows", True)
    monkeypatch.setattr(
        CallableParallelExecution,
        "multi_processing_start_method",
        CallableParallelExecution.MultiProcessingStartMethod.FORK,
    )
    with assert_exception(ValueError, snapshot):
        CallableParallelExecution([_double])


@pytest.mark.parametrize("use_threading", [False, True])
def test_serial_execution_in_calling_process(use_threading) -> None:
    """With a single process, the tasks run in the calling process and thread.

    A pool with a single worker runs the tasks one after another,
    but still in a child process or thread,
    which is not what asking for a serial execution means.
    """
    parallel_execution = CallableParallelExecution(
        [_get_worker_ids], n_processes=1, use_threading=use_threading
    )
    assert parallel_execution.execute([1, 2, 3]) == [(getpid(), get_native_id())] * 3


def test_parallel_execution_in_workers() -> None:
    """With several threads, the tasks do not run in the calling thread."""
    parallel_execution = CallableParallelExecution(
        [_get_worker_ids], n_processes=2, use_threading=True
    )
    outputs = parallel_execution.execute([1, 2, 3])
    assert all(thread_id != get_native_id() for _, thread_id in outputs)


def test_serial_execution_callbacks_and_preprocessors() -> None:
    """In serial, the callbacks and the preprocessors are called as in parallel."""
    calls: list[tuple[int, float]] = []
    indexes: list[int] = []
    parallel_execution = CallableParallelExecution([_double], n_processes=1)
    outputs = parallel_execution.execute(
        [1, 2, 3],
        exec_callbacks=(lambda index, value: calls.append((index, value)),),
        preprocessors=(indexes.append,),
    )
    assert outputs == [2, 4, 6]
    assert calls == [(0, 2), (1, 4), (2, 6)]
    # With a single worker the index is always ``0``.
    assert indexes == [0, 0, 0]


def test_serial_execution_task_submitted_callback() -> None:
    """In serial, the ``task_submitted_callback`` runs once before the tasks."""
    seen: list[str | float] = []

    def on_submitted() -> None:
        seen.append("submitted")

    def track(x: float) -> float:
        """Double ``x`` and record that the task ran."""
        seen.append(x)
        return 2 * x

    parallel_execution = CallableParallelExecution([track], n_processes=1)
    outputs = parallel_execution.execute([1, 2], task_submitted_callback=on_submitted)
    assert outputs == [2, 4]
    assert seen == ["submitted", 1, 2]


def test_serial_execution_exception_logged(caplog) -> None:
    """In serial, a non-re-raised exception is logged and its output is ``None``."""
    parallel_execution = CallableParallelExecution(
        [function_raising_exception, CallableWorker()], n_processes=1
    )
    assert parallel_execution.execute([1, 1]) == [None, 2]
    assert "This is an Exception" in caplog.text


def test_serial_execution_exception_re_raised(snapshot) -> None:
    """In serial, an exception to be re-raised stops the execution."""
    parallel_execution = CallableParallelExecution(
        [f], n_processes=1, exceptions_to_re_raise=(ValueError,)
    )
    with assert_exception(ValueError, snapshot):
        parallel_execution.execute([array([0.0]), array([1.0])])


def _build_sellar_input_list() -> list[dict]:
    """Return one Sellar input data per discipline, each with a different x_shared."""
    input_list = []
    for index in range(3):
        inputs = get_initial_data()
        inputs[x_shared][0] = index + 1
        input_list.append(inputs)
    return input_list


def test_serial_disc_parallel_execution(enable_discipline_statistics) -> None:
    """In serial, the disciplines are executed in the calling process."""
    disciplines = [Sellar1(), Sellar2(), SellarSystem()]
    input_list = _build_sellar_input_list()
    outputs = DiscParallelExecution(disciplines, n_processes=1).execute(input_list)

    references = [Sellar1(), Sellar2(), SellarSystem()]
    for discipline, reference, inputs, output in zip(
        disciplines, references, input_list, outputs, strict=True
    ):
        reference.execute(inputs)
        for name, value in reference.io.output_data.items():
            assert equal(output[name], value).all()
            assert equal(discipline.io.output_data[name], value).all()

        assert discipline.execution_statistics.n_executions == 1


def test_serial_disc_parallel_execution_one_discipline(
    enable_discipline_statistics,
) -> None:
    """In serial, a single discipline is counted once per input, not twice."""
    discipline = Sellar1()
    input_list = _build_sellar_input_list()
    outputs = DiscParallelExecution([discipline], n_processes=1).execute(input_list)

    reference = Sellar1()
    for inputs, output in zip(input_list, outputs, strict=True):
        reference.execute(inputs)
        assert equal(output[y_1], reference.io.output_data[y_1]).all()

    assert discipline.execution_statistics.n_executions == 3


def _differentiate_wrt_x_shared(disciplines) -> None:
    """Differentiate all the outputs of the disciplines with respect to x_shared.

    Args:
        disciplines: The disciplines to be differentiated.
    """
    for discipline in disciplines:
        discipline.add_differentiated_inputs([x_shared])
        discipline.add_differentiated_outputs(list(discipline.io.output_grammar))


def test_serial_disc_parallel_linearization(enable_discipline_statistics) -> None:
    """In serial, the disciplines are linearized in the calling process."""
    disciplines = [Sellar1(), Sellar2(), SellarSystem()]
    _differentiate_wrt_x_shared(disciplines)
    input_list = _build_sellar_input_list()
    jacobians = DiscParallelLinearization(disciplines, n_processes=1).execute(
        input_list
    )

    references = [Sellar1(), Sellar2(), SellarSystem()]
    _differentiate_wrt_x_shared(references)
    for discipline, reference, inputs, jacobian in zip(
        disciplines, references, input_list, jacobians, strict=True
    ):
        reference_jacobian = reference.linearize(inputs)
        assert reference_jacobian
        for output_name, sub_jacobian in reference_jacobian.items():
            for input_name, derivative in sub_jacobian.items():
                assert (jacobian[output_name][input_name] == derivative).all()
                assert (discipline.jac[output_name][input_name] == derivative).all()

        assert discipline.execution_statistics.n_linearizations == 1


def test_serial_disc_parallel_linearization_one_discipline(
    enable_discipline_statistics,
) -> None:
    """In serial, a single discipline is linearized once per input, not twice."""
    discipline = Sellar1()
    _differentiate_wrt_x_shared([discipline])
    input_list = _build_sellar_input_list()
    jacobians = DiscParallelLinearization([discipline], n_processes=1).execute(
        input_list
    )

    reference = Sellar1()
    _differentiate_wrt_x_shared([reference])
    for inputs, jacobian in zip(input_list, jacobians, strict=True):
        reference_jacobian = reference.linearize(inputs)
        assert reference_jacobian
        for output_name, sub_jacobian in reference_jacobian.items():
            for input_name, derivative in sub_jacobian.items():
                assert (jacobian[output_name][input_name] == derivative).all()

    # The discipline was linearized in the calling process,
    # so it holds the Jacobian of the last input data.
    for output_name, sub_jacobian in reference.jac.items():
        for input_name, derivative in sub_jacobian.items():
            assert (discipline.jac[output_name][input_name] == derivative).all()

    assert discipline.execution_statistics.n_executions == 3
    assert discipline.execution_statistics.n_linearizations == 3


class Recorder(BaseWorkerStateOwner):
    """A callable recording its inputs, whose records are synchronized."""

    def __init__(self) -> None:
        self.records: list[int] = []
        self.n_exports = 0
        register_worker_state_owner(self)

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        register_worker_state_owner(self)

    def __call__(self, task: tuple[int, float]) -> int:
        """Wait, record the value and return the process id.

        A negative value is recorded then raises an exception.
        """
        value, delay = task
        sleep(delay)
        self.records.append(value)
        if value < 0:
            msg = "Negative value."
            raise ValueError(msg)
        return getpid()

    def mark_worker_state(self) -> int:
        return len(self.records)

    def export_worker_state(self, mark: int) -> list[int] | None:
        delta = self.records[mark:]
        del self.records[mark:]
        self.n_exports += 1
        return delta or None

    def import_worker_state(self, state: list[int]) -> None:
        self.records.extend(state)


@pytest.fixture(
    params=[
        CallableParallelExecution.MultiProcessingStartMethod.SPAWN,
        *(
            ()
            if platform_is_windows
            else (CallableParallelExecution.MultiProcessingStartMethod.FORK,)
        ),
    ]
)
def start_method_fixture(request, monkeypatch):
    """Set the multiprocessing start method of the parallel execution."""
    monkeypatch.setattr(
        CallableParallelExecution, "multi_processing_start_method", request.param
    )
    return request.param


def test_worker_state_in_task_order(start_method_fixture) -> None:
    """The records of all the tasks are imported in task order, not finish order."""
    recorder = Recorder()
    parallel_execution = CallableParallelExecution([recorder], n_processes=2)
    delays = [0.4, 0.3, 0.2, 0.0]
    pids = parallel_execution.execute(list(enumerate(delays)))
    assert recorder.records == [0, 1, 2, 3]
    assert getpid() not in pids


def test_worker_state_not_accumulated(start_method_fixture) -> None:
    """A worker handling several tasks does not send the same records again."""
    recorder = Recorder()
    parallel_execution = CallableParallelExecution([recorder], n_processes=2)
    n_tasks = 8
    pids = parallel_execution.execute([(i, 0.01) for i in range(n_tasks)])
    assert len(set(pids)) <= 2 < n_tasks
    assert recorder.records == list(range(n_tasks))


def test_worker_state_before_pool_not_duplicated(start_method_fixture) -> None:
    """The records created before the pool starts are not duplicated."""
    recorder = Recorder()
    recorder.records.append(-10)
    parallel_execution = CallableParallelExecution([recorder], n_processes=2)
    parallel_execution.execute([(i, 0.0) for i in range(4)])
    assert recorder.records == [-10, 0, 1, 2, 3]


def test_worker_state_failed_task(start_method_fixture, caplog) -> None:
    """The state of a failed task is discarded and the other ones are imported."""
    recorder = Recorder()
    parallel_execution = CallableParallelExecution([recorder], n_processes=2)
    pids = parallel_execution.execute([(1, 0.0), (-1, 0.0), (2, 0.0)])
    assert pids[1] is None
    assert recorder.records == [1, 2]
    assert (
        _execution_logger,
        logging.ERROR,
        "Failed to execute task indexed 1",
    ) in caplog.record_tuples


def test_worker_state_failed_task_re_raised(snapshot) -> None:
    """The states received before an exception to re-raise are still imported."""
    recorder = Recorder()
    parallel_execution = CallableParallelExecution(
        [recorder], n_processes=2, exceptions_to_re_raise=(ValueError,)
    )
    with assert_exception(ValueError, snapshot):
        parallel_execution.execute([(1, 0.0), (-1, 1.0)])
    assert recorder.records == [1]


def _fail_to_unpickle() -> None:
    msg = "Cannot be unpickled."
    raise RuntimeError(msg)


class _Unloadable:
    """An object that can be pickled but not unpickled."""

    def __reduce__(self) -> tuple[Any, tuple[()]]:
        return _fail_to_unpickle, ()


class UnloadableRecorder(Recorder):
    """A recorder exporting a state that cannot be unpickled in the main process."""

    def export_worker_state(self, mark: int) -> list[Any] | None:
        super().export_worker_state(mark)
        return [_Unloadable()]


def test_worker_state_unpickling_error(start_method_fixture, caplog) -> None:
    """A state that cannot be unpickled is dropped and all the outputs are kept."""
    recorder = UnloadableRecorder()
    called = []
    parallel_execution = CallableParallelExecution([recorder], n_processes=2)
    pids = parallel_execution.execute(
        [(1, 0.0), (2, 0.0), (3, 0.0)],
        exec_callbacks=[lambda index, output: called.append(index)],
    )
    assert all(pid is not None for pid in pids)
    assert sorted(called) == [0, 1, 2]
    assert recorder.records == []
    assert (
        _execution_logger,
        logging.ERROR,
        "Failed to deserialize the worker states of task indexed 0; they are dropped.",
    ) in caplog.record_tuples


def test_worker_state_import_error_does_not_mask_task_error(
    monkeypatch, caplog, snapshot
) -> None:
    """A failing import does not replace the exception to re-raise."""

    def fail(states):
        list(states)
        msg = "Import failure."
        raise RuntimeError(msg)

    monkeypatch.setattr(
        "gemseo.core.parallel_execution.callable_parallel_execution"
        ".import_worker_states",
        fail,
    )
    recorder = Recorder()
    parallel_execution = CallableParallelExecution(
        [recorder], n_processes=2, exceptions_to_re_raise=(ValueError,)
    )
    with assert_exception(ValueError, snapshot):
        parallel_execution.execute([(1, 0.0), (-1, 1.0)])
    assert (
        _execution_logger,
        logging.ERROR,
        "Failed to import the worker states.",
    ) in caplog.record_tuples


def test_worker_state_import_error_without_task_error(monkeypatch, caplog) -> None:
    """A failing import is logged and the outputs are returned."""

    def fail(states):
        msg = "Import failure."
        raise RuntimeError(msg)

    monkeypatch.setattr(
        "gemseo.core.parallel_execution.callable_parallel_execution"
        ".import_worker_states",
        fail,
    )
    parallel_execution = CallableParallelExecution([Recorder()], n_processes=2)
    outputs = parallel_execution.execute([(1, 0.0), (2, 0.0)])
    assert all(output is not None for output in outputs)
    assert (
        _execution_logger,
        logging.ERROR,
        "Failed to import the worker states.",
    ) in caplog.record_tuples


def test_rollback_worker_states() -> None:
    """The state is rolled back without being exported by an overriding owner."""
    recorder = Recorder()
    recorder.records.append(0)
    marks = mark_worker_states()
    marks["unknown"] = 0
    recorder.records.append(1)
    rollback_worker_states(marks)
    assert recorder.records == [0]
    assert recorder.n_exports == 1  # The default rollback exports and drops.


def test_export_worker_states_unknown_owner() -> None:
    """The marks of unregistered owners and the unchanged owners are left out."""
    recorder = Recorder()
    unchanged_recorder = Recorder()
    marks = mark_worker_states()
    marks["unknown"] = 0
    recorder.records.append(1)
    exported = dict(export_worker_states(marks))
    assert exported[recorder.worker_state_id] == [1]
    assert "unknown" not in exported
    assert unchanged_recorder.worker_state_id not in exported
    assert recorder.records == []


def test_worker_state_not_synchronized_with_threads() -> None:
    """With threads the memory is shared and the synchronization is not used."""
    recorders = [Recorder(), Recorder()]
    parallel_execution = CallableParallelExecution(
        recorders, n_processes=2, use_threading=True
    )
    parallel_execution.execute([(1, 0.0), (2, 0.0)])
    assert [recorder.records for recorder in recorders] == [[1], [2]]
    assert [recorder.n_exports for recorder in recorders] == [0, 0]


def test_worker_state_not_synchronized_in_calling_process() -> None:
    """With one process the tasks run in the calling process, without sync."""
    recorder = Recorder()
    parallel_execution = CallableParallelExecution([recorder], n_processes=1)
    parallel_execution.execute([(1, 0.0), (2, 0.0)])
    assert recorder.records == [1, 2]
    assert recorder.n_exports == 0


def test_register_worker_state_owner_again() -> None:
    """Registering an owner again keeps its identifier."""
    recorder = Recorder()
    worker_state_id = recorder.worker_state_id
    assert _worker_state_owners[worker_state_id] is recorder

    register_worker_state_owner(recorder)
    assert recorder.worker_state_id == worker_state_id


def test_register_worker_state_owner_collision() -> None:
    """The identifier is regenerated when it is used by a different live object."""
    recorder = Recorder()
    worker_state_id = recorder.worker_state_id

    # A copy has the same identifier, which is used by a live object.
    other = deepcopy(recorder)
    assert other.worker_state_id != worker_state_id
    assert _worker_state_owners[other.worker_state_id] is other
    assert _worker_state_owners[worker_state_id] is recorder


def test_register_worker_state_owner_free_identifier() -> None:
    """The identifier is kept when it is free."""
    free = Recorder.__new__(Recorder)
    free._worker_state_id = "free-id"
    register_worker_state_owner(free)
    assert free.worker_state_id == "free-id"
    assert _worker_state_owners["free-id"] is free


def test_enable_pickling_for_workers() -> None:
    """The flag is set in the context only."""
    assert not is_pickling_for_workers()
    with enable_pickling_for_workers():
        assert is_pickling_for_workers()
    assert not is_pickling_for_workers()


def test_enable_pickling_for_workers_exception() -> None:
    """The flag is reset when the context exits through an exception."""

    def fail() -> None:
        with enable_pickling_for_workers():
            msg = "Error"
            raise ValueError(msg)

    with pytest.raises(ValueError):
        fail()

    assert not is_pickling_for_workers()


class LeanRecorder(Recorder):
    """A recorder that does not send its records to the workers."""

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        if is_pickling_for_workers():
            state["records"] = []
        return state

    def __call__(self, task: tuple[int, float]) -> int:
        """Return the number of records known by the process before the task."""
        n_records = len(self.records)
        super().__call__(task)
        return n_records


def test_worker_state_not_sent_to_spawned_workers(monkeypatch) -> None:
    """The records of the calling process are not pickled to start the workers."""
    monkeypatch.setattr(
        CallableParallelExecution,
        "multi_processing_start_method",
        CallableParallelExecution.MultiProcessingStartMethod.SPAWN,
    )
    recorder = LeanRecorder()
    recorder.records.append(-10)
    parallel_execution = CallableParallelExecution([recorder], n_processes=2)
    # Each pool starts workers from the owner that has the records of the previous ones.
    for first_value in (0, 2):
        n_known_records = parallel_execution.execute([
            (first_value, 0.0),
            (first_value + 1, 0.0),
        ])
        assert n_known_records == [0, 0]
    assert recorder.records == [-10, 0, 1, 2, 3]


def test_lean_recorder_keeps_records_in_plain_pickling() -> None:
    """A normal pickling keeps the records."""
    recorder = LeanRecorder()
    recorder.records.append(-10)
    assert pickle.loads(pickle.dumps(recorder)).records == [-10]  # noqa: S301


def test_import_worker_states() -> None:
    """The states are imported in order and the unknown identifiers are ignored."""
    recorder = Recorder()
    import_worker_states([
        (recorder.worker_state_id, [1]),
        ("unknown", [100]),
        (recorder.worker_state_id, [2]),
    ])
    assert recorder.records == [1, 2]


def test_worker_state_id_not_registered(snapshot) -> None:
    """The identifier of an owner that is not registered cannot be read."""
    owner = Recorder.__new__(Recorder)
    with assert_exception(RuntimeError, snapshot):
        owner.worker_state_id  # noqa: B018


def test_worker_state_owner_abstract_methods() -> None:
    """The methods of the base class must be implemented."""

    class Incomplete(BaseWorkerStateOwner):
        pass

    with pytest.raises(TypeError):
        Incomplete()


@pytest.fixture(autouse=True)
def _restore_worker_state_owners():
    """Unregister the owners created by a test, which may fail on export."""
    owners = dict(_worker_state_owners)
    yield
    _worker_state_owners.clear()
    _worker_state_owners.update(owners)


class FailingRecorder(Recorder):
    """A recorder whose rollback, export or import can fail."""

    fail_export = False

    def rollback_worker_state(self, mark: int) -> None:
        msg = "Rollback failure."
        raise RuntimeError(msg)

    def export_worker_state(self, mark: int) -> list[int] | None:
        if self.fail_export:
            msg = "Export failure."
            raise RuntimeError(msg)
        return super().export_worker_state(mark)

    def import_worker_state(self, state: list[int]) -> None:
        msg = "Import failure."
        raise RuntimeError(msg)


def test_run_task_rollback_error_does_not_mask_task_error(
    monkeypatch, caplog, snapshot
) -> None:
    """A failing rollback does not replace the exception of the failed task."""
    recorder = FailingRecorder()
    monkeypatch.setattr(
        "gemseo.core.parallel_execution.callable_parallel_execution"
        "._worker_task_callables",
        lambda task_index, input_: recorder(input_),
    )
    with assert_exception(ValueError, snapshot):
        _run_task(0, (-1, 0.0))
    assert (
        _execution_logger,
        logging.ERROR,
        "Failed to roll back the worker states.",
    ) in caplog.record_tuples


def test_run_task_export_error_rolls_back(monkeypatch, caplog, snapshot) -> None:
    """A failing export is raised after an attempt to roll the owners back."""
    recorder = Recorder()
    recorder.fail_export = False
    failing = FailingRecorder()
    failing.fail_export = True
    monkeypatch.setattr(
        "gemseo.core.parallel_execution.callable_parallel_execution"
        "._worker_task_callables",
        lambda task_index, input_: (recorder(input_), failing(input_)),
    )
    with assert_exception(RuntimeError, snapshot):
        _run_task(0, (1, 0.0))
    assert (
        _execution_logger,
        logging.ERROR,
        "Failed to roll back the worker states.",
    ) in caplog.record_tuples
    # The owner that could be rolled back was not left with the state of the task.
    assert recorder.records == []


def test_run_task_unpicklable_state_keeps_output(monkeypatch, caplog) -> None:
    """A state that cannot be pickled is dropped and the task output is kept."""
    recorder = Recorder()
    monkeypatch.setattr(
        "gemseo.core.parallel_execution.callable_parallel_execution"
        "._worker_task_callables",
        lambda task_index, input_: recorder(input_),
    )
    monkeypatch.setattr(
        recorder, "export_worker_state", lambda mark: [lambda: None], raising=False
    )
    output, states = _run_task(0, (1, 0.0))
    assert output == getpid()
    assert pickle.loads(states) == []  # noqa: S301
    assert (
        _execution_logger,
        logging.ERROR,
        "Failed to serialize the worker states of task indexed 0; they are dropped.",
    ) in caplog.record_tuples


def test_import_worker_states_continues_after_failure(caplog, snapshot) -> None:
    """A failing owner does not prevent the import of the other deltas."""
    failing = FailingRecorder()
    other = Recorder()
    with assert_exception(RuntimeError, snapshot):
        import_worker_states([
            (failing.worker_state_id, [1]),
            (other.worker_state_id, [2]),
            (failing.worker_state_id, [3]),
            (other.worker_state_id, [4]),
        ])
    assert other.records == [2, 4]
    assert (
        _owner_logger,
        logging.ERROR,
        "Failed to import a worker state.",
    ) in caplog.record_tuples
