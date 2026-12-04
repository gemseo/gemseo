<!--
 Copyright 2021 IRT Saint Exupéry, https://www.irt-saintexupery.com

 This work is licensed under the Creative Commons Attribution-ShareAlike 4.0
 International License. To view a copy of this license, visit
 http://creativecommons.org/licenses/by-sa/4.0/ or send a letter to Creative
 Commons, PO Box 1866, Mountain View, CA 94042, USA.
-->

# BiLevel Sub-Scenario History Dataset

## Requirements

Implement a way to export, for one sub-scenario of a `BiLevel` formulation, the entire
history of its optimization iterations across *all* of its executions as a single
[Dataset][gemseo.dataset.dataset.Dataset], with every row tagged by the execution that
produced it, its position within that execution's sub-optimization, and the upper-level
values that were passed into the sub-scenario for that execution — so that a user can
post-process the coupled history of the two levels in one object, instead of manually
zipping `adapter.databases` (or a set of saved HDF5 files) against the upper-level values
that drove them.

Boundaries:

- **In scope**: `MDOScenarioAdapter`/`EvaluationScenarioAdapter` instances used as
  sub-scenarios of a `BiLevel` formulation, for both retention modes already offered by
  `BiLevel_Settings` — `keep_opt_history` (in-memory `databases`) and `save_opt_history`
  (HDF5 files) — used separately or together.
- **Out of scope**: `BiLevel_Settings.disciplines_as_sub_scenario` entries (plain
  `Discipline`s, no `databases`, no optimization history to export). They are guarded
  rather than supported: the `BiLevelScenarioResult` constructor reads the design spaces of
  the real adapters only, `get_sub_scenario_history_dataset` raises a `ValueError` ("The
  sub-scenario at index {index} is a discipline and has no optimization history.") for an
  index pointing at such a discipline, and `get_sub_optimization_result` returns `None` for
  it; any change to what is stored *during* execution (no new fields on
  `Database`); any streaming/incremental access to the dataset while the BiLevel scenario is
  still running (the dataset is built on demand, once the adapter has executed at least
  once).
- **Additive only, with two documented exceptions**: `BiLevel_Settings`,
  `BiLevelScenarioResult`'s existing public methods (`get_top_optimization_result`,
  `get_sub_optimization_result`) and `EvaluationScenarioAdapter`'s
  `databases`/`keep_databases`/`save_databases` semantics keep their meaning, and
  `Dataset.concatenate` is a new, generic addition with no interaction with any existing
  `Dataset` method. The two exceptions, both user-visible and both changelogged: the
  `BiLevel` database file prefix now carries the sub-scenario index (Operations §2), and
  `get_sub_optimization_result` raises `ValueError` for a negative index instead of
  returning `None` (Operations §4). The HDF5 file written under `save_databases=True` still
  holds only the database, as before. One behavioral fix is also changelogged:
  `get_sub_optimization_result` returns the execution that produced the system-level
  outputs at the optimum, paired with each system-level iteration when that iteration is
  stored (Operations §2), instead of always pairing executions and system-level
  evaluations positionally; it returns `None` only when no history was retained in the
  main process, or when the adapter cache can hold several entries (neither `None` nor a
  `SimpleCache`), as the matching execution cannot be identified then (Operations §4). A
  second one: this result is also built when only `save_opt_history` is enabled. A third
  one: `BiLevelScenarioResult` no longer raises `AttributeError` when the `BiLevel`
  formulation uses `disciplines_as_sub_scenario`.

## Entities

```mermaid
classDiagram
direction TB

class BiLevel {
    +scenario_adapters list~MDOScenarioAdapter~
    +problem OptimizationProblem
    +sub_scenario_execution_indices list~dict~HashableNdarray, int~~
    +pre_execute()
    #_record_sub_scenario_executions(x_vect)
}

class BiLevelScenarioResult {
    -__scenario_adapters list~MDOScenarioAdapter~
    -__n_scenario_adapters int
    +executions_group ClassVar~str~ = "executions"
    +upper_level_designs_group ClassVar~str~ = "upper_level_designs"
    +get_top_optimization_result() OptimizationResult
    +get_sub_optimization_result(index) OptimizationResult
    +get_sub_scenario_history_dataset(index) Dataset
    -__check_index(index)
    -__use_database(sub_problem, database)$
    -__get_database(scenario_adapter, execution_index, name)$ Database
}

class EvaluationScenarioAdapter {
    +databases list~Database~
    +database_file_paths list~Path~
    +database_file_mtimes list~int~
    +input_data_history list~dict~
    +n_local_executions int = 0
    +last_local_execution_index Optional~int~ = None
    +keep_databases bool
    +save_databases bool
    -__execution_recorder ExecutionRecorder
    -__setstate__(state)
}

class ExecutionRecorder {
    +input_data_history list~dict~
    +databases list~Database~
    +database_file_paths list~Path~
    +database_file_mtimes list~int~
    +n_local_executions int = 0
    +last_local_execution_index Optional~int~ = None
    +record_execution(input_data, database, file_path)
    +mark_worker_state() _ExecutionMark
    +export_worker_state(mark) _ExecutionRecords
    +rollback_worker_state(mark)
    +import_worker_state(state)
    -__getstate__() dict
    -__setstate__(state)
}

class _ExecutionRecords {
    +input_data_history list~dict~
    +databases list~Database~
    +database_file_paths list~Path~
    +database_file_mtimes list~int~
}

class _ExecutionMark {
    +n_input_data int
    +n_databases int
    +n_database_file_paths int
    +n_database_file_mtimes int
    +n_local_executions int
    +last_local_execution_index Optional~int~
}

class BaseWorkerStateOwner {
    <<abstract>>
    +worker_state_id str
    +mark_worker_state() Any
    +export_worker_state(mark) Any
    +rollback_worker_state(mark)
    +import_worker_state(state)
}

class CallableParallelExecution {
    +execute(inputs, ...) list
}

class Database {
    +to_dataset(...) Dataset
    +to_hdf(path)
    +from_hdf(path, log)$ Database
}

class OptimizationProblem {
    +database Database
    +design_space DesignSpace
    +to_dataset(categorize, opt_naming, ...) OptimizationDataset
}

class Dataset {
    +add_group(group_name, data, variable_names, variable_name_to_n_components)
    +concatenate(datasets, name)$ Self
}

class OptimizationDataset {
    +design_group ClassVar~str~ = "designs"
    +objective_group ClassVar~str~ = "objectives"
}

OptimizationDataset --|> Dataset
ExecutionRecorder --|> BaseWorkerStateOwner
EvaluationScenarioAdapter "1" *-- "1" ExecutionRecorder : __execution_recorder
BiLevel "1" *-- "1..*" EvaluationScenarioAdapter : scenario_adapters
BiLevel "1" --> "1" OptimizationProblem : problem (system level)
BiLevel ..> EvaluationScenarioAdapter : new-iteration listener reads n_local_executions and last_local_execution_index
BiLevelScenarioResult --> BiLevel : built from formulation, reads sub_scenario_execution_indices
EvaluationScenarioAdapter "1" o-- "0..*" Database : databases (one per execution)
EvaluationScenarioAdapter "1" o-- "0..*" OptimizationProblem : sub-scenario problem
ExecutionRecorder ..> _ExecutionRecords : exports and imports
ExecutionRecorder ..> _ExecutionMark : marks and rolls back to
CallableParallelExecution ..> BaseWorkerStateOwner : marks, exports, rolls back and imports the states of the registered owners
Database --> Dataset : to_dataset builds
OptimizationProblem --> OptimizationDataset : to_dataset builds one per execution
BiLevelScenarioResult ..> Dataset : get_sub_scenario_history_dataset builds
BiLevelScenarioResult ..> EvaluationScenarioAdapter : reads databases + input_data_history
BiLevelScenarioResult ..> Database : from_hdf reads saved histories
```

Conservative notes on this model:

- **No new domain class.** Each execution's dataset is exactly the shape an
  `OptimizationDataset` already produces (`designs`/`objectives`/… groups from
  `Database.to_dataset`/`OptimizationProblem.to_dataset`); the two new groups
  (`upper_level_designs`, `executions`) are added to the *concatenated* dataset through the
  existing, generic `Dataset.add_group`. No `HistoryRecord`, no `IterationMetadata` wrapper
  class is introduced.
- **The returned dataset is a plain `Dataset`, not an `OptimizationDataset`.** It stacks
  several independent optimization histories, so it is not itself an optimization history
  and carries no optimization metadata; its docstring states that it is not meant to be
  passed to [execute_post][gemseo.execute_post]. The per-execution datasets it is built from
  *are* `OptimizationDataset`s; `Dataset.concatenate` downgrades them deliberately, by virtue
  of being called on `Dataset`.
- **Three new stored fields on the adapter**, all appended in `_post_run` and aligned by
  construction: `database_file_paths` (written under `save_databases`),
  `database_file_mtimes` (written under `save_databases`, right after `to_hdf`, aligned
  with `database_file_paths`, and used to detect a file overwritten afterwards) and
  `input_data_history` (written under `keep_databases or save_databases`). None changes
  what `keep_databases`/`save_databases` mean. `database_file_paths` makes the on-disk case
  as order-reliable as the in-memory case, closing the UUID-naming ordering risk flagged in
  the analysis without requiring any particular `NameGenerator.Naming` mode;
  `input_data_history` is what makes the upper-level labelling possible at all, without the
  adapter needing any reference to the system-level problem. Two counters complete them,
  `n_local_executions` and `last_local_execution_index`, described in the next note.
- **Two counters of the local executions.** `n_local_executions` and
  `last_local_execution_index` are updated in `_post_run`, in the same branch as
  `input_data_history`, and count only the executions made in the current process: the
  records imported from worker processes extend the four lists but never the counters. The
  pairing of `BiLevel` uses them instead of the lengths of the lists, so an imported record
  is never paired with a system-level iteration. The rollback of the worker state
  (`rollback_worker_state`) restores them from the mark, and a pickling for workers resets
  them to 0 and `None` (see the next note).
- **The worker-state synchronization is a generic abstract base class, not a BiLevel
  feature, and the adapter holds an owner instead of being one.**
  `BaseWorkerStateOwner` (new module
  `gemseo/core/parallel_execution/base_worker_state_owner.py`) is an abstract base class (`ABC`:
  `mark_worker_state`, `export_worker_state` and `import_worker_state` are abstract,
  `rollback_worker_state` has a default) for objects whose state, mutated in a worker process
  of a process pool, must be reported to the calling process. Its first owner is the
  `ExecutionRecorder` (new protected module `gemseo/scenario/adapter/_execution_recorder.py`),
  which owns the records of the executions of an adapter: `EvaluationScenarioAdapter` no
  longer derives from `BaseWorkerStateOwner` (composition over a mixin), it creates one
  recorder in `__execution_recorder` and exposes its attributes through read-only
  properties (`databases`, `database_file_paths`, `database_file_mtimes`,
  `input_data_history`, `n_local_executions`, `last_local_execution_index`). The recorder
  provides `record_execution`, the four worker-state methods, `__getstate__` and
  `__setstate__` (which registers it again after unpickling), so that the adapter has none of
  them. The executor (`CallableParallelExecution`) knows the owners only through a
  private registry, never the adapter class. `_ExecutionRecords` is the private, picklable
  delta of the recorder (it lives in the same module as the recorder): the four lists over the executions made since a mark, the databases
  being listener-free. `_ExecutionMark` is the private, frozen mark: one length per list, as
  the lists can be misaligned when `keep_databases`/`save_databases` change between runs,
  plus the two counters. An owner can also skip, when it is pickled to start workers, the
  state that its copy does not need: the executor wraps the submission in the context manager
  `enable_pickling_for_workers()` and the owner reads `is_pickling_for_workers()` in
  `__getstate__`. The recorder then sends empty lists and zeroed counters, since a worker only
  reports the delta of its tasks; otherwise, with a pool created at each iteration (a
  system-level DOE of a `BiLevel`), the pickling would grow quadratically with the number of
  iterations. A plain `pickle.dumps(adapter)` keeps the records. An adapter pickled before the
  extraction of the recorder stores the records as plain attributes: its `__setstate__`
  builds a recorder from them (the missing ones defaulting to empty lists, 0 and `None`).
- **`Dataset.concatenate` is formulation-agnostic** and lives beside `Dataset`, not beside
  `BiLevel`: it knows nothing about system/sub-scenario levels, only about stacking rows of
  datasets that share the same columns. `BiLevelScenarioResult.get_sub_scenario_history_dataset`
  is the only place that knows about the outer/inner linkage.
- **`get_sub_scenario_history_dataset` reuses the existing swap-database idiom** already
  present in `BiLevelScenarioResult.__init__` (`sub_problem.database = scenario_adapter.databases[execution_index]`
  / `finally: sub_problem.database = database`), generalized from the single optimum
  execution to every retained execution, in memory or reloaded from disk with
  `Database.from_hdf`.
- **The formulation pairs the executions with the system-level iterations.** A
  new-iteration listener of the system-level database, added by `BiLevel`, records for
  each adapter the index of its last execution made in the main process in
  `input_data_history` when an iteration is stored, in the public
  `BiLevel.sub_scenario_execution_indices`. The constructor looks up `x_opt` there, instead
  of indexing `databases` with the system-level optimum index or guessing the pairing from
  the recorded inputs after the run. The executions imported from worker processes are never
  paired, so `get_sub_optimization_result` stays `None` after a parallel run.

## Approach

1. **Track file order at the source, not by parsing file names**
    - `NameGenerator.Naming.UUID` (the naming to use for multiprocess-safe parallel
    sub-scenarios) produces names with no numeric order, and even `NUMBERED` names are plain integers
    (`"1"`, `"2"`, …, unpadded — confirmed in `BaseNameGenerator._generate_name`), so a
    lexicographic glob-sort is wrong past 9 files. Reconstructing order from disk after the
    fact is therefore unreliable under either naming mode. With worker processes, the row
    order of the history follows the order of the tasks (the samples of the system-level
    DOE), because the parent imports the records of the tasks in task-index order (Approach
    §9), not the order in which the files were written nor their UUID names.
    - Instead, add `EvaluationScenarioAdapter.database_file_paths: list[Path]`, appended in
    `_post_run` in the same place and under the same condition (`save_databases`) as the
    existing `to_hdf` call, so its order is simply the order in which the adapter executed —
    correct for every `naming` mode, with no parsing. With worker processes, the list is
    extended by the parent after the parallel execution, in task order.
    - This is the same trick already used for `databases` (`keep_databases`): the adapter
    itself is the source of truth for order, not the filesystem.
    - The path is `.resolve()`d before being used and stored, because the directory manager
    changes the current directory during execution: a relative path recorded under one
    working directory would not be readable later from another.

2. **Reuse `to_dataset`, add only the concatenation layer**
    - `Database.to_dataset()` / `OptimizationProblem.to_dataset()` already build exactly the
    `designs`/`objectives`/`equality_constraints`/`inequality_constraints`/`observables`
    groups the requirement's example shows, for one database. The new work is limited to:
    (a) building one such dataset per retained execution, (b) stacking them, (c) decorating
    the stacked dataset with its `executions` and `upper_level_designs` groups.
    - Decorate **after** concatenating, not before: the two new groups are added once, to the
    whole stacked dataset, from per-execution row counts (`[len(d) for d in datasets]`).
    Decorating each per-execution dataset first would call `add_group` N times for the same
    two groups and force the row-block bookkeeping into the loop.
    - `Dataset.concatenate(datasets, name="")` is added as a small, generic classmethod: it
    validates that every dataset shares the same columns (`MultiIndex`), then delegates to
    `pandas.concat(datasets, ignore_index=True)` and re-wraps the result as `cls(...)`.
    The explicit re-wrap is what makes the receiving class win — `Dataset.concatenate(...)`
    returns a `Dataset` and `OptimizationDataset.concatenate(...)` an `OptimizationDataset`,
    whatever the classes of the inputs — rather than leaving the result class to whatever
    `pandas.concat` infers from the first frame. This is precisely how the history dataset
    becomes a plain `Dataset` while being built from `OptimizationDataset` pieces.
    - `misc` is reset to `{}` on the result: merging the miscellaneous information of several
    datasets is not well defined.
    - Mismatched columns (e.g. concatenating datasets from two different sub-scenarios, whose
    variables differ) is a programming error, not a case to silently pad with `NaN`: raise
    `ValueError` from `concatenate` when the datasets' columns are not all equal.

    **Indexing convention**: both `execution` and `sub_iteration` are 1-indexed, matching
    `Database`'s own 1-based iteration numbering (`Database.get_x_vect(iteration)`,
    `Database.__get_index`) so the two counters share one convention instead of mixing a
    0-based and a 1-based axis in the same dataset.

3. **Label each execution from the adapter's own recorded inputs, not from the system-level
   design history**
    - The first version of this design read the label from
    `main_problem.database.get_x_vect_history()[i]`, assuming `adapter.databases[i]` is the
    sub-scenario run of the `i`-th system-level evaluation. That assumption is false: an
    adapter can be executed a different number of times than the system-level problem is
    evaluated — it is skipped when its inputs are unchanged (cache hit), and MDA/warm-start
    paths can execute it more than once per system-level point. The indices then silently
    slide, mislabelling every row after the first divergence.
    - The shared design vector is also the wrong *content*: what actually drove a
    sub-optimization is the full adapter input vector, which includes the couplings computed
    by MDA1, not only the shared design variables of the system-level design space.
    - Therefore record, on the adapter itself, `input_data_history: list[dict[str, Any]]` —
    a deep copy of `self.io.get_merged_data()` restricted to `self._input_names`, appended in
    `_post_run` under `keep_databases or save_databases`. It is aligned with `databases` and
    `database_file_paths` **by construction**, because they are appended in the same
    branch of the same method, so no index reconciliation is ever needed.
    - The adapter is the only object that can know these values without reaching outside
    itself; recording them there also keeps the mechanism reusable by any future
    adapter-based, non-BiLevel nested-scenario setup.

4. **Keep the BiLevel-specific assembly in `BiLevelScenarioResult`, not in the adapter**
    - The adapter records raw material (`databases`, `database_file_paths`,
    `database_file_mtimes`, `input_data_history`) but builds no dataset: it stays a discipline, unaware of datasets
    and of BiLevel.
    - `BiLevelScenarioResult` already receives `formulation.scenario_adapters` in its
    constructor and already swaps `sub_problem.database` in and out to reconstruct a single
    execution's result; `get_sub_scenario_history_dataset(index)` generalizes
    exactly that pattern to every retained execution, concatenates, then adds the two extra
    groups.
    - It no longer needs the system-level problem at all, so the `__main_problem` attribute
    introduced by the first version is removed.

5. **In-memory takes precedence; on-disk is the fallback for the same call**
    - `get_sub_scenario_history_dataset(index)` uses `scenario_adapter.databases` when
    non-empty (no disk I/O, no HDF5 round-trip cost); otherwise it falls back to
    `scenario_adapter.database_file_paths`, reading each file through
    `Database.from_hdf(path, log=False)` and swapping it into the live sub-problem, exactly
    as the in-memory branch does. The files hold only the database: the live sub-problem
    already carries the objective, constraint and design-space metadata `to_dataset` needs,
    so exporting the whole problem would only make the files larger (54% on a Sobieski
    BiLevel), the export slower (65%) and log an INFO line per execution outside
    `sub_scenarios_log_level`.
    - If neither is populated, two cases are told apart. When `keep_databases` or
    `save_databases` is on, the sub-scenario was not executed or its executions were not
    recorded in the main process, e.g. when they are submitted to a job scheduler: the
    `ValueError` says so ("No sub-scenario history is available; the sub-scenario was not
    executed or its executions were not recorded in the main process, e.g. when they are
    submitted to a job scheduler."). Executions made in worker
    processes no longer fall in this case, as their records are sent back (Approach §9).
    Otherwise the `ValueError` explains that `keep_opt_history` or `save_opt_history` must be
    enabled on the `BiLevel` formulation.
    - Both branches produce the same shape of dataset, so callers never need to know which
    retention mode produced it.
    - **Guard against an overwritten file.** Two runs in the same directory with the same
    sub-scenario name and index write the same file names (the per-adapter `NameGenerator`
    counter restarts and `to_hdf` uses the mode "w"), so a stored path can later point to
    the file of another run. The adapter therefore stores `path.stat().st_mtime_ns` in
    `database_file_mtimes` after `to_hdf`, and `__get_database` compares it with the current
    modification time before reading the file and raises a `ValueError` rather than
    silently returning the history of another run. The `zip(strict=True)` cannot detect
    this, as the lengths match. The file names are unchanged.
    - **Missing file.** A file of `database_file_paths` can also have been deleted. Then
    `__get_database` returns `None` after logging a warning ("The HDF5 file %s does not exist
    anymore; its optimization history is no longer available."), instead of failing: the
    constructor skips the sub-result of that adapter (`get_sub_optimization_result` returns
    `None`, the top-level result stays available), whereas `get_sub_scenario_history_dataset`,
    which needs every execution, raises a `ValueError` ("The HDF5 file of the execution {n}
    of the sub-scenario no longer exists; its optimization history is no longer
    available.", `n` being 1-indexed like the `execution` column). The overwrite detection
    relies on the timestamp resolution of the filesystem and misses an overwrite made within
    it; the docstrings say so and advise one export directory per run.

6. **`upper_level_designs` layout: sorted, per-component, numeric-only**
    - The variable names come from `sorted(input_data_history[0])`. Sorting is required:
    the order of the adapter's input names is not deterministic, and an unsorted layout would
    make the column order of the returned dataset vary between runs.
    - Sizes come from the recorded values themselves (`input_data_history[0][name].size`),
    and each execution's row block is built by `numpy.tile`-ing that execution's concatenated
    input vector over its number of sub-iterations. This keeps the same per-component column
    layout already used for `designs`/`objectives`, so a vector-valued input is not silently
    flattened into one column.
    - The values become dataset columns, so they must be numeric: a non-`ndarray` input value
    (e.g. a string input of the sub-scenario's disciplines) raises `ValueError` naming the
    variable and its type. `ValueError` rather than `TypeError` — with `# noqa: TRY004` and a
    comment saying so — for consistency with every other error raised by this method.
    - An adapter may have no input at all (a sub-scenario using no shared design variable
    and no coupling). `variable_names` is then empty and the `upper_level_designs` group is
    not added, instead of failing on `concatenate([])`.

7. **Record the pairing of executions and system-level iterations as it happens**
    - Pairing `databases[i_opt]` with the system-level optimum index is only right when the
    adapter was executed exactly once per evaluation of the system-level problem. A cache
    hit skips an execution; the Gauss-Seidel loop of `BiLevelBCD` runs each adapter several
    times per evaluation, with the same system-level design values and different couplings;
    a system-level optimizer with finite differences runs it at perturbed points. Guessing
    the pairing after the run, by counts or by matching the recorded inputs, fails in each
    of these setups, so it is recorded instead.
    - `BiLevel` adds a new-iteration listener to the system-level database. The database
    notifies it once per iteration, when the first outputs of a new input value are
    stored, i.e. right after the chain that computed them ran. At that moment the last
    execution of each adapter is the one that produced these outputs: the converged iterate
    of a `BiLevelBCD` loop, or, after a cache hit, the execution the cache returned. The
    listener stores `adapter.last_local_execution_index` under the system-level input
    value, for each adapter that recorded an execution in the main process since the start
    of the run, i.e. whose `n_local_executions` is greater than its value recorded by
    `BiLevel.pre_execute`. Only the executions made in the current process are counted:
    the records imported from worker processes are appended to the history after the
    parallel execution and are never paired (Approach §9).
    - The execution at the optimum is then the one stored under `x_opt`. A system-level
    point that fails after the adapter ran stores no outputs and so records nothing. One
    rule covers cache hits, `BiLevelBCD` loops, finite differences and sub-scenarios
    without any system-level design variable as input.
    - The "last execution" rule holds only when a cache hit returns the latest execution,
    i.e. with a `SimpleCache` (or no cache). A cache holding several entries
    (`MEMORY_FULL`, HDF5 cache) can serve an older execution without running `_post_run`,
    so the last execution is then not the one that produced the outputs. The listener skips
    the pairing for such an adapter, checking the cache at record time because it can be
    changed after the formulation is built, and `get_sub_optimization_result` returns `None`
    instead of a wrong result. Matching the current inputs against the recorded ones was
    rejected: the `BiLevelBCD` couplings differ by about 1e-13 at listener time.

8. **Tell the adapters from the disciplines treated as sub-scenarios**
    - `formulation.scenario_adapters` is the list of the real adapters followed by the
    `disciplines_as_sub_scenario`. The number of real adapters is
    `len(formulation.sub_scenario_execution_indices)`, which has one mapping per real
    adapter only.
    - `BiLevelScenarioResult` stores it as `__n_scenario_adapters` and reads the design
    spaces of `scenario_adapters[: self.__n_scenario_adapters]` only.
    `__n_sub_problems` keeps the total, so the index checks are unchanged and
    `get_sub_optimization_result` still answers `None` for a discipline.

9. **Synchronize the histories of the worker processes at the executor level**
    - Problem: with worker processes (a system-level DOE with `n_processes > 1`, or
    `BiLevel_Settings(parallel_scenarios=True, multithread_scenarios=False)`), each worker
    holds its own copy of the adapter and fills the four lists of the copy, which dies with
    the pool: the main-process adapter stays empty and the history is lost.
    - Decision: synchronize in `CallableParallelExecution`, through a generic protocol
    (Norms §9). Each pool task takes a mark of every registered `BaseWorkerStateOwner` (for
    the adapter, its `ExecutionRecorder`), runs,
    exports the delta of state since the mark (rolling the worker copy back so that a pool
    worker handling several tasks does not accumulate state) and returns
    `(output, states)`. After all the tasks, even when a task re-raises, the parent imports
    the deltas in task-index order. For the adapter, the delta is an `_ExecutionRecords`
    holding the four lists since the mark, the databases being listener-free copies; the
    parent appends them to its own lists.
    - Row order: the parent imports in task-index order, not in completion order, so the
    order of the rows follows the order of the tasks (the samples of the system-level DOE)
    and equals the one of the serial run. It is read from the in-memory lists, never from
    file names or UUIDs.
    - Counters: `n_local_executions` and `last_local_execution_index` count only the
    executions made in the current process, so the pairing (§7) never uses an imported
    record and `get_sub_optimization_result` stays `None` after a parallel run, as the
    pairing of a sample with its execution is only available in the main process. The mark
    carries the counters and one length per list, so the rollback of a worker copy restores
    them and cuts each list at its own length.
    - Failures: a task that fails (or whose export fails) is rolled back without exporting,
    through `rollback_worker_states`, so it adds no history, unlike a serial run; a failure
    of the rollback is logged and never replaces the original error. The states are returned
    pickled; states that cannot be pickled are dropped with an error log so that the output
    of a successful task is kept, and states that cannot be unpickled by the parent are
    dropped with an error log. A failure of the import in the parent is logged
    ("Failed to import the worker states.") and neither replaces an exception in flight nor
    discards the outputs.
    - Lean pickling: under `spawn` and `forkserver` the first submission starts the workers
    and pickles the task callables, hence the adapter. The executor wraps it in
    `enable_pickling_for_workers()` and `ExecutionRecorder.__getstate__` then drops
    the four lists and resets the counters, as a worker only reports the delta since its
    mark. Without it, with a pool created at each system-level iteration, the cost of the
    pickling would be quadratic in the number of iterations.
    - Duplicate files: `ExecutionRecorder.import_worker_state` refuses records whose HDF5 file was already
    written by a record of the adapter or twice in the same delta, and raises a `ValueError`
    before importing anything. This is what happens with the `NUMBERED` naming under `spawn`
    or `forkserver`, where each worker numbers its files from 1. The executor only logs the
    failure of the import ("Failed to import the worker states."), so the outputs are
    returned and the records are not imported.
    - Alternatives rejected: (a) a hook specific to the DOE algorithm, which would not
    cover `parallel_scenarios=True` and would couple the DOE to the adapter; (b) a
    `multiprocessing.Manager` side channel (shared lists), which adds a server process,
    proxies every `append` and pickles the databases on each call; (c) disk only (read
    back the HDF5 files), which loses `keep_opt_history`, the labels `input_data_history`
    and the order, since UUID file names carry none.
    - Cost: with `keep_opt_history=True` (the default), the databases of every task are
    pickled and sent to the main process, which costs memory and inter-process
    communication, as in a serial run. For a large parallel DOE, use
    `keep_opt_history=False` with `save_opt_history=True` and `naming="UUID"`: only the
    input data and the file paths are sent back.
    - Remaining limitations: executions submitted to a job scheduler are still not recorded
    in the main process; `MultiStart` and `MNBI`-based sub-scenarios are not supported by
    this synchronization; the pairing is not available in parallel; a task that fails in a
    worker adds no history, unlike a serial run; with the `NUMBERED` naming, workers started
    with `spawn` or `forkserver` (not `fork`) number their files from 1 and write the same
    files: the import detects it, refuses the records and the executor logs the error (use
    `UUID`).

## Structure

### Inheritance Relationships

One new abstract base class and one new inheritance edge: `ExecutionRecorder` inherits
`BaseWorkerStateOwner` (`class ExecutionRecorder(BaseWorkerStateOwner)`), an `ABC` defined
in the new module `gemseo/core/parallel_execution/base_worker_state_owner.py`.
`EvaluationScenarioAdapter` keeps its bases (`ProcessDiscipline`) and holds the recorder by
composition. `_ExecutionRecords` is a private `@dataclass` and `_ExecutionMark` a private
frozen `@dataclass`, both without base class, defined with the recorder in the protected
module `gemseo/scenario/adapter/_execution_recorder.py`. `OptimizationDataset`
(already a `Dataset` subclass) is the type of each per-execution dataset, while the
concatenated result is a plain `Dataset`; `Dataset` itself is extended with one new
classmethod.

### Dependencies

1. `EvaluationScenarioAdapter._post_run` calls `self.io.get_merged_data()` and appends to
   `self.input_data_history`, then `Path(...).resolve()`/`database.to_hdf(path)`,
   `self.database_file_paths.append(path)` and
   `self.database_file_mtimes.append(path.stat().st_mtime_ns)`.
2. `BiLevelScenarioResult.get_sub_scenario_history_dataset` first rejects an index
   pointing at a discipline (before any history lookup), then calls `__get_database` for
   each execution index of `input_data_history`
   (`self.__scenario_adapters[index].databases[execution_index]`, else
   `Database.from_hdf(database_file_paths[execution_index], name=..., log=False)` after
   comparing `path.stat().st_mtime_ns` with `database_file_mtimes[execution_index]`), then
   `__use_database` around each `sub_problem.to_dataset(opt_naming=True)`,
   `Dataset.concatenate`, then `Dataset.add_group` twice (for `executions` and
   `upper_level_designs`) on the concatenated dataset, reading the labels from
   `scenario_adapter.input_data_history`. It does **not** touch the system-level problem.
3. `BiLevelScenarioResult.__init__` reads the design spaces of
   `scenario_adapters[: self.__n_scenario_adapters]` only, converts `main_problem.solution.x_opt` with
   `Database.get_hashable_ndarray` and looks it up in each mapping of
   `formulation.sub_scenario_execution_indices` to find the execution at the system-level
   optimum (see Operations §4); the constructor then gets the corresponding database with
   `__get_database` and swaps it in using `__use_database`.
4. `Dataset.concatenate` calls `pandas.concat`, validates `Dataset.columns` equality across
   its inputs and re-wraps the result as `cls(...)`; it depends on nothing BiLevel-specific.
5. `BiLevel._create_scenario_adapters` (`src/gemseo/formulation/bilevel.py`) builds the
   adapters with `database_file_prefix=f"{scenario.name}_{index}"`, and
   `BiLevel._create_multidisciplinary_process` registers
   `_record_sub_scenario_executions` with `self.problem.database.add_new_iter_listener`;
   the listener reads `adapter.input_data_history`, checks
   `adapter.cache is None or isinstance(adapter.cache, SimpleCache)` (`SimpleCache` is
   imported at runtime from `gemseo.core.cache.simple`) and calls
   `Database.get_hashable_ndarray(x_vect, copy=True)` (see Operations §2). It reads
   `adapter.n_local_executions` and `adapter.last_local_execution_index`, not the lengths of
   the lists, and compares the former with the values stored by `BiLevel.pre_execute`
   at the start of the run.
6. `ExecutionRecorder` (`_execution_recorder.py`) depends on `base_worker_state_owner.py`
   (`BaseWorkerStateOwner`, `is_pickling_for_workers`, `register_worker_state_owner`),
   registers itself in its constructor and in `__setstate__`, and implements
   `record_execution`, `mark_worker_state`, `export_worker_state`, `rollback_worker_state`,
   `import_worker_state` and `__getstate__` over its four lists, its two counters and the
   `_ExecutionRecords` and `_ExecutionMark` dataclasses. `EvaluationScenarioAdapter`
   (`evaluation.py`) depends on `_execution_recorder.py` (`ExecutionRecorder`) only: it
   creates the recorder, calls `record_execution` in `_post_run` and reads the recorder
   through properties; it does not import `base_worker_state_owner.py`.
7. `_run_task` and `CallableParallelExecution.execute`
   (`src/gemseo/core/parallel_execution/callable_parallel_execution.py`) depend on
   `base_worker_state_owner.py` (`enable_pickling_for_workers`, `mark_worker_states`,
   `export_worker_states`, `rollback_worker_states`, `import_worker_states`) and know the
   owners only through its private registry (`_worker_state_owners`), never the adapter
   class. `base_worker_state_owner.py` itself imports nothing from gemseo.
8. `BiLevelScenarioResult` (`bilevel_scenario_result.py`) uses the module `logger` (a
   warning for a missing HDF5 file) and `dataclasses.replace` (to set the `n_obj_call` of a
   sub-result, Operations §4).

### Layered Architecture

1. **Adapter layer** (`src/gemseo/scenario/adapter/evaluation.py`): owns retention
   (`databases`, now also `database_file_paths`, `database_file_mtimes` and
   `input_data_history`), the counters of the local executions and its side of the
   worker-state protocol (mark, export, rollback, import, lean pickling) — unaware of
   BiLevel, of datasets and of any outer scenario.
2. **Formulation layer** (`src/gemseo/formulation/bilevel.py`): owns the uniqueness of the
   database file prefix across sub-scenarios, and the pairing of the adapter executions
   with the system-level iterations, from the local counters of the adapters only; still
   the layer that knows both the sub-scenario adapters and the system-level problem.
3. **Result layer** (`src/gemseo/scenario/scenario_result/bilevel_scenario_result.py`):
   gains the one new public method; owns the assembly and labelling rules specific to BiLevel.
4. **Dataset layer** (`src/gemseo/dataset/dataset.py`): gains one new, formulation-agnostic
   classmethod; unaware of scenarios, adapters or optimization at all.
5. **Parallel-execution layer** (`src/gemseo/core/parallel_execution/`): the new
   `base_worker_state_owner.py` (the abstract base class, the private registry, the
   pickling-for-workers context and its predicate, and the module functions that mark,
   export, roll back and import the states of all the registered owners) and the executor
   (`_run_task`, `CallableParallelExecution.execute`) that drives them around each pool task;
   generic, unaware of adapters, scenarios and datasets.
6. **Documentation and changelog layer**: `docs/user_guide/concepts/formulations/bilevel.md`
   (usage example and worker-process note), the how-to
   `docs/examples/howtos/formulations/plot_howto_bilevel_sub_scenario_history.py`, the
   advanced tutorials that mention `keep_opt_history` in parallel, and the
   `changelog/fragments/2067.added.md` / `changelog/fragments/2067.fixed.md` fragments.

## Operations

Execute in this order; each step leaves the test suite green. The exception is §7 (the
worker-state synchronization), a later addition on which §1 and §2 build: apply it before
§1. Its number is kept last so that the references to §2, §4, §5 and §6 stay valid.

### 1. Update Adapter — `EvaluationScenarioAdapter` (`src/gemseo/scenario/adapter/evaluation.py`)

1. Responsibility: record, in memory and in execution order, the raw material the result
   layer needs to rebuild and label a sub-scenario history — the HDF5 file paths written by
   this adapter (mirroring `databases` for the on-disk retention mode), their modification
   times right after the export, and the input values of each retained execution; count
   the executions made in the current process; report the records made in a worker process
   to the calling process (Operations §7). The records, the counters and the worker-state
   protocol live in the `ExecutionRecorder` of the new protected module
   `src/gemseo/scenario/adapter/_execution_recorder.py` (the "recorder"), held by the adapter
   in a private attribute; the adapter only exposes them (items 3 to 5).
2. Imports: add `from pathlib import Path` at module level (runtime import, used to
   construct real `Path` instances, not only for annotations) and `from typing import Any`
   (for the `input_data_history` annotation of the properties), `ExecutionRecorder` from
   `gemseo.scenario.adapter._execution_recorder` and `StrKeyMapping` for `__setstate__`.
   The new module `_execution_recorder.py` imports `from dataclasses import dataclass`,
   `from dataclasses import field`, `BaseWorkerStateOwner`, `is_pickling_for_workers` and
   `register_worker_state_owner` from
   `gemseo.core.parallel_execution.base_worker_state_owner`, and `pretty_repr`.
3. Attributes. The recorder declares them, each with the docstring below (class-level
   annotations, assigned in its constructor); the adapter declares `__execution_recorder:
   ExecutionRecorder` and exposes `databases`, `database_file_paths`,
   `database_file_mtimes`, `input_data_history`, `n_local_executions` and
   `last_local_execution_index` as read-only `@property` (no setter, each returning the
   attribute of the recorder, with the same docstring):
    - `database_file_paths: list[Path]` — "The paths of the HDF5 files exported after each
    execution, in execution order."
    - `database_file_mtimes: list[int]` — "The modification times (ns) of the HDF5 files
    right after their export." Its docstring adds that it is aligned with
    `database_file_paths`, that it makes it possible to detect that a file was overwritten
    afterwards, e.g. by another adapter exporting to the same path, that this detection
    relies on the timestamp resolution of the filesystem and can miss an overwrite made
    within it (e.g. 2 s on FAT, 1 s on HFS+ and ext3, or coarser on some network mounts), and
    states that, in worker processes, the times recorded by the workers are appended after
    the parallel execution.
    - `input_data_history: list[dict[str, Any]]` — "The input values of each execution, in
    execution order." Its docstring states that it is appended to whenever a database is kept
    or saved, so it is aligned by construction with `databases` and `database_file_paths`.
    - `n_local_executions: int = 0` — "The number of executions recorded by this adapter in the
    current process." Its docstring adds that it counts the records of `input_data_history`
    made by the executions of this process and that the records received from worker
    processes are not counted.
    - `last_local_execution_index: int | None = None` — "The index in `input_data_history` of the
    last execution of this process." Its docstring adds that it is `None` as long as no
    execution was recorded in this process and that the records received from worker
    processes do not change it. Both are set by the recorder constructor to 0 and `None`.
    - Extend the `databases`, `database_file_paths`, `database_file_mtimes` and
    `input_data_history` docstrings: when the adapter is executed in worker processes, e.g.
    by a DOE with several processes, the records made by the workers (the copies of the
    databases, the paths and modification times of the files, the input values) are sent
    back to the main process and appended after the parallel execution, in the order of the
    tasks. This replaces the earlier caveat that the sub-processes do not fill these lists
    in the main process. The `databases` and `input_data_history` docstrings add that a task
    that fails in a worker process adds no record: the executions that it made before
    failing are discarded, unlike in a serial run.
    - The `keep_databases` `Args:` entry (and the `keep_opt_history` field of
    `BiLevel_Settings`, with its snapshot `tests/core/data/factory/BiLevel.json`) no longer
    says that the databases are not saved to the main process by the sub-processes: they are
    sent back, which costs memory and inter-process communication, so for large runs it
    should be set to `False` and `save_databases` used with `naming=UUID` instead.
    - The `save_databases` attribute docstring is unchanged: the adapter still saves "the
    database of the scenario". Its `Args:` entry adds that, when the adapter is executed in
    worker processes, `naming` must be `UUID`, and the `naming` `Args:` entry adds that, with
    `NUMBERED` and the spawn or forkserver start method, the worker processes number their
    files from 1 and write the same files, which is detected when their records are sent
    back to the main process.
4. Constructors:
    - `EvaluationScenarioAdapter.__init__` sets `self.__execution_recorder =
    ExecutionRecorder()` and no longer sets the four lists nor the two counters itself.
    - `ExecutionRecorder.__init__` sets the four lists to `[]`, `n_local_executions` to 0 and
    `last_local_execution_index` to `None`, then calls `register_worker_state_owner(self)`.
    - `_init_shared_memory_attrs_after` of the adapter only creates the name generator: it no
    longer registers anything.
5. Worker-state protocol (Operations §7), in the recorder, not in the adapter:
    - The class is `ExecutionRecorder(BaseWorkerStateOwner)`; the adapter keeps
    `ProcessDiscipline` as only base and has neither the four worker-state methods nor a
    `__getstate__`.
    - `record_execution(self, input_data: dict[str, Any], database: Database | None = None,
    file_path: Path | None = None) -> None`: appends `input_data` to `input_data_history`,
    increments `n_local_executions`, sets `last_local_execution_index` to
    `len(input_data_history) - 1` (the record just appended, not necessarily the last of the
    list once records were imported), appends `database` to `databases` when it is not
    `None` (stored as given: the caller passes a copy) and, when `file_path` is not `None`,
    appends it to `database_file_paths` and its `stat().st_mtime_ns` to
    `database_file_mtimes` (the file must have just been written).
    - `EvaluationScenarioAdapter.__setstate__(self, state: StrKeyMapping) -> None`: when
    `"_EvaluationScenarioAdapter__execution_recorder"` is not in `state`, i.e. the adapter was pickled before the
    extraction of the recorder, it copies `state`, builds an `ExecutionRecorder()`, moves into
    it the plain attributes `databases`, `database_file_paths`, `database_file_mtimes`,
    `input_data_history`, `n_local_executions` and `last_local_execution_index` popped from
    the state (defaulting to `[]`, `[]`, `[]`, `[]`, 0 and `None`) and stores it under
    `__execution_recorder`; it then calls `super().__setstate__(state)`.
    - `ExecutionRecorder.__setstate__(self, state)`: updates `self.__dict__` and calls
    `register_worker_state_owner(self)`, so that the recorder is registered again in each
    worker that receives a copy.
    - Private `@dataclass _ExecutionRecords` with four `list` fields built through
    `field(default_factory=list)`: `input_data_history`, `databases` (listener-free copies,
    if kept), `database_file_paths` (if saved) and `database_file_mtimes`, each with an
    attribute docstring.
    - Private `@dataclass(frozen=True) _ExecutionMark` with six fields, each with an
    attribute docstring: `n_input_data`, `n_databases`, `n_database_file_paths` and
    `n_database_file_mtimes` (the lengths of the four lists) and `n_local_executions` and
    `last_local_execution_index` (the values of the counters). Each list has its own length,
    as `keep_databases` and `save_databases` can change between runs, which misaligns the
    lists.
    - `mark_worker_state(self) -> _ExecutionMark`: returns the lengths of the four lists and
    the values of the two counters.
    - `export_worker_state(self, mark: _ExecutionMark) -> _ExecutionRecords | None`: returns
    `None` when `len(self.input_data_history) <= mark.n_input_data`. Otherwise it builds the
    `_ExecutionRecords` of the four lists, each cut from its own mark index
    (`self.databases[mark.n_databases :]`, `self.database_file_paths[mark.n_database_file_paths :]`,
    ...). The kept databases are not copied again: they are the copies made by `_post_run`,
    which the rollback removes from the adapter, and they are only `clear_listeners()`'d in
    place (the listeners are not picklable and belong to the worker's copy). It then calls
    `rollback_worker_state(mark)`, so that a pool worker handling several tasks does not
    accumulate records.
    - `rollback_worker_state(self, mark: _ExecutionMark) -> None` (`# noqa: D102`): deletes
    each of the four lists from its own mark index and restores `n_local_executions` and
    `last_local_execution_index` from the mark. It is called by `export_worker_state` and
    by the executor when a task fails, without exporting.
    - `import_worker_state(self, state: _ExecutionRecords) -> None`: extends the four lists
    with those of `state`. It changes neither `n_local_executions` nor
    `last_local_execution_index`, so that the imported records are never taken for
    executions of this process. Before importing, it raises a `ValueError` if a path of
    `state.database_file_paths` was already written by a record of the adapter or appears
    twice in the delta; nothing is imported then. The message is "Several executions of the
    adapter wrote the same HDF5 files, named {pretty_repr(sorted names)}. This happens with
    the NUMBERED naming when the adapter is executed in worker processes, as each of them
    numbers its files from 1; use naming=NameGenerator.Naming.UUID instead." and the
    docstring has a `Raises:` entry. The executor logs this failure instead of raising it
    (Operations §7).
    - `ExecutionRecorder.__getstate__(self) -> dict[str, Any]`: takes a copy of
    `self.__dict__` and, when `is_pickling_for_workers()` is true, replaces the four lists by empty lists and sets
    `n_local_executions` to 0 and `last_local_execution_index` to `None` in the returned
    state only; the recorder is untouched and a plain pickle keeps the records (the adapter,
    which holds the recorder, is pickled with it). An in-code
    comment explains that the worker reports only its delta and that sending the records
    collected so far would make the pickling quadratic in the number of iterations of a
    pool created at each iteration.
6. `_post_run`:
    - Before the two retention branches, under `if self.keep_databases or self.save_databases:`,
    record the input values of this execution so the kept and saved databases can be labelled
    afterwards: take `data = self.io.get_merged_data()` and build
    `input_data = {input_name: deepcopy(data[input_name]) for input_name in self._input_names}`.
    The deep copy matters because the adapter's I/O data are mutated by the next execution.
    Take `database_copy = deepcopy(database) if self.keep_databases else None`, write the file
    (below) when `self.save_databases`, then call `self.__execution_recorder.record_execution(
    input_data, database_copy, file_path)`, which appends the record, increments
    `n_local_executions` and sets `last_local_execution_index` to the index of the record just
    appended, which is not necessarily the last one of the list once records were imported.
    - Replace the inlined f-string passed to `to_hdf` with a local
    `file_path = Path(f"{self.__database_file_prefix}_{self.__name_generator.generate_name()}.h5").resolve()`.
    The `.resolve()` is required because the directory manager changes the current directory
    during execution, so a relative path would not be readable back from elsewhere.
    - Save through `database.to_hdf(file_path)`, as before this story, **not**
    `self.scenario.formulation.problem.to_hdf(file_path)`: the reader swaps the reloaded
    database into the live sub-problem, which already carries the objective, constraint and
    design-space metadata, so a whole-problem dump only costs size, time and an INFO log
    line (see Approach §5).
    - If `self.save_databases`: pass `file_path` to `record_execution`, which appends it to
    `database_file_paths` and, as the file has just been written by `to_hdf`, its
    `st_mtime_ns` to `database_file_mtimes` (Approach §5).
7. Constraints: no change to `keep_databases`/`save_databases` semantics; the records are
   written only through `record_execution` and the import, and the adapter exposes them
   read-only (the lists themselves stay mutable). `database_file_paths`
   is appended under exactly the same `if self.save_databases:` condition as the existing
   `to_hdf` call, so it is empty whenever no file was written and its length always equals the
   number of files written by this adapter instance. `database_file_mtimes` is appended in
   the same branch, so it is aligned 1:1 with `database_file_paths`.
   `input_data_history` is appended under
   the union of the two conditions, so it is never shorter than either list and is index-
   aligned with whichever of them is populated. The import extends the four lists together;
   the export and the rollback cut each list at its own mark index, as the lists can be
   misaligned across runs when `keep_databases`/`save_databases` change. `n_local_executions` and `last_local_execution_index` are updated only by
   `record_execution` (called by `_post_run` under the same condition as `input_data_history`),
   never by `import_worker_state` (the rollback only restores them to their marked values);
   `n_local_executions` is therefore 0 and
   `last_local_execution_index` `None` when no database is kept nor saved, and in a
   main-process adapter that only received records from workers.
8. **Scope note**: the on-disk *content* of the files written under `save_databases=True`
   is unchanged by this story; only their paths are now recorded. A first version dumped
   the whole problem so that `OptimizationProblem.from_hdf` could read it back; review
   showed the `Database.from_hdf` plus database-swap reader yields the exact same dataset
   (`pandas.testing.assert_frame_equal(check_exact=True)`), so that deviation was reverted.
9. Docstring: `Args:`/`Returns:` unaffected except for the `keep_databases` entry (item 3);
   add the attribute docstrings per Google convention; in the recorder, `__init__`,
   `mark_worker_state` and `rollback_worker_state` carry `# noqa: D102`/`# noqa: D107`, `export_worker_state` and
   `import_worker_state` have a full `Args:`/`Returns:`/`Raises:` docstring.

### 2. Update Formulation — `BiLevel` (`src/gemseo/formulation/bilevel.py`)

1. Responsibility: guarantee that two sub-scenarios cannot overwrite each other's exported
   HDF5 files, and record which execution of each adapter produced each system-level
   iteration.
2. `_create_scenario_adapters`: iterate `for index, scenario in enumerate(self.get_sub_scenarios())`
   and pass `database_file_prefix=f"{scenario.name}_{index}"` instead of
   `database_file_prefix=scenario.name`, with a comment stating that the index makes the
   prefix unique because two sub-scenarios can have the same name.
3. Public attribute `sub_scenario_execution_indices: list[dict[HashableNdarray, int]]`,
   with a docstring: one mapping per adapter of an optimization sub-scenario (the
   `_scenario_adapters`, not the `disciplines_as_sub_scenario`), in the order of the
   adapters, from the system-level input value of a new iteration to the index, in the
   adapter's `input_data_history`, of its last execution before this iteration was
   stored; recorded only when the adapter keeps or saves the histories and has executed the
   sub-scenario in the main process during the run. `HashableNdarray` is imported under
   `TYPE_CHECKING`, `Database` at runtime.
   The docstring adds that the executions reported by worker processes are appended to the
   history of the adapter after the parallel execution but are never paired with an
   iteration.
   The docstring adds that the pairing is also skipped when the cache of the adapter can
   hold several entries, i.e. when it is neither `None` nor a `SimpleCache`, as an
   execution may then be replaced by a cached one and the last execution is no longer the
   one that produced the outputs.
4. `_create_multidisciplinary_process`: after registering
   `_store_optimal_local_design_values`, set `self.sub_scenario_execution_indices = [{} for
   _ in self._scenario_adapters]`, `self.__n_executions_at_start = [0] * len(self._scenario_adapters)`
   and register `self._record_sub_scenario_executions` with
   `self.problem.database.add_new_iter_listener`.
5. Private attribute `__n_executions_at_start: list[int]` — "The numbers of executions
   recorded by the adapters in the main process." Its docstring adds that they are the
   values of `n_local_executions` of the adapters at the start of a run. Override
   `pre_execute(self) -> None` (`# noqa: D102`) to set it to `[adapter.n_local_executions
   for adapter in self._scenario_adapters]`, with an in-code comment: the executions made by
   the adapters before this run must not be paired with its new iterations; only the
   executions made in the main process are counted, those reported by worker processes
   being appended to the history after the parallel execution and never paired; the
   pairings of the previous runs remain valid as they index real executions.
6. Protected method `_record_sub_scenario_executions(self, x_vect: DatabaseKeyType) ->
   None` (Approach §7): `hashable_x_vect = Database.get_hashable_ndarray(x_vect,
   copy=True)`; for each `adapter, execution_indices, n_executions_at_start` of
   `zip(self._scenario_adapters, self.sub_scenario_execution_indices,
   self.__n_executions_at_start, strict=True)`, if `adapter.n_local_executions >
   n_executions_at_start` — it is not when the history is neither kept nor saved, or when
   the adapter runs in worker processes, whose records are never paired, while a cache hit
   after an execution of the run keeps the pairing — and `adapter.cache is None or
   isinstance(adapter.cache, SimpleCache)`, set `execution_indices[hashable_x_vect] =
   adapter.last_local_execution_index`. The pairing never reads the lengths of the lists of
   the adapter, which grow when records are imported. `SimpleCache` is imported at runtime
   from `gemseo.core.cache.simple`. The cache is checked here, at record time, because it
   can be changed after the formulation is built; an in-code comment says so.
7. Constraints: the formulation still exposes `scenario_adapters` and `problem` exactly as
   before.
   The `keep_opt_history` field of `BiLevel_Settings` (`bilevel_settings.py`) gets the same
   docstring update as `keep_databases` (Operations §1 item 3): in parallel, the worker
   processes send the kept databases back to the main process, which costs memory and
   inter-process communication, so it should be `False` for large parallel runs, with
   `save_opt_history` used instead. The snapshot `tests/core/data/factory/BiLevel.json` is
   updated accordingly.
8. **Scope note**: the prefix change is user-visible — the exported files are now named e.g.
   `"FooScenario_0_1.h5"` instead of `"FooScenario_1.h5"` — and is the second documented
   exception to the "additive only" boundary. Without it, two sub-scenarios sharing a name
   silently clobber each other's history files, which this feature would then read back as
   one scenario's history. It is announced in `CHANGELOG.md`, release 7.0.0rc0, as a **Breaking change**
   ("The HDF5 files written by the `BiLevel` formulation with the `save_opt_history` setting
   are named after the sub-scenario and its index"), not in a fragment of this MR.

### 3. Create Utility — `Dataset.concatenate` (`src/gemseo/dataset/dataset.py`)

1. Responsibility: stack the rows of several datasets sharing the same columns into one
   dataset of the receiving class, generic over any
   `Dataset`/`OptimizationDataset`/`IODataset`.
2. Method (added as a `classmethod`, near `add_group`):
    - `concatenate(cls, datasets: Iterable[Dataset], name: str = "") -> Self`
      (`Self` is imported from `typing` under `TYPE_CHECKING`)
        - Logic:
       1. `datasets = list(datasets)`; if empty, raise `ValueError`
          ("At least one dataset is required.").
       2. Compare `datasets[0].columns` against every other dataset's `columns`; if any
          differ, raise `ValueError` naming the mismatched dataset's index.
       3. `concatenated_dataset = cls(concat(datasets, ignore_index=True))` (using
          `pandas.concat`, added to the module-level `from pandas import ...` block).
       4. `concatenated_dataset.name = name or datasets[0].name`;
          `concatenated_dataset.misc = {}`.
       5. Return it.
3. Constraints: no reordering, no deduplication — rows keep the order of `datasets` and,
   within each dataset, their own row order.
4. Docstring must state the two non-obvious behaviors: the result is an instance of the class
   the method is *called on*, whatever the classes of the inputs (`Dataset.concatenate(...)`
   returns a `Dataset`, `OptimizationDataset.concatenate(...)` an `OptimizationDataset`);
   and `misc` is empty, because merging the miscellaneous information of several datasets is
   not well defined. Use single-backtick mkdocs style for `datasets`, not RST double
   backticks.

### 4. Update Result — `BiLevelScenarioResult` (`src/gemseo/scenario/scenario_result/bilevel_scenario_result.py`)

1. Responsibility: expose the combined, execution-labelled history dataset of one
   sub-scenario, reusing the same database-swap idiom the constructor uses for the
   optimum index, both now going through the shared `__use_database` context manager.
2. Constructor changes (`__init__`):
    - Add a docstring with `Args:` and `Raises:` (`ValueError` if the scenario has not yet
    been executed, or if the HDF5 file of a sub-scenario execution needed to build the
    sub-optimization results was overwritten after this execution), with
    `# noqa: D205 D212 D415`.
    - Store `self.__scenario_adapters = scenario_adapters` (already computed locally). The
    system-level problem is **not** stored: the labels come from the adapter.
    - Store `self.__n_scenario_adapters = len(formulation.sub_scenario_execution_indices)`
    (with an in-code comment: the adapters of the sub-scenarios come first, followed by the
    disciplines treated as sub-scenarios, which have no scenario), and read the design
    spaces of `scenario_adapters[: self.__n_scenario_adapters]` only. `__n_sub_problems`
    keeps `len(scenario_adapters)`.
    - No early return: an adapter without retained history has an empty mapping in
    `formulation.sub_scenario_execution_indices`, so a sub-result is built whenever a
    history is kept or saved, including when only `save_opt_history` is enabled.
    - Identify the sub-optimization at the system-level optimum from the recorded pairing
    (Approach §7): compute `x_opt =
    Database.get_hashable_ndarray(main_problem.solution.x_opt)` and, for each `index,
    execution_indices` of `enumerate(formulation.sub_scenario_execution_indices)`,
    `execution_index = execution_indices.get(x_opt)`; `continue` when it is `None`.
    Otherwise `scenario_adapter = scenario_adapters[index]`, get the database with
    `self.__get_database(scenario_adapter, execution_index, sub_problem.database.name)`
    (`continue` when it is `None`, i.e. when the HDF5 file no longer exists), and swap it
    into `sub_problem` with `__use_database` to build the `OptimizationResult`. Then
    `dataclasses.replace(result, n_obj_call=self.__count_objective_evaluations(sub_problem,
    database))`: the number of objective calls of the result is read from the counter of the
    objective, which is the one of the last execution, so it is recomputed from the matched
    database.
    - Private static method `__count_objective_evaluations(sub_problem, database) -> int`:
    the number of entries of `database` that hold a value of `sub_problem.objective.name`
    (`sum(outputs.get(name) is not None for outputs in database.values())`).
    - Private static context manager `__use_database(sub_problem, database)`: sets
    `sub_problem.database = database`, yields, and restores the original database in a
    `finally`.
    - Private static method `__get_database(scenario_adapter, execution_index: int, name:
    str) -> Database | None`, shared by the constructor and `get_sub_scenario_history_dataset`:
    returns `scenario_adapter.databases[execution_index]` when kept in memory; else, with
    `path = scenario_adapter.database_file_paths[execution_index]`, it returns `None` after
    `logger.warning("The HDF5 file %s does not exist anymore; its optimization history is no
    longer available.", path)` when `path` no longer exists; else it checks that
    `path.stat().st_mtime_ns` equals
    `scenario_adapter.database_file_mtimes[execution_index]`, and raises `ValueError` ("The
    HDF5 file {path} was overwritten after the execution; its optimization history is no
    longer available.") when it does not; else it returns `Database.from_hdf(path, name=name,
    log=False)`. Callers only pass an index of an execution with a retained history, so there
    is no branch for an absent history; the missing file is the third branch, answered with
    `None` so that each caller decides (the constructor skips the sub-result, the history
    method raises). Its docstring has a `Returns:` entry for the `None` and a `Raises:` entry
    for the overwritten file, which states that the detection relies on the timestamp
    resolution of the filesystem.
    - Document the consequence in `get_sub_optimization_result`'s docstring: the result is
    the one of the last execution of the sub-scenario before the system-level optimum was
    stored, i.e. the execution that produced the system-level outputs at the optimum; it is
    `None` when the history was neither kept in memory nor saved to disk, or when the
    sub-scenario was executed in worker processes (the executions they report are never
    paired, as the pairing of a sample with its execution is only available in the main
    process), or when the sub-scenario is a discipline, or when the adapter of the
    sub-scenario uses a cache that can hold several entries, or when the HDF5 file saved
    for it no longer exists.
    - Private method `__check_index(index) -> None`, shared by `get_sub_optimization_result`
    and `get_sub_scenario_history_dataset`: raise `ValueError` ("The index ({index}) of a
    sub-scenario must be between 0 and {max_index}.") unless
    `0 <= index <= max_index`. Before, `get_sub_optimization_result(-1)` returned `None`
    while `get_sub_scenario_history_dataset(-1)` raised; both now raise, and both
    docstrings say "If the index is negative or greater than N-1".
3. Class attributes:
    - `executions_group: ClassVar[str] = "executions"`
    - `upper_level_designs_group: ClassVar[str] = "upper_level_designs"`
    - `__execution_variable: Final[str] = "execution"`
    - `__sub_iteration_variable: Final[str] = "sub_iteration"`
4. Method:
    - `get_sub_scenario_history_dataset(self, index: int) -> Dataset`
        - Logic:
       1. Validate `index` with `self.__check_index(index)`. The negative half matters:
          a negative index would otherwise silently select an adapter from the end of the
          list.
       2. If `index >= self.__n_scenario_adapters`, the index points at a discipline treated
          as a sub-scenario: raise `ValueError` ("The sub-scenario at index {index} is a
          discipline and has no optimization history.").
       3. `scenario_adapter = self.__scenario_adapters[index]` and `sub_problem =
          scenario_adapter.scenario.formulation.problem`.
       4. `input_data_history = scenario_adapter.input_data_history`; it is empty exactly
          when neither `databases` nor `database_file_paths` holds anything, as
          `_post_run` appends to them together.
       5. If `input_data_history` is empty, raise `ValueError`: when `scenario_adapter.keep_databases
          or scenario_adapter.save_databases`, "No sub-scenario history is available; the
          sub-scenario was not executed or its executions were not recorded in the main
          process, e.g. when they are submitted to a job scheduler."; otherwise "No
          sub-scenario history is available; enable keep_opt_history or save_opt_history on
          the BiLevel formulation." (no backticks in the messages). Executions made in worker
          processes no longer lead here: their records were imported into the adapter after
          the parallel execution.
       6. Otherwise, build one `OptimizationDataset` per execution: for each
          `execution_index` of `range(len(input_data_history))`, get the database with
          `self.__get_database(scenario_adapter, execution_index,
          sub_problem.database.name)` (a database loaded from HDF5 is named after the
          sub-scenario, not left at the "Database" default); if it is `None`, raise
          `ValueError` ("The HDF5 file of the execution {execution_index + 1} of the
          sub-scenario no longer exists; its optimization history is no longer
          available."); otherwise swap it into `sub_problem`
          with `__use_database` and call
          `sub_problem.to_dataset(opt_naming=True)` — the single loop replacing the three
          copies of the swap-and-restore idiom that used to live here (twice) and in the
          constructor.
       7. Derive `variable_names = sorted(input_data_history[0])` (sorted for a deterministic column
          layout — the adapter's input name order is not deterministic) and
          `variable_sizes = {name: input_data_history[0][name].size for name in variable_names}`.
          Before that, reject any non-`ndarray` value with a `ValueError` naming the variable
          and its type, "The upper-level value of the variable {name!r} is of type
          {type} instead of a NumPy array; a non-numeric upper-level value cannot be used
          to label the sub-scenario history." (`# noqa: TRY004` plus a comment:
          `ValueError` not `TypeError`, for consistency with the other errors of this
          method).
       8. `n_sub_iterations = [len(dataset) for dataset in iteration_datasets]`, then
          `dataset = Dataset.concatenate(iteration_datasets)` — called on `Dataset`, so the
          result is a plain `Dataset` even though the inputs are `OptimizationDataset`s.
       9. Add the `executions` group once, to the concatenated dataset, as
          `column_stack([concatenate([full(size, i + 1, dtype=int64) for i, size in enumerate(n_sub_iterations)]), concatenate([arange(1, size + 1, dtype=int64) for size in n_sub_iterations])])`
          with `variable_names=[self.__execution_variable, self.__sub_iteration_variable]`.
       10. Add the `upper_level_designs` group once, tiling each execution's concatenated
      input vector over its own row count:
      `concatenate([tile(concatenate([input_data[name].real for name in variable_names]), (size, 1)) for input_data, size in zip(input_data_history, n_sub_iterations, strict=True)], axis=0)`
      with `variable_names=variable_names` and
      `variable_name_to_n_components=variable_sizes`. The `strict=True` is the alignment
      assertion: `input_data_history` and the retained histories must have the same
      length, which `_post_run` guarantees by construction. Skip this group, and return
      the dataset as is, when `variable_names` is empty (an adapter without inputs).
       11. Return the dataset.
    - Raises: `ValueError` if `index` is negative or out of range, if the sub-scenario is a
    discipline, if no history is available, if the HDF5 file of an execution no longer exists
    or was overwritten after this execution, or if an upper-level value is not a NumPy
    array.
    - Docstring must state that the result is a plain `Dataset` carrying no optimization
    metadata, because it stacks several independent optimization histories, and so is not
    meant to be passed to [execute_post][gemseo.execute_post]. It also states that, when the
    sub-scenarios run in worker processes, e.g. with a system-level DOE using several
    processes, the executions are listed in the order of the tasks. A `Note:` adds that an
    overwrite of an HDF5 file is detected through its modification time, that an overwrite
    made within the timestamp resolution of the filesystem is not detected (the history of
    another run may then be returned without error), and advises one export directory per
    run.
5. Constraints: both `execution` and `sub_iteration` are 1-indexed — `execution` numbers the
   sub-scenario's own executions `1, 2, 3, …` (position + 1 in
   `databases`/`database_file_paths`), `sub_iteration` numbers the sub-scenario's iterations
   within that block `1, 2, …, n` (matching `Database`'s own 1-based iteration numbering,
   e.g. `Database.get_x_vect(iteration)`). This diverges from the requirement's illustrative
   example table, which showed `execution` starting at 0 — the user has confirmed 1-indexing
   is the intended convention for both counters, so the example should be read as
   illustrative of the column *shape*, not the exact index origin. Note that `execution`
   counts *adapter executions*, which need not coincide with system-level iterations.
6. Both `execution` and `sub_iteration` columns are integer dtype (`int64`), never float.

### 5. Tests

1. `tests/dataset/test_dataset.py` — `Dataset.concatenate`:
   `test_concatenate_without_dataset` and `test_concatenate_with_different_columns` (both
   snapshotting the message via `assert_exception`), `test_concatenate` (compares the
   whole frame, row index included, with `assert_frame_equal`, so dropping
   `ignore_index=True` fails), `test_concatenate_name` (parametrized over an empty and a
   given name), `test_concatenate_misc` (empty on the result), and `test_concatenate_class`
   (parametrized over `Dataset` and `OptimizationDataset`, asserting the receiving class
   wins).
2. `tests/scenario/adapter/test_evaluation.py` — `test_string_input_data_history`: a
   discipline with a string input, checking that a non-numeric input value is still recorded
   in `input_data_history` (the adapter records it; only the result layer rejects it), and
   `test_database_file_mtimes` (`save_databases=True`, two executions, files written
   through `tmp_wd`: `database_file_mtimes` has one entry per path and equals the
   `st_mtime_ns` of each of the `database_file_paths`, in order).
3. `tests/scenario/scenario_result/test_bilevel_scenario_result.py` —
   `get_sub_scenario_history_dataset`: `..._in_memory` (`keep_opt_history=True`),
   `..._on_disk` (`save_opt_history=True`, `keep_opt_history=False`; also asserts
   `dataset.name` equals the sub-scenario's name, not the "Database" default of a
   database loaded from HDF5 without a name), `..._no_history` (snapshotted
   `ValueError`), `..._bad_index` and `..._negative_index` (snapshotted `ValueError`s),
   `..._is_not_an_optimization_dataset` (the result is a plain `Dataset`),
   `..._with_skipped_execution` (an adapter executed fewer times than the system-level
   problem was evaluated — the case that broke the first design), and
   `..._separate_processes` (parametrized over `keep_opt_history` and `save_opt_history`,
   emulating executions that were not recorded in the main process, e.g. submitted to a job
   scheduler, by clearing the adapter lists and the recorded pairing of
   `sub_scenario_execution_indices[0]`; asserts `get_sub_optimization_result(0) is None`
   and snapshots the `ValueError`, whose message is the one of Operations §4: the
   sub-scenario "was not executed or its executions were not recorded in the main process,
   e.g. when they are submitted to a job scheduler"). The name of this test is kept although it no longer emulates worker
   processes.
   Plus the real multiprocess tests, marked `skip_under_windows` and using
   `_SYSTEM_SAMPLES` (six system-level samples of a `CustomDOE`) and two helpers,
   `get_sub_scenario_history_dataset` (executes a scenario and returns the history of its
   sub-scenario 0) and `create_scenario_with_two_sub_scenarios`:
   `test_get_sub_scenario_history_dataset_parallel_system_doe` (parametrized over the
   `keep` default and `save`, i.e. `keep_opt_history=False, save_opt_history=True,
   naming=UUID`; system-level DOE with `n_processes=2`: the dataset equals, with
   `assert_frame_equal` and the same groups, the one of the serial DOE, so the row order
   follows the task order; `n_local_executions == 0`, `last_local_execution_index is None`
   and one record per sample; the `upper_level_designs` column equals the samples),
   `test_get_sub_scenario_history_dataset_parallel_scenarios` (parametrized over the
   `start_method` `SPAWN` and, outside Windows, `FORK`, set on
   `CallableParallelExecution.multi_processing_start_method` with `monkeypatch`, ids
   `spawn` and `fork`, as a pool is created at each iteration of the system-level DOE;
   `BiLevel_Settings(parallel_scenarios=True, multithread_scenarios=False)` with two
   sub-scenarios: each history equals the serial one, `n_local_executions == 0` and
   `get_sub_optimization_result(0) is None`) and
   `test_get_sub_scenario_history_dataset_serial_then_parallel` (a serial run then a
   parallel one on the same scenario: the histories accumulate in order and equal the
   serial one; only the serial executions are counted by `n_local_executions` and
   `last_local_execution_index` is the index of the last serial one).
   Plus `test_input_data_history` and `test_get_sub_optimization_result_with_skipped_execution`,
   both built on a `create_scenario_with_skipped_execution` helper; the latter is
   parametrized over an optimum after and before the skipped execution, and asserts the
   sub-result at `x = 0` (`x_opt = [0]`, `f_opt = 0`) in both cases. Plus
   `test_get_sub_optimization_result_negative_index` (snapshotted `ValueError`) and
   `test_sub_optimization_result_without_inputs` and `test_history_dataset_without_inputs`
   (on the fixture `scenario_without_adapter_inputs`, sub-scenario `w = y**2` under
   system-level `z = x + w`, no system-level design variable or coupling as adapter input:
   `get_sub_optimization_result` is found from the recorded pairing, at `x_opt = [0]`,
   `f_opt = 0`, and the history dataset has no `upper_level_designs` group). Plus, for
   the recorded pairing (Approach §7):
   `test_get_sub_optimization_result_with_coupling` (a `create_scenario_with_coupling`
   helper wiring an MDA1 coupling `c` alongside a system-level design variable `x1` as
   adapter inputs; the buggy last-match-on-`x1`-only logic picked the wrong execution)
   and `test_get_sub_optimization_result_with_coupling_only_input` (adapter input is the
   coupling `c` alone, so no input identifies the execution), and
   `test_get_sub_optimization_result_with_cache_hit_and_other_coupling` (the reviewer's
   probe: a system-level `CustomDOE` whose second sample is a cache hit of the adapter and
   whose third passes the same `x1` with another coupling; the optimum is the first
   sample, `f_opt = 1 / 0.99`, which neither positional pairing nor input matching finds).
   Plus, for a sub-result without in-memory history: `test_get_sub_optimization_result_with_save_opt_history_only`
   (`keep_opt_history=False, save_opt_history=True`; compares the result against the one
   obtained with `keep_opt_history=True`). Plus the guards:
   `test_get_sub_scenario_history_dataset_with_overwritten_file` (two scenarios with a
   homonymous sub-scenario executed in the same directory with `save_opt_history=True`
   only: the history is available while the files are untouched, then raises the
   `ValueError` about the overwritten file once the second scenario has been executed),
   `test_overwritten_file_in_constructor` (the files of the adapter are `touch`ed after the
   run, so `BiLevelScenarioResult(scenario)` raises the same `ValueError`),
   `test_get_sub_optimization_result_with_adapter_cache` (parametrized over
   `Discipline.CacheType.SIMPLE` and `MEMORY_FULL` set on the adapter, with the reviewer's
   probe: a system-level `CustomDOE` of 3 samples `[[0.9, 0.0], [0.5, 0.0], [0.9, 1.0]]`;
   `SIMPLE` gives `x_opt = [0.9]` and `f_opt = 0.9`, `MEMORY_FULL` gives `None`), and the
   fixture `scenario_with_discipline_as_sub_scenario` (a second sub-scenario given as a
   discipline through `disciplines_as_sub_scenario`) used by `test_disciplines_as_sub_scenario`
   (the constructor no longer fails, `get_sub_optimization_result(0)` is not `None`,
   `get_sub_optimization_result(1)` is `None` and the history dataset of index 0 is not
   empty) and `test_get_sub_scenario_history_dataset_of_discipline` (snapshotted
   `ValueError` for index 1). `test_get_sub_scenario_history_dataset_after_chdir` writes its
   files through `tmp_wd`.
   Plus the tests of the layout, of the name collisions and of the deleted files:
   `test_get_sub_scenario_history_dataset_sorted_upper_level_designs` (an adapter with two
   upper-level inputs `x1` and `x2`: the variable names of `upper_level_designs` are in
   sorted order), `test_get_sub_scenario_history_dataset_with_homonymous_sub_scenarios` (two
   sub-scenarios named `FooScenario` with `save_opt_history=True` only, executed in
   `tmp_wd`: each history is its own, as the file prefixes carry the index),
   `test_get_sub_scenario_history_dataset_non_numeric_upper_level_value` (the sole input of
   the adapter is a string coupling produced by the upper level; snapshotted `ValueError`),
   `test_missing_hdf5_file` (`keep_opt_history=False, save_opt_history=True`, the files of
   the adapter are `unlink`ed after the run: the constructor still works,
   `get_top_optimization_result()` is not `None`, `get_sub_optimization_result(0) is None`
   and `"does not exist anymore"` is in `caplog.text`) and
   `test_get_sub_scenario_history_dataset_with_missing_hdf5_file` (the files are deleted
   after the construction of the result: snapshotted `ValueError` "The HDF5 file of the
   execution 1 of the sub-scenario no longer exists; its optimization history is no longer
   available."). Plus the tests of the pairing across runs and of the objective counter:
   `test_sub_optimization_result_n_obj_call` (with `enable_function_statistics`, the
   optimum of the system level is reached at its second evaluation, so the matched
   execution is not the last one: `n_obj_call` of the sub-result is the number of
   evaluations of the matched database, not the counter of the last execution),
   `test_sub_optimization_result_after_serial_then_parallel_run` (a serial run, a sub-result
   found, then a run with `n_processes=2` whose new optimum was not evaluated by the first
   run: `get_sub_optimization_result(0) is None`, no stale execution is paired) and
   `test_sub_optimization_result_with_optimum_from_previous_run` (a second run that does not
   improve the optimum: the pairing of the first run is kept, `f_opt = 0`, `x_opt = [0]`).
   The unit tests of the records and of the worker-state protocol are split between two
   files. `tests/scenario/adapter/test_execution_recorder.py` tests the recorder alone,
   without any scenario (helpers `make_database`, `make_file` and `record`):
   `test_new_recorder_is_registered`, `test_new_recorder_is_empty`,
   `test_record_execution_with_input_data_only`, `test_record_execution_with_database`,
   `test_record_execution_with_file_path` (the modification time is recorded),
   `test_record_execution_counters`, `test_mark_worker_state`,
   `test_export_worker_state_without_new_record` and
   `test_export_worker_state_of_an_empty_recorder` (`None`), `test_export_worker_state`
   (parametrized over `keep_databases`: the recorder is rolled back to the mark; the delta
   holds the aligned records since the mark, listener-free databases),
   `test_export_worker_state_can_be_pickled`,
   `test_export_worker_state_clears_listeners_without_copy` (the exported kept database is
   the same object as the one of the recorder, whose listeners are cleared in place),
   `test_rollback_worker_state`, `test_rollback_worker_state_misaligned_lists` (databases
   kept first, then also saved: each list is cut at its own mark and the counters are
   restored), `test_import_worker_state`, `test_import_worker_state_keeps_the_counters`,
   `test_record_execution_after_import_worker_state` (the next record is appended after the
   imported ones, `last_local_execution_index` is that of the new record),
   `test_import_worker_state_duplicate_files` (parametrized over `same_delta`; the
   `ValueError` message is snapshotted and nothing is imported),
   `test_pickle_keeps_the_records`, `test_pickle_for_workers_strips_the_records` (inside
   `enable_pickling_for_workers()` the copy has four empty lists, counters 0 and `None`; the
   recorder is untouched) and `test_deserialized_recorder_is_registered`.
   `tests/scenario/adapter/test_evaluation.py` only tests what the adapter adds, on two
   helpers `create_adapter` and `execute_adapter`: `test_adapter_has_a_worker_state_owner`
   (its `__execution_recorder` is a registered `BaseWorkerStateOwner`),
   `test_local_executions_without_records` (no database kept nor saved: counters at 0 and
   `None`, mark with `n_input_data == 0`, export `None`), `test_local_executions` (counters
   after three executions through the properties), `test_import_worker_state` (parametrized
   over keep/save/both through `_DATABASES_OPTIONS`, on the helper
   `_create_adapter_with_imported_records`: a pickled copy plays the worker; the properties of
   the adapter show the lists extended in order, the files exist, the counters are not
   changed by the import), `test_deserialized_adapter_is_registered` (the copy of the same
   process has its own recorder identifier), `test_attributes_of_an_old_pickle` (a state
   whose records are plain attributes and has no `__execution_recorder` is loaded by
   `__setstate__` into a registered recorder; the missing attributes read back as `[]`, 0 and
   `None`), `test_pickle_for_workers_strips_the_records` (through the properties of the copy
   and its recorder mark `_ExecutionMark(0, 0, 0, 0, 0, None)`) and
   `test_pickle_keeps_the_records`. `tests/scenario/adapter/test_mdo.py::test_parallel_adapter` additionally
   asserts that the four lists hold 10 records each after the parallel adapter run, that
   the file paths match the files written, that the inputs are those of `x_shared`, that the
   received databases have no listener and that `n_local_executions == 0` and
   `last_local_execution_index is None`.
   `tests/core/test_parallel_execution.py` gets the tests of the executor-level protocol
   (Operations §7): `_run_task` now returns `(output, states)`, so the existing assertion
   becomes `_run_task(0, 5) == (10, pickle.dumps([]))`, the states being returned pickled; a
   `Recorder(BaseWorkerStateOwner)` callable (its own mark, export with rollback and
   import, re-registered in `__setstate__`) and a
   `start_method_fixture` parametrized over `SPAWN` and, outside Windows, `FORK` support
   `test_worker_state_in_task_order` (delays making the tasks finish in reverse order, the
   records are imported in task order and the tasks ran in other processes),
   `test_worker_state_not_accumulated` (8 tasks on at most 2 workers, each record imported
   exactly once), `test_worker_state_before_pool_not_duplicated` (a record made before the
   pool is not duplicated), `test_worker_state_failed_task` (the state of a failed task is
   discarded, the others are imported; the error "Failed to execute task indexed 1" is
   logged), `test_worker_state_failed_task_re_raised` (the states received before an
   exception to re-raise are still imported; it does not use `start_method_fixture`),
   `test_worker_state_not_synchronized_with_threads` and
   `test_worker_state_not_synchronized_in_calling_process` (no export with threads or with
   one process), `test_register_worker_state_owner_again` (re-registering keeps the identifier),
   `test_register_worker_state_owner_collision` (regenerated on a collision with a live
   object) and `test_register_worker_state_owner_free_identifier` (kept when free), all
   reading the private registry `_worker_state_owners`, `test_import_worker_states` (import
   in order, unknown identifiers ignored), `test_import_worker_states_continues_after_failure`
   (a failing owner does not prevent the others: the first error is raised at the end, the
   others are logged "Failed to import a worker state." by the logger of
   `base_worker_state_owner`), `test_worker_state_owner_abstract_methods` (a subclass
   implementing none of the three abstract methods cannot be instantiated: `TypeError`
   matching "abstract") and `test_worker_state_id_not_registered` (snapshotted
   `RuntimeError` "The worker state owner is not registered.").
   Plus the robustness tests of the executor: `test_worker_state_unpickling_error` (an
   unloadable state is dropped and "Failed to deserialize the worker states of task indexed
   0; they are dropped." is logged), `test_worker_state_import_error_does_not_mask_task_error`
   (a failing import does not replace the exception to re-raise; "Failed to import the
   worker states." is logged), `test_worker_state_import_error_without_task_error` (a
   failing import is logged and the outputs are returned, it is no longer raised),
   `test_rollback_worker_states`, `test_run_task_rollback_error_does_not_mask_task_error`
   and `test_run_task_export_error_rolls_back` ("Failed to roll back the worker states."
   is logged and the original error is kept; the owner that could be rolled back is left
   without the state of the task), `test_run_task_unpicklable_state_keeps_output` ("Failed
   to serialize the worker states of task indexed 0; they are dropped." is logged and the
   output is kept) and, for the lean pickling, `test_enable_pickling_for_workers` and
   `test_enable_pickling_for_workers_exception` (the flag is set in the context only and
   reset when it exits through an exception), the `LeanRecorder(Recorder)` (its
   `__getstate__` empties its records when `is_pickling_for_workers()`),
   `test_worker_state_not_sent_to_spawned_workers` (`SPAWN`, two successive pools: the
   workers know no record of the calling process and the owner ends with all the records
   once) and `test_lean_recorder_keeps_records_in_plain_pickling`. The logs are asserted
   with `caplog.record_tuples` against `(logger name, logging.ERROR, message)`.
4. `tests/formulation/test_bilevel.py` — `test_sub_optimization_result_at_system_optimum`,
   on the `aerostructure_scenario` fixture for both `BiLevel` and `BiLevelBCD`: every
   `get_sub_optimization_result(index)` is not `None` and its `x_opt` equals the optimal
   local design value stored in the system-level database, which comes from the same
   execution. It no longer checks the `BiLevelBCD` execution count, which is the job of
   `test_bcd_executes_adapters_several_times_per_evaluation` (parametrized with
   `BiLevelBCD` only): each adapter runs more times than the system-level problem is
   evaluated. The fixture `scenario_with_imported_executions` makes a pickled copy of the
   adapter play a worker process whose records are imported after a local execution;
   `test_pairing_ignores_executions_imported_from_worker_processes` checks that a cache hit
   is paired with `last_local_execution_index` (index 0), not with an imported record, and
   `test_pairing_ignores_run_that_only_imports_executions` that a run that only imports
   records pairs nothing. The snapshot
   of the two `ValueError` messages of `test_bilevel_scenario_result.ambr` and
   `tests/core/data/factory/BiLevel.json` are updated for the new wording.
5. The numeric expectations are hand-computed against the tiny `scenario` fixture already in
   `tests/scenario/scenario_result/conftest.py` (`z = x + y`, outer `x` and inner `y` each
   swept over `[0.0, 1.0]` by a `CustomDOE`), not against a Sobieski problem: four rows,
   `designs.y = [0, 1, 0, 1]`, `objectives.z = [0, 1, 1, 2]`,
   `upper_level_designs.x = [0, 0, 1, 1]`, `executions.execution = [1, 1, 2, 2]`,
   `executions.sub_iteration = [1, 2, 1, 2]`. A hand-computable fixture is what makes these
   assertions exact rather than approximate.

### 6. Documentation and changelog

1. Add a "Post-processing the sub-scenario histories" section to
   `docs/user_guide/concepts/formulations/bilevel.md`, immediately before
   `## Going further`. There is no existing prose about `keep_opt_history`/`save_opt_history`
   in that page to attach to, so the section introduces them itself. The example uses
   `scenario.get_result()`. The section must end with the plain-`Dataset` caveat (no
   optimization metadata, not for `execute_post`), and carry a note that the histories are also collected when the sub-scenarios run in
   worker processes (`parallel_scenarios=True` with `multithread_scenarios=False`, or a
   system-level DOE with several processes): the workers send back the input data, the
   databases and the file paths at the end of the parallel execution, appended in the order
   of the tasks; with `keep_opt_history=True` the databases of every task are sent, so a
   large parallel DOE should use `keep_opt_history=False`, `save_opt_history=True` and
   `naming="UUID"`; the limitations remain: `get_sub_optimization_result` returns `None`
   after a parallel run, the executions submitted to a job scheduler are not recorded in
   the main process, a task that fails in a worker adds no history, and with the `NUMBERED`
   naming and `spawn`/`forkserver` the workers write the same files (detected on import,
   the records are not imported and an error is logged; use `naming="UUID"`). The warning
   adds that the combined history cannot be rebuilt from the HDF5 files alone (the scenario
   result of the run is needed). The how-to carries the same limitations (a)-(d). The tutorials
   `plot_tutorial_bilevel_multi_objective.py` and `plot_tutorial_mixed_optimization.py` no
   longer say that `keep_opt_history`/`keep_databases` do not work in parallel, but that
   the databases are sent back at a cost, with the same advice.
2. `changelog/fragments/2067.added.md` — the protocol `BaseWorkerStateOwner` and the
   functions `register_worker_state_owner`, `mark_worker_states`, `export_worker_states`,
   `rollback_worker_states` and `import_worker_states` of
   `gemseo.core.parallel_execution.base_worker_state_owner`, which make it possible for an
   object to have the state that it mutates in the workers of a process pool sent back to
   the main process; and the attributes `EvaluationScenarioAdapter.n_local_executions` and
   `EvaluationScenarioAdapter.last_local_execution_index`, which give the number and the
   history index of the executions recorded by the adapter in the current process. The
   other items of the feature are already announced in `CHANGELOG.md`, release 7.0.0rc0
   (none is in `changelog/fragments/` at HEAD, and none needs a new fragment):
   **Added** `BiLevelScenarioResult.get_sub_scenario_history_dataset`, **Added**
   `BiLevel.sub_scenario_execution_indices`, **Added**
   `EvaluationScenarioAdapter.input_data_history`, `database_file_paths` and
   `database_file_mtimes`, and **Added** `Dataset.concatenate` (#1968).
3. There is no `.changed.md` fragment at HEAD, and none is needed: the change of the
   `BiLevel` file names (the sub-scenario *and its index*, `"FooScenario_0_1.h5"` instead of
   `"FooScenario_1.h5"`) and the `ValueError` of `get_sub_optimization_result` for a
   negative index are in `CHANGELOG.md`, release 7.0.0rc0, as two **Breaking change**
   entries (the second with #1968). The **Fixed** entries of the same release for
   `get_sub_optimization_result` (execution producing the optimum; `save_opt_history` alone)
   are there too.
4. `changelog/fragments/2067.fixed.md` — the history of the `BiLevel` sub-scenarios is no
   longer lost when they are executed in worker processes (e.g. a system-level DOE with
   `n_processes > 1` or `parallel_scenarios=True`): the kept or saved databases are sent
   back to the main process, in the order of the tasks, so that
   `get_sub_scenario_history_dataset` and the sub-scenario post-processing work after a
   parallel run; after such a run `get_sub_optimization_result` returns `None` instead of a
   stale execution; a task that fails in a worker process adds no history (the executions
   that it made before failing are discarded, unlike in a serial run); with the default
   `keep_opt_history=True` a parallel run now keeps the sub-scenario databases in the main
   process, which uses more memory, so `keep_opt_history=False` with
   `save_opt_history=True` (and `naming=NameGenerator.Naming.UUID`) avoids it.
5. `docs/examples/tutorials/advanced/plot_tutorial_mdo_advanced.py` — the note after the
   `databases` of the structure scenario points to `get_sub_optimization_result` instead
   of telling users to index `databases` with `optimum_index`, which is wrong once the
   executions drift.

### 7. Create Base Class and Update Executor — worker-state synchronization (`src/gemseo/core/parallel_execution/base_worker_state_owner.py`, `callable_parallel_execution.py`)

Apply before §1 (see the introduction of this section).

1. Responsibility: report to the calling process the state that objects mutate in the
   worker processes of a process pool, which would otherwise die with the pool, through a
   generic mark / export-with-rollback / import protocol, so that the adapter histories of
   Operations §1 are filled in the main process after a parallel run.
2. New module `base_worker_state_owner.py` (LGPL header, `from __future__ import
   annotations`, a module docstring describing the three steps of a task: mark, run then
   export and roll back, return the deltas beside the output; the calling process then
   imports them in task order; and that an owner can skip, when pickled to start workers,
   the state that its copy does not need, which `is_pickling_for_workers` tells):
    - `class BaseWorkerStateOwner(ABC)` — abstract base class. Class attribute `_worker_state_id: str | None =
    None` (stored in the instance dictionary once set, hence pickled with the owner, so a
    copy keeps the identifier across `fork` and `spawn`). Read-only property
    `worker_state_id -> str` raising `RuntimeError` ("The worker state owner is not
    registered.") while `None`. Three
    `@abstractmethod`s that the subclasses must implement (a subclass that implements none
    of them cannot be instantiated: `TypeError`): `mark_worker_state(self) -> Any` (snapshot
    at the start of a task), `export_worker_state(self, mark) -> Any | None` (delta of state
    since the mark, rolling the state back to the mark so that a pool worker does not
    accumulate state across tasks; `None` if nothing changed) and
    `import_worker_state(self, state) -> None` (apply a delta, called in the calling
    process). A fourth, non-abstract method `rollback_worker_state(self, mark) -> None`
    rolls the state back to the mark and discards the delta, as when a task failed; by
    default it calls `export_worker_state(mark)` and drops the result, and the subclasses
    can override it to avoid computing the delta. The subclasses must also call
    `register_worker_state_owner` at creation and after unpickling.
    - `_pickling_for_workers: Final[ContextVar[bool]]` (default `False`, so the flag only
    concerns the current thread), the context manager
    `enable_pickling_for_workers() -> Generator[None, None, None]` (`@contextmanager`: sets
    the flag, resets it with the token in a `finally`, even through an exception; "tell the
    owners that what is pickled in this context is sent to workers", used by the executor
    around the start of the workers) and `is_pickling_for_workers() -> bool` (an owner uses
    it in `__getstate__` to skip the state that its copy in a worker does not need, as the
    worker only reports the delta of state made by its tasks).
    - `_worker_state_owners: Final[WeakValueDictionary[str, BaseWorkerStateOwner]]` — the
    private registry of the live owners by identifier; weak, so that it does not keep them
    alive.
    - `register_worker_state_owner(owner) -> None`: keep `owner._worker_state_id` when it is
    set and free, so that a copy made in a spawned worker keeps the identifier of the object
    of the calling process; generate a new `uuid4().hex` when the owner has none or when
    the identifier is already used by a different live object (e.g. a `deepcopy` made in
    the same process); then store the owner in the registry.
    - `mark_worker_states() -> dict[str, Any]`: the marks of all the registered owners by
    identifier (iterating over a `list` of the registry items, as owners may disappear).
    - `export_worker_states(marks) -> list[tuple[str, Any]]`: for each mark whose owner is
    still registered, export its delta (rolling it back) and keep the pairs (identifier,
    delta) whose delta is not `None`.
    - `rollback_worker_states(marks) -> None`: for each mark whose owner is still
    registered, call `owner.rollback_worker_state(mark)`, without exporting.
    - `import_worker_states(states) -> None`: apply the pairs in the given order, ignoring the
    identifiers that are no longer registered. A failure of an owner does not prevent the
    import of the other deltas: the first exception is raised at the end and the following
    ones are logged ("Failed to import a worker state.").
3. `callable_parallel_execution.py`:
    - `_run_task(task_index, input_) -> tuple[Any, bytes]`: take
    `marks = mark_worker_states()`; in one `try`, run `_worker_task_callables(task_index,
    input_)` then `states = export_worker_states(marks)`; if either raises (`BaseException`),
    call `rollback_worker_states(marks)` to roll the state back without exporting, discarding
    it as the task or the export failed (a failure of the rollback is logged with
    `logger.exception("Failed to roll back the worker states.")` and never replaces the
    original error), then re-raise; otherwise return `(output, pickle.dumps(states))`. If
    the pickling fails, log "Failed to serialize the worker states of task indexed
    {task_index}; they are dropped." and return `(output, pickle.dumps([]))`, so that the
    output of a successful task is not lost. The docstring says that the state is exported
    beside the output and rolled back so that the worker does not accumulate it across tasks.
    - `CallableParallelExecution.execute`: build the executor and the submit/collect loop
    inside a `try`, with a dict `states_by_task: dict[int, list[tuple[str, Any]]]`. Each
    submission `executor.submit(fn, task_index, input_)` is wrapped in `with
    enable_pickling_for_workers():`, with a comment: under spawn and forkserver the workers
    are started by the first submission, which pickles the task callables. With worker
    processes (`not self.use_threading`) each result is `(output, serialized_states)`:
    `pickle.loads(serialized_states)` is stored under the task index, and if the
    deserialization fails "Failed to deserialize the worker states of task indexed {index};
    they are dropped." is logged and the output is kept; `output` goes on as before (ordered
    outputs and callbacks); with threads the result is the output itself, the memory being
    shared. In a `finally`, call `import_worker_states` on the states of all the tasks
    received so far, sorted by task index and flattened, so that the import is done in task
    order, not in completion order, and also when an exception to re-raise interrupted the
    loop or when another exception propagates. A failed task contributes no state. A
    failure of the import (e.g. the `ValueError` of the duplicate HDF5 files of
    `ExecutionRecorder.import_worker_state`) is caught and logged with
    `logger.exception("Failed to import the worker states.")`: it neither replaces the
    exception in flight nor discards the outputs, which are returned, and the records of
    the failing import are not imported. The exception to re-raise is raised after the
    import.
    - The class docstring and the `Note:` of `execute` state that, with worker processes,
    the state of the owners changed by the tasks is imported in the calling process after
    all the tasks, in task order, even when a task raised an exception to re-raise; that a
    task that fails reports no state, what it changed before failing being discarded unlike
    in a serial run; that a failure of the import is logged and the outputs are still
    returned; and that it is neither done with threads (shared memory) nor with a single
    process (the tasks run in the calling process).
4. Constraints: no change to the outputs, the callbacks or the exceptions of `execute`,
   which only gains the error logs above; the owners are discovered through the registry only
   (the executor never imports the adapter); a task that changes no registered state returns
   a pickled empty list of states; the hook costs, per task, one `mark` per registered owner
   (a frozen dataclass of six values for the recorder of the adapter) and the pickling of an empty list when
   nothing changed.
5. Imports in `callable_parallel_execution.py`: `enable_pickling_for_workers`,
   `export_worker_states`, `import_worker_states`, `mark_worker_states` and
   `rollback_worker_states` from `gemseo.core.parallel_execution.base_worker_state_owner`,
   one per line.
6. Tests: see Operations §5 (`tests/core/test_parallel_execution.py`).

## Norms

1. **File preamble**: LGPL header (pre-commit-inserted) and `from __future__ import
   annotations` first, in every touched or new file.
2. **Naming**: `get_sub_scenario_history_dataset`, `concatenate` — verb-first. `databases`,
   `database_file_paths`, `database_file_mtimes`, `input_data_history`, `executions_group`,
   `upper_level_designs_group` — noun-only, reserved for attributes/`ClassVar`s, consistent
   with `OptimizationDataset.design_group`.
3. **Imports**: one per line, `TYPE_CHECKING`-guarded where only used in annotations
   (`Path` and `Any` are runtime imports in `evaluation.py`, `Path` because it is
   instantiated and `Any` because it appears in a class-level annotation evaluated by the
   attribute docstring tooling).
4. **Docstrings**: Google convention, semantic line feeds (one sentence or long clause per
   line), mkdocs-style cross-references
   (`[Dataset][gemseo.dataset.dataset.Dataset]`, never Sphinx RST); every new method's
   docstring carries `Args:`, `Returns:` and, where applicable, `Raises:`. Inline code uses
   single backticks (`datasets`), never RST double backticks. A docstring that fits the line
   limit needs no `# noqa: E501`; do not add one pre-emptively.
5. **Error messages**: build into a local `msg` then `raise ValueError(msg)`, per repo
   convention (ruff `EM`); reuse the existing wording style of
   `get_sub_optimization_result`'s index-range error for the new method's own index check.
   When a type check must raise `ValueError` rather than `TypeError` to stay consistent with
   the other errors of the same method, silence the linter with `# noqa: TRY004` **and** a
   comment saying why — the suppression alone does not carry the intent.
6. **Worker-state protocol**: an object whose state mutated in a worker process must be
   reported to the calling process derives from the abstract `BaseWorkerStateOwner`, registers
   itself in its constructor and after unpickling (in `__setstate__`) and implements the three
   abstract methods. A class that has such a state holds an owner instead of deriving from it:
   the adapter holds an `ExecutionRecorder` and does not register itself. `mark_worker_state` takes a cheap mark at the start of
   a task. `export_worker_state(mark)` returns the delta since the mark, or `None`, and
   **rolls the object back to the mark**, so that a pool worker handling several tasks never
   exports the same state twice; `rollback_worker_state(mark)` does the same without
   computing the delta (by default it exports and drops), and is what the executor calls
   when a task fails, so a failed task reports nothing. The mark must cover everything that
   the rollback restores, counters included, with one length per collection if they can be
   misaligned. `import_worker_state(state)` is called in the calling
   process, in task-index order. The identifier is set once, pickled with the owner and
   therefore stable across `fork` and `spawn`; registering a `deepcopy` made in the same
   process, whose identifier is used by a live object, regenerates its identifier. The
   exported delta must be picklable: the recorder ships its databases as listener-free
   copies. An owner can skip, in `__getstate__`, the state that its worker copy does not
   need when `is_pickling_for_workers()` is true, resetting its counters to stay consistent
   with the emptied collections; a plain pickling keeps everything. An error of
   `import_worker_state` is logged by the executor, not raised. Nothing is imported with
   threads or with a single process.
7. **Settings/Pydantic**: no new Pydantic settings class is introduced by this feature —
   `BiLevel_Settings` is unchanged, so no new entry is needed in `.ruff.toml`'s
   `runtime-evaluated-base-classes`.
8. **Testing**: snapshot exception messages with `assert_exception`; compare arrays with
   `numpy.testing.assert_allclose` and write files through `tmp_wd`; prefer the smallest
   fixture that makes the expected values hand-computable (the `scenario` fixture in
   `tests/scenario/scenario_result/conftest.py`) over a Sobieski-scale problem, which would
   force approximate assertions; assert the logs with `caplog.record_tuples` (tuples
   `(logger name, level, message)`), not with `caplog.text` (except for a message that
   embeds a path); one behaviour per test (split a test that checks several); never pass `-n`
   together with `--snapshot-update`. The tests
   that really start worker processes are marked `skip_under_windows`, and those of the
   executor are run with both the `spawn` and, outside Windows, the `fork` start methods.
9. **Changelog**: user-visible net effect only, split by kind. At HEAD the fragments are
   `changelog/fragments/2067.added.md` (the worker-state protocol, i.e. the abstract base class
   and its module functions, and the two public counters of the adapter) and
   `changelog/fragments/2067.fixed.md` (the history of the sub-scenarios no longer lost in
   worker processes, the `None` sub-result after a parallel run, the failed task that adds
   no history, and the memory cost of the default `keep_opt_history=True` in parallel); there
   is no `changed` fragment, the file names and the negative-index `ValueError` being in
   `CHANGELOG.md` (release 7.0.0rc0, **Breaking change**) already. A new public attribute is user-visible and earns its own
   bullet; internal bookkeeping would not.

## Safeguards

1. **Functional constraints**
    - `get_sub_scenario_history_dataset(index)` returns a dataset with exactly
    `sum(len(db) for db in databases_or_reloaded_problems)` rows, and exactly the columns
    of the per-execution `to_dataset(opt_naming=True)` output plus `executions` (2 columns:
    `execution`, `sub_iteration`) and `upper_level_designs` (one column per component of
    every adapter input variable, in sorted variable-name order).
    - The returned object is a plain `Dataset`, never an `OptimizationDataset`: it stacks
    independent histories and carries no optimization metadata.
    - `execution` is 1-indexed and constant within a block; `sub_iteration` is 1-indexed and
    resets to 1 at the start of each block. Both counters share the same 1-based origin as
    `Database`'s own iteration numbering. `execution` counts adapter executions, which need
    not equal system-level iterations.
    - `upper_level_designs` values are broadcast identically across every row of a block —
    for `execution = e`, they must be byte-identical to
    `scenario_adapter.input_data_history[e - 1]`, not resampled, recomputed, or read from the
    system-level design history.
2. **Backward-compatibility constraints**
    - No change to the *meaning* of `databases`, `keep_databases`, `save_databases`,
    `keep_opt_history` or `save_opt_history`.
    - The bytes written under `save_databases=True` are still a bare `Database` dump.
    - Two deliberate exceptions (announced in `CHANGELOG.md`, release 7.0.0rc0, as **Breaking change** entries, not in a
    fragment of `changelog/fragments/`):
    the `BiLevel` file prefix now carries the
    sub-scenario index, so the names change from `{scenario_name}_{n}.h5` to
    `{scenario_name}_{index}_{n}.h5` (Operations §2), and
    `get_sub_optimization_result` raises `ValueError` for a negative index instead of
    returning `None` (Operations §4). The naming tests assert only existence under a prefix
    they pass in themselves, so neither exception breaks an existing assertion.
    - `BiLevelScenarioResult.get_top_optimization_result` is unchanged in signature and
    behavior. `get_sub_optimization_result` keeps its signature; it now picks the execution
    recorded when the system-level optimum was stored, where it previously raised
    `IndexError` or returned a result picked with a meaningless index once the executions
    drifted. It returns `None`, the documented "unavailable" answer it already had for the
    no-history case, only when no execution was made and retained in the main process (the
    executions of worker processes are never paired), when the index points at a
    `disciplines_as_sub_scenario` entry, when the adapter cache can hold several entries
    (neither `None` nor a `SimpleCache`), or when the HDF5 file saved for the execution at
    the optimum no longer exists (a warning is logged).
    - `Dataset.add_group` and every other existing `Dataset` method are unmodified;
    `Dataset.concatenate` is purely additive.
    - Every dataset produced before this story by `to_dataset` is unaffected — the new groups
    are only ever added to a dataset built specifically by the new method.
3. **Data and format constraints**
    - `Dataset.concatenate` raises `ValueError` rather than silently introducing `NaN` when
    input datasets do not share identical columns.
    - `execution`/`sub_iteration` columns are integer (`int64`), never float, so they are
    usable as groupby/join keys by the caller without a tolerance comparison.
    - `database_file_paths` entries are only ever appended, never removed or reordered
    (apart from the rollback of a worker's own copy, whose delta is imported in the main
    process), and always correspond 1:1 with a file that was actually written in a call to
    `_post_run`, in this process or in a worker process; a record whose file name was already
    written by another execution of the adapter is refused at import (`ValueError`, nothing
    is imported).
    They are absolute (`.resolve()`d at creation), so they survive the working-directory
    changes the directory manager performs during execution.
    - `database_file_mtimes` is aligned 1:1 with `database_file_paths` (appended right after
    `to_hdf`, in the same branch). A file overwritten after its execution, e.g. by another
    run with the same sub-scenario name and index in the same directory, makes
    `get_sub_scenario_history_dataset` and the `BiLevelScenarioResult` constructor raise a
    `ValueError`; they never return the history of another run, within the timestamp
    resolution of the filesystem (an overwrite made within it is not detected, as the
    docstrings state).
    - A file deleted after its execution (listed in `database_file_paths`) is a distinct
    case: `get_sub_optimization_result` returns `None` and a warning is logged ("The HDF5
    file %s does not exist anymore; its optimization history is no longer available."),
    whereas `get_sub_scenario_history_dataset` raises a `ValueError`, exactly: "The HDF5
    file of the execution {n} of the sub-scenario no longer exists; its optimization
    history is no longer available.", `n` being the 1-indexed execution number; the
    constructor never raises for it.
    - `input_data_history` entries are deep copies, never references into the adapter's live
    I/O data, which the next execution overwrites.
4. **Performance constraints**
    - `get_sub_scenario_history_dataset` performs no disk I/O when `scenario_adapter.databases`
    is non-empty (the in-memory path is checked first); the HDF5-reading path is only taken
    as a fallback.
    - The method is called on demand — the only cost added to the BiLevel execution loop
    itself is, per execution, a few `list.append`s plus one `deepcopy` of the adapter's input
    values (and one `stat` call when the file is saved). That deep copy is bounded by the adapter's input size, not by the sub-scenario's
    history length, and is only paid when a database is already being kept or saved.
    - No attempt is made to reduce the memory cost of `keep_opt_history` itself; the
    already-documented "very memory consuming" trade-off in `BiLevel_Settings` is
    unchanged and is not silently made worse by this feature in serial runs (it only exposes
    what was already being retained).
    - In worker processes, the default `keep_opt_history=True` now ships the databases of
    every task back to the main process, which costs memory and inter-process
    communication; this is the price of collecting the history and is documented in
    `BiLevel_Settings`, `bilevel.md`, the how-to and the tutorials, with the advice to use
    `keep_opt_history=False`, `save_opt_history=True` and `naming="UUID"` for large
    parallel runs, where only the input data and the file paths are sent back. The
    synchronization costs, per pool task, one mark per registered owner, a no-op export when
    nothing changed and the pickling of the (possibly empty) list of states.
    - The records of the main process are not pickled to start spawned or forkserver
    workers (`enable_pickling_for_workers` and `ExecutionRecorder.__getstate__`):
    a worker only reports the delta of its tasks, so the cost of starting a pool does not
    grow with the history already collected, which matters when a pool is created at each
    iteration of a system-level DOE.
5. **Integration constraints**
    - `databases`, `database_file_paths`, `database_file_mtimes` and `input_data_history`
    are index-aligned **by construction**, being appended in the same branches of the same
    `_post_run` call.
    The method asserts this with `strict=True` on the `zip` of `input_data_history` and the
    per-execution row counts rather than reconciling lengths defensively. No alignment is
    assumed or required between these lists and the system-level problem's own history —
    that assumption is exactly what the first design got wrong.
    - An adapter may legitimately run a different number of times than the system-level
    problem is evaluated (a skipped execution on a cache hit, or several runs per point).
    The history dataset stays correct in that case, because it never indexes into the
    system-level history; `get_sub_optimization_result` stays correct too, because it
    uses the pairing recorded by the formulation when each system-level iteration was
    stored, never a count or an input match. The exception is an adapter whose cache can
    hold several entries (`MEMORY_FULL`, HDF5 cache): it may serve an older execution
    without running `_post_run`, so the pairing is skipped and
    `get_sub_optimization_result` returns `None` rather than a wrong result.
    - An `index` pointing at a `disciplines_as_sub_scenario` entry is guarded.
    `formulation.scenario_adapters` concatenates the real adapters with those plain
    disciplines, so such an index is reachable. The `BiLevelScenarioResult` constructor
    reads the design spaces of the real adapters only
    (`scenario_adapters[: self.__n_scenario_adapters]`) and skips the disciplines,
    `get_sub_scenario_history_dataset` raises a `ValueError` ("The sub-scenario at index
    {index} is a discipline and has no optimization history.") and
    `get_sub_optimization_result` returns `None`.
    - Worker processes (a system-level DOE with `n_processes > 1`, or
    `parallel_scenarios=True` with `multithread_scenarios=False`) are supported: each pool
    task returns the records of its sub-scenario executions beside its output
    (Approach §9, Operations §7), and the main process appends them to the four lists of
    the adapter after `execute()`, in task-index order, also when a task re-raises; the
    states of the failed tasks are discarded (their records, unlike in a serial run, are not
    kept). A failure of the import, e.g. the `ValueError` of records writing the same HDF5
    file, is logged by the executor ("Failed to import the worker states."), the outputs are
    returned and these records are not imported. The rows of the history therefore follow the
    task (sample) order, which is the order of a serial run, and the lists, hence the
    history, keep accumulating across runs, serial then parallel in any order. Pool workers
    do not accumulate records, thanks to the rollback of the export. The `BiLevel_Settings`
    documentation of `keep_opt_history`, the `bilevel.md` page and the how-to carry a note
    (no longer a warning) saying so, with the memory advice of the Performance constraints.
    - When `keep_databases` or `save_databases` is on but the lists are still empty,
    `get_sub_scenario_history_dataset` raises a dedicated `ValueError`, exactly: "No
    sub-scenario history is available; the sub-scenario was not executed or its executions
    were not recorded in the main process, e.g. when they are submitted to a job
    scheduler.", rather than asking to enable an option that is already on. When neither is
    on, the message is "No sub-scenario history is available; enable keep_opt_history or
    save_opt_history on the BiLevel formulation."
    - With the `NUMBERED` naming under `spawn` or `forkserver`, the workers number their
    files from 1 and write the same files: `ExecutionRecorder.import_worker_state` raises a `ValueError`,
    exactly: "Several executions of the adapter wrote the same HDF5 files, named
    {pretty_repr(sorted names)}. This happens with the NUMBERED naming when the adapter is
    executed in worker processes, as each of them numbers its files from 1; use
    naming=NameGenerator.Naming.UUID instead.". The executor logs it and does not raise it.
    - The pairing of the executions with the system-level iterations remains a main-process
    feature: it uses `n_local_executions` and `last_local_execution_index`, which ignore the
    imported records, so `get_sub_optimization_result` returns `None` after a parallel run
    and the `BiLevelScenarioResult` constructor builds no sub-result for it.
6. **Known limitation to state, not to fix here**
    - Reconstructing the combined history purely from files on disk, without the original
    `BiLevelScenarioResult`/adapter objects in memory (e.g. in a separate later Python
    process that only has the `.h5` files), is out of scope: `database_file_paths` is an
    in-memory record populated by the adapter that wrote the files, not a persisted index.
    This limitation is written in `bilevel.md` (warning on the HDF5 files) and in the
    how-to; no changelog fragment or `CHANGELOG.md` entry carries it.
    - Other known limitations of the worker-state synchronization, stated in
    `bilevel.md` (note and warning) and in the how-to note, together with the limitation
    above: the executions submitted to a job scheduler are not recorded in the main
    process (the `ValueError` above); `MultiStart` and `MNBI`-based sub-scenarios are not
    covered; the pairing is not available in parallel; a task that fails in a worker adds
    no history, unlike a serial run; with the `NUMBERED` naming, workers started with
    `spawn` or `forkserver` (not `fork`) each number their files from 1 and write the same
    files, which the import detects (the records are not imported and the error is logged),
    so `UUID` must be used in parallel.
7. **Verification constraints**
    - All existing `tests/scenario/adapter/**`, `tests/dataset/**`,
    `tests/scenario/scenario_result/**` and `tests/formulation/test_bilevel.py` tests pass.
    - `uv run ruff check` and `uv run ruff format --check` are clean. `just check-typing`
    reports no error in any of the four touched modules; the recipe itself exits non-zero on
    85 pre-existing errors in 28 unrelated files, so it must be filtered to the touched paths
    rather than read as a pass/fail gate.
    - New tests cover, at minimum: the in-memory case, the on-disk case, the `ValueError` on
    missing history, the `ValueError`s on out-of-range and negative indices, the plain-`Dataset`
    return type, the skipped-execution case (both the history dataset staying correct and
    `get_sub_optimization_result` returning the sub-result at the optimum, whether the
    optimum comes before or after the drift), a cache hit followed by another coupling,
    a `BiLevelBCD` run, the row index of `Dataset.concatenate`, the negative index of
    `get_sub_optimization_result`, an adapter without inputs, the `ValueError` of
    executions not recorded in the main process, a non-numeric input value being recorded by
    the adapter, the parallel runs (system-level DOE with several processes in memory and on
    disk, `parallel_scenarios=True`, serial then parallel, pairing ignoring the imported
    records, `get_sub_optimization_result` being `None`), the worker-state protocol (the
    adapter's mark/export/rollback/import and counters, the duplicate HDF5 files, the
    lean pickling, the executor's task-order import without accumulation, with failed tasks,
    with re-raised exceptions, with unpicklable or unloadable states, with a failing import,
    with threads and with one process, the registry), a deleted HDF5 file (constructor and
    history dataset), the number of objective calls of the sub-result, and
    `Dataset.concatenate`'s own `ValueError`, `name`, `misc` and receiving-class
    behaviors, an overwritten HDF5 file (in the dataset method and in the constructor), the
    recorded `database_file_mtimes`, a multi-entry adapter cache giving `None`, and
    `disciplines_as_sub_scenario` (constructor, `None` sub-result and `ValueError` of the
    history dataset).
