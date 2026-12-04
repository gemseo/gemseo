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
#                        documentation
#        :author: Francois Gallard
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
#        :author: Pierre-Jean Barjhoux, Benoit Pauwels - MDOScenarioAdapter
#                                                        Jacobian computation
"""A discipline executing an evaluation scenario."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar

from numpy import clip

from gemseo.core._process_flow.base_process_flow import BaseProcessFlow
from gemseo.core.discipline import Discipline
from gemseo.core.discipline.process_discipline import ProcessDiscipline
from gemseo.scenario.adapter._execution_recorder import ExecutionRecorder
from gemseo.space._catalog_input import cast_property_values
from gemseo.space._catalog_input import get_catalog_input_values
from gemseo.space._catalog_input import get_catalog_variables
from gemseo.space._catalog_input import get_feeding_variable_names
from gemseo.space.variable.base_categorical import BaseCategoricalVariable
from gemseo.space.variable.numeric import BaseNumericVariable
from gemseo.util.discipline import update_default_input_values
from gemseo.util.logging import LoggingContext
from gemseo.util.name_generator import NameGenerator
from gemseo.util.string import pretty_repr

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Sequence

    from numpy import ndarray

    from gemseo.core._process_flow.execution_sequence.loop import LoopExecSequence
    from gemseo.core.discipline.base_discipline import BaseDiscipline
    from gemseo.core.problem.database import Database
    from gemseo.scenario.evaluation import EvaluationScenario
    from gemseo.util.typing import StrKeyMapping


class _ProcessFlow(BaseProcessFlow):
    """The process data and execution flow."""

    def get_execution_flow(self) -> LoopExecSequence:  # noqa: D102
        return self._node.scenario.get_process_flow().get_execution_flow()

    def get_disciplines_in_data_flow(self) -> list[BaseDiscipline]:
        """Return the disciplines that must be shown as blocks in the XDSM.

        By default, only the discipline itself is shown.
        This function can be differently implemented for any type of inherited
        discipline.

        Returns:
            The disciplines shown in the XDSM chain.
        """
        return [self._node]


class EvaluationScenarioAdapter(ProcessDiscipline):
    """A discipline executing an evaluation scenario.

    Its execution is in three stages:

    1. update the default input data of the top-level disciplines of the formulation
       from its own input data,
    2. execute the scenario,
    3. update its output data from the output data of the top-level disciplines.

    The output data are those of the last design point evaluated by the scenario,
    e.g. the last sample of a DOE algorithm.

    This adapter has no analytic Jacobian,
    as an [EvaluationProblem][gemseo.core.problem.evaluation.EvaluationProblem]
    has no optimum with respect to which differentiate.
    Use [MDOScenarioAdapter][gemseo.scenario.adapter.mdo.MDOScenarioAdapter]
    to adapt a scenario solving an
    [OptimizationProblem][gemseo.optimization.problem.OptimizationProblem],
    e.g. an [MDOScenario][gemseo.scenario.mdo.MDOScenario],
    and get its optimum, its Lagrange multipliers and its post-optimal Jacobian.
    """

    keep_databases: bool
    """Whether to keep copies of the database of the scenario after each execution."""

    save_databases: bool
    """Whether to save the database of the scenario after each execution."""

    scenario: EvaluationScenario
    """The scenario to be adapted."""

    _process_flow_class: ClassVar[type[BaseProcessFlow]] = _ProcessFlow

    lower_bnd_suffix: ClassVar[str] = "_lower_bnd"
    upper_bnd_suffix: ClassVar[str] = "_upper_bnd"

    default_database_file_prefix: ClassVar[str] = "database"
    """The default file prefix for the databases to be exported."""

    _attr_not_to_serialize: ClassVar[set[str]] = (
        Discipline._attr_not_to_serialize.union([
            "_EvaluationScenarioAdapter__name_generator"
        ])
    )

    _catalog_input_names: tuple[str, ...]
    """The names of the inputs that are catalog variables.

    Their values are labels,
    so they are not differentiable.
    """

    _property_output_names: tuple[str, ...]
    """The names of the outputs that are properties of catalog variables.

    These numerical properties are neither design variables
    nor outputs of the top-level disciplines.
    Their values are those of the current alternatives.
    """

    __execution_recorder: ExecutionRecorder
    """The recorder of the executions, which synchronizes them from the workers."""

    _reset_x0_before_exec: bool
    """Whether to reset the current value of the design space before execution.

    It is reset to the value it had when the problem of the scenario was created.
    """

    _set_bounds_before_exec: bool
    """Whether to set the bounds of the design space from the input data."""

    _set_x0_before_exec: bool
    """Whether to set the current value of the design space from the input data."""

    __name_generator: NameGenerator
    """A name generator used to get unique file names when exporting databases."""

    __naming: NameGenerator.Naming
    """The way of naming the files when exporting databases."""

    __scenario_log_level: int | None
    """The level of the root logger during the scenario execution.

    If `None`, do not change the level of the root logger.
    """

    def __init__(
        self,
        scenario: EvaluationScenario,
        input_names: Sequence[str],
        output_names: Sequence[str],
        reset_x0_before_exec: bool = False,
        set_x0_before_exec: bool = False,
        set_bounds_before_exec: bool = False,
        name: str = "",
        keep_databases: bool = False,
        save_databases: bool = False,
        database_file_prefix: str = "",
        scenario_log_level: int | None = None,
        naming: NameGenerator.Naming = NameGenerator.Naming.NUMBERED,
    ) -> None:
        """
        Args:
            scenario: The scenario to adapt.
            input_names: The names of the inputs of the top-level disciplines
                to overload before executing the scenario.
                These are the adapter's input variables.
                A catalog variable feeding these disciplines
                through its properties can also be an input; its value is a label.
            output_names: The names of the outputs of the top-level disciplines
                to get after executing the scenario.
                These are the adapter's output variables.
                The design variables and the numerical properties
                of the catalog variables can also be outputs.
            reset_x0_before_exec: Whether to reset the current value
                of the design space of the scenario before executing it,
                to the value it had when the problem of the scenario was created.
            set_x0_before_exec: Whether to set the current value
                of the design space of the scenario before executing it,
                from the input data of this adapter.
                The design variables that are not inputs of this adapter
                keep their current value,
                projected into the bounds set with `set_bounds_before_exec`.
                This is useful for multi-start optimization.
            set_bounds_before_exec: Whether to set the bounds
                of the design space of the scenario before executing it,
                from the input data of this adapter.
                This is useful for trust regions.
            name: The name of the scenario adapter.
                If empty,
                use the name of the scenario adapter suffixed by `"_adapter"`.
            keep_databases: Whether to keep copies
                of the database of the scenario after each execution.
                Depending on the size of the databases
                and the number of consecutive executions,
                this can be very memory consuming.
                When the adapter is executed in worker processes,
                the kept databases are sent back to the main process;
                for large runs, set this argument to `False`
                and use `save_databases` with `naming=UUID` instead.
            save_databases: Whether to save the database of the scenario
                to an HDF5 file after each execution.
                When the adapter is executed in worker processes,
                `naming` must be `UUID`.
            database_file_prefix: The base name for the databases to be exported.
                The full names of the databases are built from
                the provided base name suffixed by `"_identifier.h5"`
                where `identifier` is replaced by an identifier according to the
                `naming` convention.
                If empty, use
                [default_database_file_prefix][gemseo.scenario.adapter.evaluation.EvaluationScenarioAdapter.default_database_file_prefix].
            scenario_log_level: The level of the root logger
                during the scenario execution.
                If `None`, do not change the level of the root logger.
            naming: The way of naming the database files.
                When the adapter will be executed in parallel, this method shall be set
                to `UUID` because this method is multiprocess-safe.
                With `NUMBERED` and the spawn or forkserver start method,
                the worker processes number their files from 1
                and write the same files,
                which is detected when their records are sent back
                to the main process.

        Raises:
            ValueError: If both `reset_x0_before_exec` and `set_x0_before_exec`
                are `True`.
        """  # noqa: D205, D212, D415
        if reset_x0_before_exec and set_x0_before_exec:
            msg = (
                "The options reset_x0_before_exec and set_x0_before_exec "
                f"of {type(self).__name__} cannot both be True."
            )
            raise ValueError(msg)
        self.scenario = scenario
        self._set_x0_before_exec = set_x0_before_exec
        self._set_bounds_before_exec = set_bounds_before_exec
        self._input_names = input_names
        self._output_names = output_names
        self._reset_x0_before_exec = reset_x0_before_exec
        self.__naming = naming
        self.keep_databases = keep_databases
        self.save_databases = save_databases
        self.__execution_recorder = ExecutionRecorder()
        self.__database_file_prefix = (
            database_file_prefix or self.default_database_file_prefix
        )
        super().__init__((), name=name or f"{scenario.name}_adapter")

        self._update_grammars()
        self._dv_in_names = None
        if set_x0_before_exec:
            self._dv_in_names = list(
                set(self._input_names).intersection(self.scenario.design_space)
            )

        # Set the initial bounds as default bounds
        self._bound_names = []
        design_space = scenario.design_space
        if set_bounds_before_exec:
            defaults = self.io.input_grammar.defaults
            for bounds, suffix in [
                (
                    design_space.get_lower_bounds(as_dict=True),
                    self.lower_bnd_suffix,
                ),
                (
                    design_space.get_upper_bounds(as_dict=True),
                    self.upper_bnd_suffix,
                ),
            ]:
                # A variable without bounds, e.g. a categorical one,
                # is left out of the dictionary of bounds.
                bounds = {f"{name}{suffix}": val for name, val in bounds.items()}
                defaults.update(bounds)
                self._bound_names.extend(bounds.keys())

        # Optimization functions are redefined at each run
        # since default inputs of top
        # level discipline change
        # History must be erased otherwise the wrong values are retrieved
        # between two runs
        scenario.clear_database_before_execute = True
        self.__scenario_log_level = scenario_log_level
        self._init_shared_memory_attrs_after()

    def _update_grammars(self) -> None:
        """Update the input and output grammars.

        A catalog variable can be an input when it feeds the top-level disciplines
        through its numerical properties; its input value is a label.
        A numerical property of a catalog variable can be an output.

        Raises:
            ValueError: Either if a specified input is missing from the input grammar,
                if a specified output is missing from the output grammar
                or if a specified output is a property of several catalog variables.
        """
        formulation = self.scenario.formulation
        design_space = formulation.problem.design_space
        input_grammar = self.io.input_grammar
        output_grammar = self.io.output_grammar
        top_level_output_names = set()
        for discipline in formulation.get_top_level_disciplines():
            input_grammar.update(
                discipline.io.input_grammar, allow_namespace_nesting=True
            )
            output_grammar.update(
                discipline.io.output_grammar, allow_namespace_nesting=True
            )
            top_level_output_names.update(discipline.io.output_grammar)
            # The output may also be the optimum value of the design
            # variables, so the output grammar may contain inputs
            # of the disciplines. All grammars are filtered just after
            # this loop
            output_grammar.update(
                discipline.io.input_grammar, allow_namespace_nesting=True
            )
            input_grammar.defaults.update(discipline.io.input_grammar.defaults)

        catalog_input_names = self._catalog_input_names = get_feeding_variable_names(
            {
                name: design_space.variables[name]
                for name in self._input_names
                if name not in input_grammar and name in design_space
            },
            input_grammar,
        )
        if catalog_input_names:
            catalog_grammar = input_grammar.__class__("catalogs")
            catalog_grammar.update_from_types(dict.fromkeys(catalog_input_names, str))
            input_grammar.update(catalog_grammar)
            reference_value = design_space.reference_value
            input_grammar.defaults.update({
                name: input_grammar.data_converter.convert_array_to_value(
                    name, reference_value[name]
                )
                for name in catalog_input_names
                if name in reference_value
            })

        try:
            input_grammar.restrict_to(self._input_names)
        except KeyError:
            missing_inputs = set(self._input_names).difference(input_grammar)
            if missing_inputs:
                msg = (
                    "Cannot compute inputs from scenarios: "
                    f"{pretty_repr(missing_inputs)}."
                )
                raise ValueError(msg) from None

        # Add the design variables bounds to the input grammar
        if self._set_bounds_before_exec:
            design_space = self.scenario.design_space
            current_value = design_space.get_current_value(as_dict=True)
            bounds_grammar = input_grammar.__class__("bounds")
            bounds_grammar.update_from_data({
                variable_name + suffix: variable_value
                for variable_name, variable_value in current_value.items()
                if isinstance(
                    design_space.variables[variable_name], BaseNumericVariable
                )
                for suffix in {
                    self.lower_bnd_suffix,
                    self.upper_bnd_suffix,
                }
            })
            input_grammar.update(bounds_grammar)

        property_to_variable_names: dict[str, list[str]] = {}
        for variable_name, variable in get_catalog_variables(
            design_space.variables
        ).items():
            for property_name in variable.catalog.numerical_property_names:
                property_to_variable_names.setdefault(property_name, []).append(
                    variable_name
                )

        property_output_names = tuple(
            name
            for name in self._output_names
            if name in property_to_variable_names
            and name not in design_space
            and name not in top_level_output_names
        )
        conflicts = [
            f"the output '{name}' is a property of the catalog variables "
            f"{pretty_repr(property_to_variable_names[name], sort=False)}"
            for name in property_output_names
            if len(property_to_variable_names[name]) > 1
        ]
        if conflicts:
            msg = (
                "An output must be a property of a single catalog variable; "
                f"{'; '.join(conflicts)}."
            )
            raise ValueError(msg)

        self._property_output_names = property_output_names
        # If a design variable or a catalog property
        # is not an input of the top-level disciplines:
        missing_outputs = set(self._output_names).difference(output_grammar)
        if missing_outputs:
            missing_design_variables = set(missing_outputs).intersection({
                *design_space,
                *self._property_output_names,
            })
            if missing_design_variables:
                dv_grammar = output_grammar.__class__("dvs")
                dv_grammar.update_from_names(missing_design_variables)
                output_grammar.update(dv_grammar)

        try:
            output_grammar.restrict_to(self._output_names)
        except KeyError:
            missing_outputs = set(self._output_names).difference(output_grammar)
            if missing_outputs:
                msg = (
                    "Cannot compute outputs from scenarios: "
                    f"{pretty_repr(missing_outputs)}."
                )
                raise ValueError(msg) from None

    def _init_shared_memory_attrs_after(self) -> None:
        self.__name_generator = NameGenerator(naming=self.__naming)

    @property
    def databases(self) -> list[Database]:
        """The copies of the scenario databases after execution.

        When the adapter is executed in worker processes,
        e.g. by a DOE with several processes,
        the copies made by the workers are sent back to the main process
        and appended after the parallel execution, in the order of the tasks.
        A task that fails in a worker process adds no record:
        the executions that it made before failing are discarded,
        unlike in a serial run.
        """
        return self.__execution_recorder.databases

    @property
    def database_file_paths(self) -> list[Path]:
        """The paths of the HDF5 files exported after each execution, in order.

        When the adapter is executed in worker processes,
        e.g. by a DOE with several processes,
        the paths of the files exported by the workers
        are appended after the parallel execution, in the order of the tasks.
        """
        return self.__execution_recorder.database_file_paths

    @property
    def database_file_mtimes(self) -> list[int]:
        """The modification times (ns) of the HDF5 files right after their export.

        Aligned with `database_file_paths`.
        They make it possible to detect that a file was overwritten afterwards,
        e.g. by another adapter exporting to the same path.
        This detection relies on the timestamp resolution of the filesystem
        and can miss an overwrite made within this resolution,
        e.g. 2 s on FAT, 1 s on HFS+ and ext3, or coarser on some network mounts.
        When the adapter is executed in worker processes,
        the modification times recorded by the workers
        are appended after the parallel execution, in the order of the tasks.
        """
        return self.__execution_recorder.database_file_mtimes

    @property
    def input_data_history(self) -> list[dict[str, Any]]:
        """The input values of each execution, in execution order.

        This is appended to whenever a database is kept or saved,
        so it is aligned by construction
        with `databases` and with `database_file_paths`.
        When the adapter is executed in worker processes,
        e.g. by a DOE with several processes,
        the records made by the workers are appended after the parallel execution,
        in the order of the tasks.
        A task that fails in a worker process adds no record:
        the executions that it made before failing are discarded,
        unlike in a serial run.
        """
        return self.__execution_recorder.input_data_history

    @property
    def n_local_executions(self) -> int:
        """The number of executions recorded by this adapter in the current process.

        It counts the records of `input_data_history`
        made by the executions of this process;
        the records received from worker processes are not counted.
        """
        return self.__execution_recorder.n_local_executions

    @property
    def last_local_execution_index(self) -> int | None:
        """The index in `input_data_history` of the last execution of this process.

        It is `None` as long as no execution was recorded in this process.
        The records received from worker processes do not change it.
        """
        return self.__execution_recorder.last_local_execution_index

    def __setstate__(self, state: StrKeyMapping) -> None:
        # Name mangling uses the class defining the attribute,
        # not the class of the instance, so derived classes share this key.
        recorder_key = f"_{EvaluationScenarioAdapter.__name__}__execution_recorder"
        if recorder_key not in state:
            # The adapters pickled before the extraction of the recorder
            # store the records as plain attributes.
            state = dict(state)
            recorder = ExecutionRecorder()
            recorder.databases = state.pop("databases", [])
            recorder.database_file_paths = state.pop("database_file_paths", [])
            recorder.database_file_mtimes = state.pop("database_file_mtimes", [])
            recorder.input_data_history = state.pop("input_data_history", [])
            recorder.n_local_executions = state.pop("n_local_executions", 0)
            recorder.last_local_execution_index = state.pop(
                "last_local_execution_index", None
            )
            state[recorder_key] = recorder

        super().__setstate__(state)

    def _execute(self) -> None:
        self._pre_run()
        with LoggingContext(level=self.__scenario_log_level):
            self.scenario.execute()
        self._post_run()

    def _pre_run(self) -> None:
        """Pre-run the scenario."""
        # Adapter inputs and any previously-set outputs may both be needed here.
        data = self.io.get_merged_data()
        design_space = self.scenario.formulation.problem.design_space

        # Update the top level discipline default inputs with adapter inputs
        # This is the key role of the adapter
        update_default_input_values(
            self.scenario.formulation.get_top_level_disciplines(),
            data,
            self._input_names,
        )

        self._reset_problem()

        # Set the bounds of the sub-scenario
        if self._set_bounds_before_exec:
            lower_bound_suffix = self.lower_bnd_suffix
            upper_bound_suffix = self.upper_bnd_suffix
            for name, variable in design_space.variables.items():
                # A variable without bounds, e.g. a categorical one, is skipped.
                if not isinstance(variable, BaseNumericVariable):
                    continue

                design_space.set_lower_bound(name, data[f"{name}{lower_bound_suffix}"])
                design_space.set_upper_bound(name, data[f"{name}{upper_bound_suffix}"])

        # Set the starting point of the sub scenario with current dv names
        if self._set_x0_before_exec:
            dv_values = {dv_name: data[dv_name] for dv_name in self._dv_in_names}
            if dv_values:
                # The design variables that are not inputs keep their current value,
                # projected into the bounds as these may have just been set.
                # A variable without bounds, e.g. a categorical one,
                # has no bounds to project into.
                variables = design_space.variables
                dv_values = {
                    **{
                        name: clip(
                            value,
                            variables[name].lower_bound,
                            variables[name].upper_bound,
                        )
                        if isinstance(variables[name], BaseNumericVariable)
                        else value
                        for name, value in design_space.get_current_value(
                            as_dict=True
                        ).items()
                    },
                    **dv_values,
                }
            design_space.set_current_value(dv_values)

    def _reset_problem(self) -> None:
        """Reset the problem attached to the scenario."""
        self.scenario.formulation.problem.reset(
            input_space=self._reset_x0_before_exec, database=False
        )

    def _post_run(self) -> None:
        """Post-process the scenario."""
        database = self.scenario.formulation.problem.database
        if self.keep_databases or self.save_databases:
            # Record the input values of this execution
            # so that the kept and saved databases can be labelled afterwards.
            data = self.io.get_merged_data()
            input_data = {
                input_name: deepcopy(data[input_name])
                for input_name in self._input_names
            }
            database_copy = deepcopy(database) if self.keep_databases else None
            file_path = None
            if self.save_databases:
                # The directory manager changes the current directory during
                # execution, hence the path is resolved before being used and stored.
                file_path = Path(
                    f"{self.__database_file_prefix}_{self.__name_generator.generate_name()}.h5"
                ).resolve()
                database.to_hdf(file_path)

            self.__execution_recorder.record_execution(
                input_data, database_copy, file_path
            )

        self._evaluate_design_point_of_interest()
        self._retrieve_top_level_outputs()

    def _evaluate_design_point_of_interest(self) -> None:
        """Evaluate the functions of the problem at the design point of interest.

        An evaluation problem has no optimum;
        the design point of interest is the last one evaluated by the scenario,
        which is set as the current value of the design space.

        The only functions of an evaluation problem are its observables;
        they must be evaluated even though the design point is the last one evaluated,
        as a parallel DOE evaluates the samples in sub-processes
        and so leaves the disciplines of this process without their data.
        """
        problem = self.scenario.formulation.problem
        design_point = problem.database.get_x_vect(-1)
        problem.design_space.set_current_value(design_point)
        self._evaluate_functions(design_point, ())

    def _evaluate_functions(
        self,
        design_point: ndarray,
        observable_names: Iterable[str] | None,
    ) -> None:
        """Evaluate the functions of the problem at a design point.

        This re-executes all the disciplines and so provides them with the right data.

        Args:
            design_point: The design point at which to evaluate the functions.
            observable_names: The names of the observables to be evaluated.
                If empty, evaluate all the observables.
                If `None`, do not evaluate any observable.
        """
        problem = self.scenario.formulation.problem
        output_functions, jacobian_functions = problem.get_functions(
            no_db_no_norm=True, observable_names=observable_names
        )
        problem.evaluate_functions(
            input_value=design_point,
            input_value_is_normalized=False,
            output_functions=output_functions or None,
            jacobian_functions=jacobian_functions or None,
        )

    def _retrieve_top_level_outputs(self) -> None:
        """Retrieve the top-level outputs.

        This method overwrites the adapter outputs with the top-level discipline outputs
        and the current design values,
        using the labels of the categorical variables
        and the properties of the current alternatives of the catalog variables.
        """
        data = self.io.output_data
        formulation = self.scenario.formulation
        top_level_disciplines = formulation.get_top_level_disciplines()
        design_space = formulation.problem.design_space
        current_value = design_space.get_current_value(as_dict=True)
        data_converter = self.io.output_grammar.data_converter
        for name, value in current_value.items():
            variable = design_space.variables[name]
            if name in self._output_names and isinstance(
                variable, BaseCategoricalVariable
            ):
                current_value[name] = data_converter.convert_array_to_value(
                    name, variable.decode(value)
                )

        if self._property_output_names:
            output_grammar = self.io.output_grammar
            current_value.update({
                name: data_converter.convert_array_to_value(
                    name, cast_property_values(name, value, output_grammar)
                )
                for name, value in get_catalog_input_values(
                    design_space, self._property_output_names
                ).items()
            })

        for output_name in self._output_names:
            for discipline in top_level_disciplines:
                if (
                    output_name in discipline.io.output_grammar
                    and output_name not in current_value
                ):
                    data[output_name] = discipline.io.output_data[output_name]

            if (output_value := current_value.get(output_name)) is not None:
                data[output_name] = output_value

    def _compute_jacobian(
        self,
        input_names: Iterable[str] = (),
        output_names: Iterable[str] = (),
    ) -> None:
        """Raise an error, as this adapter has no analytic Jacobian.

        Args:
            input_names: The names of the inputs
                with respect to which to differentiate the outputs.
            output_names: The names of the outputs to be differentiated.

        Raises:
            NotImplementedError: When called,
                as the scenario has no optimum with respect to which differentiate.
        """
        msg = (
            f"{type(self).__name__} has no analytic Jacobian; "
            "use MDOScenarioAdapter to adapt a scenario "
            "solving an OptimizationProblem, e.g. an MDOScenario."
        )
        raise NotImplementedError(msg)

    def add_outputs(
        self,
        output_names: Iterable[str],
    ) -> None:
        """Add outputs to the scenario adapter.

        Args:
            output_names: The names of the outputs to be added.
        """
        names_to_add = [name for name in output_names if name not in self._output_names]
        self._output_names.extend(names_to_add)
        self._update_grammars()
