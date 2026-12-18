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
"""Scenario for evaluating disciplinary outputs from disciplinary inputs."""

from __future__ import annotations

import inspect
import logging
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar
from typing import Generic
from typing import TypeVar

from numpy import array
from numpy import complex128
from numpy import float64
from numpy import ndarray

from gemseo.core._base_monitored_process import BaseMonitoredProcess
from gemseo.core._process_flow.base_process_flow import BaseProcessFlow
from gemseo.core._process_flow.execution_sequence.loop import LoopExecSequence
from gemseo.core._process_flow.execution_sequence.parallel import ParallelExecSequence
from gemseo.core._process_flow.execution_sequence.sequential import (
    SequentialExecSequence,
)
from gemseo.core.discipline.execution_statistics import ExecutionStatistics
from gemseo.core.problem.evaluation import EvaluationProblem
from gemseo.doe.core.base_doe_settings import BaseDOESettings
from gemseo.doe.factory import DOELibraryFactory
from gemseo.formulation.factory import mdo_formulation_factory
from gemseo.formulation.mdf_settings import MDF_Settings
from gemseo.scenario.backup_settings import BackupSettings
from gemseo.util.constant import read_only_empty_dict
from gemseo.util.discipline import get_all_outputs
from gemseo.util.discipline import get_sub_disciplines
from gemseo.util.discipline import update_default_input_values
from gemseo.util.string import MultiLineString
from gemseo.util.string import convert_strings_to_iterable
from gemseo.util.string import pretty_str

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Sequence

    from gemseo.core.algorithm.base_algorithm_factory import BaseAlgorithmFactory
    from gemseo.core.algorithm.base_driver_settings import BaseDriverSettings
    from gemseo.core.algorithm.factory import DriverLibraryFactory
    from gemseo.core.discipline.base_discipline import BaseDiscipline
    from gemseo.core.function.array_function import ArrayFunction
    from gemseo.dataset.dataset import Dataset
    from gemseo.doe.core.base_doe_library import BaseDOELibrary
    from gemseo.formulation.core.base import BaseFormulation
    from gemseo.formulation.core.base_settings import BaseFormulationSettings
    from gemseo.formulation.factory import MDOFormulationFactory
    from gemseo.space.base import BaseVariableSpace
    from gemseo.util.typing import RealArray
    from gemseo.util.typing import StrKeyMapping
    from gemseo.util.typing import StrPath
    from gemseo.util.xdsm.xdsm import XDSM

logger = logging.getLogger(__name__)


class _ScenarioProcessFlow(BaseProcessFlow):
    """The process data and execution flow."""

    def get_data_flow(  # noqa:D102
        self,
    ) -> list[tuple[BaseDiscipline, BaseDiscipline, list[str]]]:
        top_level_discs = self._node.formulation.get_top_level_disciplines()
        if len(top_level_discs) == 1:
            return top_level_discs[0].get_process_flow().get_data_flow()
        data_flow = []
        for disc in top_level_discs:
            data_flow.extend(disc.get_process_flow().get_data_flow())
        return data_flow

    def get_execution_flow(self) -> LoopExecSequence:  # noqa:D102
        top_level_discs = self._node.formulation.get_top_level_disciplines()
        sequence = (
            SequentialExecSequence()
            if len(top_level_discs) == 1
            else ParallelExecSequence()
        )
        for disc in top_level_discs:
            sequence.extend(disc.get_process_flow().get_execution_flow())
        return LoopExecSequence(self._node, sequence)

    def get_disciplines_in_data_flow(self) -> list[BaseDiscipline]:
        return [self._node]


_SpaceT = TypeVar("_SpaceT", bound="BaseVariableSpace")


class EvaluationScenario(BaseMonitoredProcess, Generic[_SpaceT]):
    """Scenario for evaluating disciplinary outputs from disciplinary inputs.

    The outputs of interest are declared as observables
    using the
    [add_observable()][gemseo.scenario.evaluation.EvaluationScenario.add_observable]
    method.
    These observables are attached to
    an [EvaluationProblem][gemseo.core.problem.evaluation.EvaluationProblem],
    built over the space of variables
    that is passed at instantiation,
    either a [DesignSpace][gemseo.space.design.DesignSpace]
    or a [RandomSpace][gemseo.space.random.RandomSpace].
    """

    _algo_factory_class: ClassVar[type[DriverLibraryFactory]] = DOELibraryFactory
    """The type of algorithm factory."""

    _algo_factory: BaseAlgorithmFactory
    """The algorithm factory."""

    clear_database_before_execute: bool
    """Whether to clear the database before execute."""

    DifferentiationMethod = EvaluationProblem.DifferentiationMethod
    """The enumeration of differentiation methods."""

    _evaluation_problem_class: type[EvaluationProblem[Any]] = EvaluationProblem
    """The type of evaluation problem."""

    _execution_result: Any
    """The result of the last execution."""

    _formulation_factory: ClassVar[MDOFormulationFactory] = mdo_formulation_factory
    """The factory of MDO formulations."""

    formulation: BaseFormulation[Any, _SpaceT]
    """The MDO formulation."""

    _backup_evaluations: bool
    """Whether to back-up evaluations during the execution."""

    _backup_file_path: Path
    """The path of the backup file, an HDF5 file."""

    _process_flow_class: ClassVar[type[BaseProcessFlow]] = _ScenarioProcessFlow

    _algorithm_settings: BaseDriverSettings | None
    """The algorithm settings once they have been specified."""

    def __init__(
        self,
        disciplines: Sequence[BaseDiscipline],
        input_space: _SpaceT,
        name: str = "",
        formulation_settings: BaseFormulationSettings | None = None,
        default_input_data: StrKeyMapping = read_only_empty_dict,
    ) -> None:
        """
        Args:
            disciplines: The disciplines.
            input_space: The input space on which to evaluate the disciplines,
                either a [DesignSpace][gemseo.space.design.DesignSpace]
                or a [RandomSpace][gemseo.space.random.RandomSpace];
                it is used as is,
                so `scenario.input_space` is the space that was passed.
            name: The name to be given to the scenario.
                If empty, use the name of the class.
            formulation_settings: The MDO formulation settings
                to generate the multidisciplinary evaluation process.
                If `None`,
                use [MDF_Settings][gemseo.formulation.mdf_settings.MDF_Settings].
            default_input_data: Some default input data of the disciplines.
                A scenario operates on an input space
                composed of certain input variables from various disciplines.
                This argument allows to change the values of other input variables.
        """  # noqa: D205, D212
        super().__init__(name)
        # TODO: replace by self._algo_factory = self._algo_factory_class(use_cache=True)
        # once MR 2434 has been merged.
        func = self._algo_factory_class
        kwargs = (
            {"use_cache": True}
            if "use_cache" in inspect.signature(func).parameters
            else {}
        )
        self._algo_factory = func(**kwargs)
        self.clear_database_before_execute = False
        self._execution_result = None
        self._backup_evaluations = False
        self._backup_file_path = Path()
        self._algorithm_settings = None
        if formulation_settings is None:
            formulation_settings = MDF_Settings()

        if default_input_data:
            update_default_input_values(disciplines, default_input_data)

        evaluation_problem = self._evaluation_problem_class(input_space)
        self.formulation = self._formulation_factory.create(
            formulation_settings.target_class_name,
            evaluation_problem,
            disciplines,
            settings=formulation_settings,
        )
        evaluation_problem.database.name = self.name
        for constraint in self.formulation.extra_constraint_functions:
            self._add_extra_constraint(constraint)

    def _add_extra_constraint(self, constraint: ArrayFunction) -> None:
        """Add an extra constraint as observable.

        An extra constraint is a constraint that is automatically
        built by the formulation (e.g. consistency constraints in IDF).
        In case of an `EvaluationScenario`,
        these extra constraints are transformed to observables.

        Args:
            constraint: The extra constraint.
        """
        self.formulation.problem.add_observable(constraint)

    @property
    def disciplines(self) -> tuple[BaseDiscipline, ...]:
        """The disciplines."""
        return self.formulation.disciplines

    @property
    def input_space(self) -> _SpaceT:
        """The input space on which the disciplines are evaluated."""
        return self.formulation.problem.input_space

    def add_observable(
        self,
        output_names: str | Iterable[str],
        observable_name: str = "",
        discipline: BaseDiscipline | None = None,
    ) -> None:
        """Add output variables to be observed.

        Args:
            output_names: The names of the outputs.
                If multiple names are passed,
                the observable will be a vector
                and a single top-level discipline must provide all outputs.
            observable_name: The name of the observable to be stored.
            discipline: The discipline used to build the observable function.
                If `None`, detect the discipline from the top-level disciplines.
        """  # noqa: D205, D212
        output_names = convert_strings_to_iterable(output_names)

        self.formulation.add_observable(output_names, observable_name, discipline)

    @property
    def formulation_name(self) -> str:
        """The name of the MDO formulation."""
        return self.formulation.__class__.__name__

    def set_differentiation_method(
        self,
        method: EvaluationProblem.DifferentiationMethod = EvaluationProblem.DifferentiationMethod.USER,  # noqa: E501
        step: float = 1e-6,
        cast_default_inputs_to_complex: bool = False,
    ) -> None:
        """Set the differentiation method for computing the Jacobian.

        When the selected method to differentiate the process is `complex_step`,
        the [DesignSpace][gemseo.space.design.DesignSpace] current value
        will be cast to `complex128`,
        so that the normalization does not drop the imaginary part
        of a perturbed input value;
        a [RandomSpace][gemseo.space.random.RandomSpace] has no current value,
        hence nothing to cast,
        and cannot be normalized.
        In both cases,
        the perturbations are applied to the input values passed by the driver.
        Additionally, if the option `cast_default_inputs_to_complex` is `True`,
        the default inputs of the scenario's disciplines will be cast as well provided
        that they are `ndarray` with `dtype` `float64`.

        Args:
            method: The differentiation method.
            step: The finite difference step.
            cast_default_inputs_to_complex: Whether to cast all float default inputs
                of the scenario's disciplines if the selected method is
                `"complex_step"`.
        """
        if method == self.DifferentiationMethod.COMPLEX_STEP:
            # Casting the current value makes the dtype of the normalization
            # complex, so that the imaginary part of a perturbation is not dropped;
            # a space defining no current value has nothing to cast.
            self.formulation.problem.input_space._to_complex()

            if cast_default_inputs_to_complex:
                self.__cast_default_inputs_to_complex()

        self.formulation.problem.differentiation_method = method
        self.formulation.problem.differentiation_step = step

    def __cast_default_inputs_to_complex(self) -> None:
        """Cast the float default inputs of all disciplines to complex."""
        for discipline in get_sub_disciplines(
            self.formulation.disciplines, recursive=True
        ):
            defaults = discipline.io.input_grammar.defaults
            for key, value in defaults.items():
                if isinstance(value, ndarray) and value.dtype == float64:
                    defaults[key] = array(value, dtype=complex128)

    def to_dataset(
        self,
        name: str = "",
        categorize: bool = True,
        export_gradients: bool = False,
    ) -> Dataset:
        """Export the database of the evaluation problem to a dataset.

        Args:
            name: The name to be given to the dataset.
                If empty, use the name of the database.
            categorize: Whether to distinguish
                between the different groups of variables.
                Otherwise, put all the variables in the same group.
            export_gradients: Whether to export the gradients of the functions
                if the latter are available in the database.

        Returns:
            The dataset.
        """
        dataset = self.formulation.problem.to_dataset(
            name=name,
            categorize=categorize,
            export_gradients=export_gradients,
            input_values=self._get_input_values(),
        )
        dataset.misc["execution_result"] = self._execution_result
        return dataset

    def _get_input_values(self) -> Iterable[RealArray]:
        """Return the input values for exporting the database into a dataset.

        Returns:
            The input values.
        """
        if isinstance(self._algorithm_settings, BaseDOESettings):
            # The algo is not instantiated again since it is in the factory cache.
            algo = self._algo_factory.create(self._algorithm_settings.target_class_name)
            algo: BaseDOELibrary
            return algo._database_samples

        return ()

    def set_algorithm(self, algorithm_settings: BaseDriverSettings) -> None:
        """Define the algorithm settings.

        Args:
            algorithm_settings: The algorithm settings
        """
        self._algorithm_settings = algorithm_settings

    def __get_execution_metrics(self) -> MultiLineString:
        """Return the string representation of the execution metrics of the scenario.

        Returns:
            The string representation of the execution metrics of the scenario.
        """
        total_n_linearizations = 0
        total_n_executions = 0
        mls = MultiLineString()
        mls.add("Scenario execution statistics")
        mls.indent()
        for discipline in self.formulation.disciplines:
            statistics = discipline.execution_statistics
            n_executions = statistics.n_executions
            n_linearizations = statistics.n_linearizations
            total_n_executions += n_executions
            total_n_linearizations += n_linearizations
            mls.add("Discipline: {}", discipline.name)
            mls.indent()
            mls.add("Executions number: {}", n_executions)
            mls.add("Execution time: {} s", statistics.duration)
            mls.add("Linearizations number: {}", statistics.n_linearizations)
            mls.dedent()

        mls.add("Total number of executions calls: {}", total_n_executions)
        mls.add("Total number of linearizations: {}", total_n_linearizations)
        return mls

    def print_execution_metrics(self) -> None:
        """Print the total number of executions and cumulated runtime by discipline."""
        if ExecutionStatistics.is_enabled:
            logger.info("%s", self.__get_execution_metrics())
        else:
            logger.info("The discipline counters are disabled.")

    def execute(
        self,
        algorithm_settings: BaseDriverSettings | None = None,
    ) -> Any:
        """Apply an algorithm to the scenario.

        Args:
            algorithm_settings: The algorithm settings.
                If `None`,
                the method will use the settings
                defined by the `algorithm_settings` attribute.

        Returns:
            The result of the algorithm's execution, if there is one.

        Raises:
            ValueError: If the algorithm settings are not defined.
        """
        logger.info("*** Start %s execution ***", self.name)
        logger.info("%r", self)
        initial_duration = self.execution_statistics.duration

        if algorithm_settings is not None:
            self.set_algorithm(algorithm_settings)

        if self._algorithm_settings is None:
            msg = (
                "Algorithm settings are necessary for executing a scenario. "
                "Pass the settings in the execute method "
                "or use the set_algorithm method."
            )
            raise ValueError(msg)

        if self.clear_database_before_execute:
            # Clear the database when multiple runs are performed,
            # see EvaluationScenarioAdapter.
            self.formulation.problem.database.clear()

        self.formulation.pre_execute()
        self._execute_monitored()

        # The last call to the functions may not trigger the listener
        # so some values may be missing in the backup file.
        # This ensures that the listener is called after the last iteration.
        if self._backup_evaluations:
            database = self.formulation.problem.database
            if len(database):
                self._write_backup_file(database.get_x_vect(-1))

        execution_statistics = self.execution_statistics
        if execution_statistics.is_enabled:
            time_ = timedelta(seconds=execution_statistics.duration - initial_duration)
            logger.info("*** End %s execution (time: %s) ***", self.name, time_)
        else:
            logger.info("*** End %s execution ***", self.name)

        return self._execution_result

    def _execute(self) -> None:
        self._execution_result = self._algo_factory.execute(
            self.formulation.problem, settings=self._algorithm_settings
        )

    def to_ggobi(self, file_path: StrPath) -> None:
        """Export the database to an XML file for ggobi tool.

        Args:
            file_path: The XML file path.
        """
        self.formulation.problem.database.to_ggobi(file_path=file_path)

    def to_hdf(self, file_path: StrPath, append: bool = False) -> None:
        """Export the evaluations and results to an HDF file.

        Args:
            file_path: The HDF file path.
            append: Whether to append the evaluations to the file if not empty.
        """
        self.formulation.problem.to_hdf(file_path=file_path, append=append)

    def set_backup_settings(
        self,
        file_path: StrPath,
        at_each_iteration: bool = False,
        at_each_function_call: bool = True,
        erase: bool = False,
        load: bool = False,
    ) -> None:
        """Set the backup file to store the evaluations of the functions during the run.

        The existence of the backup file is checked when calling this method,
        not when executing the scenario.
        Hence,
        two scenarios must not be given the same backup file:
        if this file does not exist yet,
        both pass the check and then write their evaluations to it.

        Args:
            file_path: The path of the backup file, an HDF5 file.
                A relative path is resolved against the working directory
                when calling this method.
            at_each_iteration: Whether the backup file is updated
                at every iteration of the driver.
            at_each_function_call: Whether the backup file is updated
                at every function call.
            erase: Whether the backup file is erased when calling this method.
            load: Whether the backup file is loaded when calling this method,
                useful after a crash.

        Raises:
            ValidationError: When the backup file path is empty,
                is a directory or is not a path,
                or when `erase` and `load` are both `True`.
            ValueError: When the backup file exists when calling this method
                and `erase` and `load` are both `False`.
        """
        settings = BackupSettings(
            file_path=file_path,
            at_each_iteration=at_each_iteration,
            at_each_function_call=at_each_function_call,
            erase=erase,
            load=load,
        )
        settings._check_existing_file()
        problem = self.formulation.problem
        self._backup_evaluations = True
        # The directory manager changes the working directory during the run,
        # so a relative path is resolved now.
        self._backup_file_path = settings.file_path.resolve()

        if self._backup_file_path.exists():
            if erase:
                logger.warning(
                    "Erasing evaluation backup in %s",
                    self._backup_file_path,
                )
                self._backup_file_path.unlink()
            elif load:
                problem.database.update_from_hdf(self._backup_file_path)
                max_iteration = len(problem.database)
                if max_iteration != 0:
                    problem.evaluation_counter.current = max_iteration

        logger.info(
            "Backing up the evaluations to the file %s.", self._backup_file_path
        )
        problem.add_listener(
            self._write_backup_file,
            at_each_iteration=at_each_iteration,
            at_each_function_call=at_each_function_call,
        )

    def _write_backup_file(self, x_vect: ndarray) -> None:
        """A listener writing the evaluations to the backup file.

        Args:
            x_vect: The input value.
        """
        self.to_hdf(self._backup_file_path, append=True)

    def _get_string_representation(self) -> MultiLineString:
        mls = MultiLineString()
        mls.add(self.name)
        mls.indent()
        mls.add(
            "Disciplines: {}",
            pretty_str(self.formulation.disciplines, delimiter=" ", use_and=False),
        )
        mls.add("MDO formulation: {}", self.formulation.__class__.__name__)
        return mls

    def xdsmize(
        self,
        monitor: bool = False,
        directory_path: StrPath = ".",
        log_workflow_status: bool = False,
        file_name: str = "xdsm",
        show_html: bool = False,
        save_html: bool = True,
        save_json: bool = False,
        save_pdf: bool = False,
        pdf_build: bool = True,
        pdf_cleanup: bool = True,
        pdf_batchmode: bool = True,
    ) -> XDSM | None:
        """Create a XDSM diagram of the scenario.

        Args:
            monitor: Whether to update the generated file
                at each discipline status change.
            directory_path: The path of the directory to save the files.
            log_workflow_status: Whether to log the evolution of the workflow's status.
            file_name: The file name without the file extension.
            show_html: Whether to open the web browser and display the XDSM.
            save_html: Whether to save the XDSM as a HTML file.
            save_json: Whether to save the XDSM as a JSON file.
            save_pdf: Whether to save the XDSM as
                a TikZ file `"{file_name}.tikz"` containing its definition and
                a LaTeX file `"{file_name}.tex"` including this TikZ file.
                The LaTeX file can be compiled to a PDF file.
            pdf_build: Whether to compile the LaTeX file `"{file_name}.tex"`
                to a PDF file using pdflatex.
            pdf_cleanup: Whether to clean up the pdflatex built files after compilation.
            pdf_batchmode: Whether to suppress compilation logs.

        Returns:
            A view of the XDSM if `monitor` is `False`.
        """
        from gemseo.util.xdsm.xdsmizer import XDSMizer

        if log_workflow_status:
            monitor = True

        xdsmizer = XDSMizer(self)
        if monitor:
            xdsmizer.monitor(
                directory_path=directory_path, log_workflow_status=log_workflow_status
            )
            return None

        return xdsmizer.run(
            directory_path=directory_path,
            save_pdf=save_pdf,
            show_html=show_html,
            save_html=save_html,
            save_json=save_json,
            file_name=file_name,
            pdf_build=pdf_build,
            pdf_cleanup=pdf_cleanup,
            pdf_batchmode=pdf_batchmode,
        )

    def observe_all_outputs(self) -> None:
        """Add all the outputs of the disciplines as observables."""
        all_output_names = get_all_outputs(self.disciplines)
        function_names = self.formulation.problem.function_names
        new_output_names = set(all_output_names).difference(function_names)
        for output_name in sorted(new_output_names):
            self.add_observable(output_name)
