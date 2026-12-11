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
"""GEMSEO main package.

This module contains the high-level functions to easily use GEMSEO
without requiring a deep knowledge of this software.

Besides,
these functions shall change much less often than the internal classes,
which is key for backward compatibility,
which means ensuring that
your current scripts using GEMSEO will be usable with the future versions of GEMSEO.

The high-level functions also facilitate the interfacing of GEMSEO
with a platform or other software.

To interface a simulation software with GEMSEO,
please refer to: [The discipline, a key concept][concept-discipline].

See Also:
    [Extend GEMSEO features][extensibility].
"""

from __future__ import annotations

import json
import logging
import warnings
from collections.abc import Collection
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from typing import overload

from numpy import ndarray

from gemseo._deprecation import install as _install_deprecated_import_finder
from gemseo.core.derivative.derivation_mode import DerivationMode
from gemseo.core.discipline.execution_statistics import (
    ExecutionStatistics as _ExecutionStatistics,
)
from gemseo.dataset import DatasetClassName
from gemseo.dataset.optimization_dataset import OptimizationDataset
from gemseo.doe.factory import DOELibraryFactory
from gemseo.machine_learning.regression.core.base_regressor import BaseRegressor
from gemseo.machine_learning.regression.model.factory import regressor_factory
from gemseo.problem.dataset import DatasetType
from gemseo.scenario.job_scheduler import wrap_scenario_in_job_scheduler  # noqa: F401
from gemseo.scenario.mdo import MDOScenario
from gemseo.util.constant import _check_desvars_bounds
from gemseo.util.constant import _enable_discipline_cache
from gemseo.util.constant import _enable_discipline_statistics
from gemseo.util.constant import _enable_discipline_status
from gemseo.util.constant import _enable_function_statistics
from gemseo.util.constant import _enable_parallel_execution
from gemseo.util.constant import _enable_progress_bar
from gemseo.util.constant import _logging_date_format
from gemseo.util.constant import _logging_file_mode
from gemseo.util.constant import _logging_file_path
from gemseo.util.constant import _logging_level
from gemseo.util.constant import _logging_message_format
from gemseo.util.constant import _validate_input_data
from gemseo.util.constant import _validate_output_data
from gemseo.util.constant import read_only_empty_dict
from gemseo.util.derivative.approximation_mode import ApproximationMode
from gemseo.util.global_configuration import _configuration as configuration
from gemseo.util.logging import _configure_logger
from gemseo.util.pickle import from_pickle  # noqa: F401
from gemseo.util.pickle import to_pickle  # noqa: F401
from gemseo.util.pydantic import create_model

# Redirect imports of modules and classes renamed since the last release to their new
# location, with a DeprecationWarning. See gemseo._deprecation.
_install_deprecated_import_finder()

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Mapping
    from collections.abc import Sequence
    from logging import Logger

    from graphviz import Digraph
    from pydantic import BaseModel

    from gemseo.core.algorithm.base_driver_library import DriverSettingType
    from gemseo.core.cache.base import BaseCache
    from gemseo.core.discipline.base_discipline import BaseDiscipline
    from gemseo.core.discipline.discipline import Discipline
    from gemseo.core.grammar.json import JSONGrammar
    from gemseo.core.problem.database import Database
    from gemseo.dataset.dataset import Dataset
    from gemseo.dataset.io_dataset import IODataset
    from gemseo.discipline.surrogate import SurrogateDiscipline
    from gemseo.discipline.wrapper.job_scheduler.discipline import (
        JobSchedulerDiscipline,
    )
    from gemseo.doe.core.base_doe_settings import BaseDOESettings
    from gemseo.formulation.core.base_settings import BaseFormulationSettings
    from gemseo.machine_learning.core.model.base_ml_model import (
        TransformerType as TransformerType,
    )
    from gemseo.machine_learning.regression.core.base_regressor_settings import (
        BaseRegressorSettings,
    )
    from gemseo.mda.core.base import BaseMDA
    from gemseo.mda.core.base_settings import BaseMDASettings
    from gemseo.optimization.problem import OptimizationProblem
    from gemseo.optimization.result import OptimizationResult
    from gemseo.post.core.base_post import BasePost
    from gemseo.post.core.base_post_settings import BasePostSettings
    from gemseo.problem.mdo.scalable.data_driven.discipline import (
        DataDrivenScalableDiscipline,
    )
    from gemseo.scenario.backup_settings import BackupSettings
    from gemseo.scenario.evaluation import EvaluationScenario
    from gemseo.scenario.scenario_result.scenario_result import (
        ScenarioResult as ScenarioResult,
    )
    from gemseo.space.base import BaseVariableSpace
    from gemseo.space.design import DesignSpace
    from gemseo.space.random import RandomSpace
    from gemseo.util.matplotlib_figure import FigSizeType
    from gemseo.util.pydantic import BaseSettings
    from gemseo.util.typing import NumberArray
    from gemseo.util.typing import StrKeyMapping
    from gemseo.util.typing import StrPath
    from gemseo.util.xdsm.xdsm import XDSM

# Most modules are imported directly in the methods, which adds a very small
# overhead, but prevents users from importing them from this root module.
# All factories are Singletons which means that the scan for
# plugins is done once only

logger = logging.getLogger(__name__)
# By default, no logging is produced.
logger.addHandler(logging.NullHandler())


def generate_n2_plot(
    disciplines: Sequence[BaseDiscipline],
    file_path: StrPath = "n2.pdf",
    show_data_names: bool = True,
    save: bool = True,
    show: bool = False,
    fig_size: FigSizeType = (15.0, 10.0),
    show_html: bool = False,
) -> None:
    """Generate a N2 plot from disciplines.

    It can be static (e.g. PDF, PNG, ...), dynamic (HTML) or both.

    The disciplines are located on the diagonal of the N2 plot
    while the coupling variables are situated on the other blocks
    of the matrix view.
    A coupling variable is outputted by a discipline horizontally
    and enters another vertically.
    On the static plot,
    a blue diagonal block represents a self-coupled discipline,
    i.e. a discipline having some of its outputs as inputs.

    Args:
        disciplines: The disciplines from which the N2 chart is generated.
        file_path: The file path to save the static N2 chart.
        show_data_names: Whether to show the names of the coupling variables
            between two disciplines;
            otherwise,
            circles are drawn,
            whose size depends on the number of coupling names.
        save: Whether to save the static N2 chart.
        show: Whether to show the static N2 chart.
        fig_size: The width and height of the static N2 chart.
        show_html: Whether to display the interactive N2 chart in a web browser.
    """
    from gemseo.core.coupling_structure import CouplingStructure

    coupling_structure = CouplingStructure(disciplines)
    coupling_structure.plot_n2_chart(
        file_path, show_data_names, save, show, fig_size, show_html
    )


def generate_coupling_graph(
    disciplines: Sequence[BaseDiscipline],
    file_path: StrPath = "coupling_graph.pdf",
    full: bool = True,
    clean_up: bool = True,
    show_edge_labels: bool = True,
) -> Digraph | None:
    """Generate a graph of the couplings between disciplines.

    Args:
        disciplines: The disciplines from which the graph is generated.
        file_path: The path of the file to save the figure.
            Its suffix sets the format, e.g. `".pdf"`.
            If empty, the figure is not saved.
        full: Whether to generate the full coupling graph.
            Otherwise, the condensed coupling graph is generated.
        clean_up: Whether to remove the DOT source file;
            otherwise, keep it at `file_path` with the suffix `.gv`,
            or `.dot` when that of `file_path` is `.gv`.
        show_edge_labels: Whether to display the coupling variable names on edges.

    Returns:
        Either the graph of the couplings between disciplines
        or `None` when graphviz is not installed.
        The nodes of the graph are named as described in
        [draw_coupling_graph()][gemseo.post.graph.draw_coupling_graph].

    Raises:
        ValueError: When graphviz is installed
            and `file_path` is not empty and has no suffix,
            a suffix that is not a Graphviz format
            or that of a Graphviz format opening a window.
    """
    from gemseo.core.coupling_structure import CouplingStructure

    graph = CouplingStructure(disciplines).graph
    render_graph = graph.render_full_graph if full else graph.render_condensed_graph
    return render_graph(file_path, clean_up=clean_up, show_edge_labels=show_edge_labels)


def get_available_formulations() -> list[str]:
    """Return the names of the available formulations.

    Returns:
        The names of the available MDO formulations.
    """
    from gemseo.formulation.factory import mdo_formulation_factory

    return mdo_formulation_factory.class_names


def get_available_opt_algorithms() -> list[str]:
    """Return the names of the available optimization algorithms.

    Returns:
        The names of the available optimization algorithms.
    """
    from gemseo.optimization.factory import optimization_library_factory

    return optimization_library_factory.algorithms


def get_available_doe_algorithms() -> list[str]:
    """Return the names of the available design of experiments (DOEs) algorithms.

    Returns:
        The names of the available DOE algorithms.

    Examples;
        >>> from gemseo import get_available_doe_algorithms
        >>> get_available_doe_algorithms()
    """
    from gemseo.doe.factory import doe_library_factory

    return doe_library_factory.algorithms


def get_available_surrogates() -> list[str]:
    """Return the names of the available surrogate disciplines.

    Returns:
        The names of the available surrogate disciplines.
    """
    from gemseo.machine_learning import get_regression_models

    return get_regression_models()


def get_available_disciplines() -> list[str]:
    """Return the names of the available disciplines.

    Returns:
        The names of the available disciplines.
    """
    from gemseo.discipline.factory import discipline_factory

    return discipline_factory.class_names


def get_surrogate_options_schema(
    surrogate_name: str,
    output_json: bool = False,
    pretty_print: bool = False,
) -> str | dict[str, Any]:
    """Return the available options for a surrogate discipline.

    Args:
        surrogate_name: The name of the surrogate discipline.
        output_json: Whether to apply the JSON format to the schema.
        pretty_print: Whether to print the schema in a tabular way.

    Returns:
        The schema of the options of the surrogate discipline.
    """
    from gemseo.machine_learning import get_regression_options

    return get_regression_options(surrogate_name, output_json, pretty_print)


def get_algorithm_options_schema(
    algorithm_name: str,
    output_json: bool = False,
    pretty_print: bool = False,
) -> str | dict[str, Any]:
    """Return the schema of the options of an algorithm.

    Args:
        algorithm_name: The name of the algorithm.
        output_json: Whether to apply the JSON format to the schema.
        pretty_print: Whether to print the schema in a tabular way.

    Returns:
        The schema of the options of the algorithm.

    Raises:
        ValueError: When the algorithm is not available.
    """
    from gemseo.doe.factory import doe_library_factory
    from gemseo.optimization.factory import optimization_library_factory

    for factory in (doe_library_factory, optimization_library_factory):
        if factory.is_available(algorithm_name):
            settings_class = factory.get_settings_class(algorithm_name)
            return _get_json_schema_from_settings(
                settings_class,
                output_json,
                pretty_print,
            )
    msg = f"Algorithm named {algorithm_name} is not available."
    raise ValueError(msg)


def _get_json_schema_from_settings(
    settings: type[BaseModel],
    output_json: bool,
    pretty_print: bool,
) -> str | dict[str, Any]:
    """Return the schema of a JSON grammar.

    Args:
        settings: The algorithm settings.
        output_json: Whether to apply the JSON format to the schema.
        pretty_print: Whether to print the schema in a tabular way.

    Returns:
        The schema of the JSON grammar.
    """
    schema = settings.model_json_schema()
    if pretty_print:
        _pretty_print_schema(schema)

    if output_json:
        return json.dumps(settings.model_json_schema(), indent=4)

    return schema


def get_discipline_inputs_schema(
    discipline: Discipline,
    output_json: bool = False,
    pretty_print: bool = False,
) -> str | dict[str, Any]:
    """Return the schema of the inputs of a discipline.

    Args:
        discipline: The discipline.
        output_json: Whether to apply the JSON format to the schema.
        pretty_print: Whether to print the schema in a tabular way.

    Returns:
        The schema of the inputs of the discipline.
    """
    return _get_schema(discipline.io.input_grammar, output_json, pretty_print)


def get_discipline_outputs_schema(
    discipline: Discipline,
    output_json: bool = False,
    pretty_print: bool = False,
) -> str | dict[str, Any]:
    """Return the schema of the outputs of a discipline.

    Args:
        discipline: The discipline.
        output_json: Whether to apply the JSON format to the schema.
        pretty_print: Whether to print the schema in a tabular way.

    Returns:
        The schema of the outputs of the discipline.
    """
    return _get_schema(discipline.io.output_grammar, output_json, pretty_print)


def get_available_post_processings() -> list[str]:
    """Return the names of the available optimization post-processings.

    Returns:
        The names of the available post-processings.
    """
    from gemseo.post.factory import post_factory

    return post_factory.class_names


def get_post_processing_options_schema(
    post_proc_name: str,
    output_json: bool = False,
    pretty_print: bool = False,
) -> str | dict[str, Any]:
    """Return the schema of the options of a post-processing.

    Args:
        post_proc_name: The name of the post-processing.
        output_json: Whether to apply the JSON format to the schema.
        pretty_print: Whether to print the schema in a tabular way.

    Returns:
        The schema of the options of the post-processing.
    """
    from gemseo.post.factory import post_factory

    cls = post_factory.get_class(post_proc_name)
    return _get_json_schema_from_settings(cls.settings_class, output_json, pretty_print)


def get_formulation_options_schema(
    formulation_name: str,
    output_json: bool = False,
    pretty_print: bool = False,
) -> str | dict[str, Any]:
    """Return the schema of the options of a formulation.

    Args:
        formulation_name: The name of the formulation.
        output_json: Whether to apply the JSON format to the schema.
        pretty_print: Whether to print the schema in a tabular way.

    Returns:
        The schema of the options of the formulation.
    """
    from gemseo.formulation.factory import mdo_formulation_factory

    grammar = mdo_formulation_factory.get_options_grammar(formulation_name)
    return _get_schema(grammar, output_json, pretty_print)


def get_formulation_sub_options_schema(
    formulation_name: str,
    output_json: bool = False,
    pretty_print: bool = False,
    **formulation_settings: Any,
) -> str | dict[str, Any]:
    """Return the schema of the sub-options of a formulation.

    Args:
        formulation_name: The name of the formulation.
        output_json: Whether to apply the JSON format to the schema.
        pretty_print: Whether to print the schema in a tabular way.
        **formulation_settings: The settings of the formulation
            required for its instantiation.

    Returns:
        The schema of the sub-options of the formulation, if any.
    """
    from gemseo.formulation.factory import mdo_formulation_factory

    grammar = mdo_formulation_factory.get_sub_options_grammar(
        formulation_name, **formulation_settings
    )
    return _get_schema(grammar, output_json, pretty_print)


def get_formulations_sub_options_defaults(
    formulation_name: str,
    **formulation_settings: Any,
) -> dict[str, Any]:
    """Return the default values of the sub-options of a formulation.

    Args:
        formulation_name: The name of the formulation.
        **formulation_settings: The settings of the formulation
            required for its instantiation.

    Returns:
        The default values of the sub-options of the formulation.
    """
    from gemseo.formulation.factory import mdo_formulation_factory

    return mdo_formulation_factory.get_default_sub_option_values(
        formulation_name, **formulation_settings
    )


def get_formulations_options_defaults(
    formulation_name: str,
) -> dict[str, Any]:
    """Return the default values of the options of a formulation.

    Args:
        formulation_name: The name of the formulation.

    Returns:
        The default values of the options of the formulation.
    """
    from gemseo.formulation.factory import mdo_formulation_factory

    return mdo_formulation_factory.get_default_option_values(formulation_name)


def get_discipline_options_schema(
    discipline_name: str,
    output_json: bool = False,
    pretty_print: bool = False,
) -> str | dict[str, Any]:
    """Return the schema of a discipline.

    Args:
        discipline_name: The name of the formulation.
        output_json: Whether to apply the JSON format to the schema.
        pretty_print: Whether to print the schema in a tabular way.

    Returns:
        The schema of the discipline.
    """
    from gemseo.discipline.factory import discipline_factory

    grammar = discipline_factory.get_options_grammar(discipline_name)
    return _get_schema(grammar, output_json, pretty_print)


def get_scenario_options_schema(
    scenario_type: str,
    output_json: bool = False,
    pretty_print: bool = False,
) -> str | dict[str, Any]:
    """Return the schema of the options of a scenario.

    Args:
        scenario_type: The type of the scenario.
        output_json: Whether to apply the JSON format to the schema.
        pretty_print: Whether to print the schema in a tabular way.

    Returns:
        The schema of the options of the scenario.
    """
    from gemseo.scenario.factory import scenario_factory

    if scenario_type not in get_available_scenario_types():
        msg = f"Unknown scenario type {scenario_type}"
        raise ValueError(msg)
    grammar = scenario_factory.get_options_grammar(f"{scenario_type}Scenario")
    return _get_schema(grammar, output_json, pretty_print)


def get_scenario_inputs_schema(
    scenario: MDOScenario,
    output_json: bool = False,
    pretty_print: bool = False,
) -> str | dict[str, Any]:
    """Return the schema of the inputs of a scenario.

    Args:
        scenario: The scenario.
        output_json: Whether to apply the JSON format to the schema.
        pretty_print: Whether to print the schema in a tabular way.

    Returns:
        The schema of the inputs of the scenario.
    """
    from gemseo.core.algorithm.base_driver_settings import BaseDriverSettings

    if scenario._algorithm_settings is None:
        settings = BaseDriverSettings
    else:
        settings = scenario._algorithm_settings

    return settings.model_json_schema()


def get_discipline_options_defaults(
    discipline_name: str,
) -> dict[str, Any]:
    """Return the default values of the options of a discipline.

    Args:
        discipline_name: The name of the discipline.

    Returns:
        The default values of the options of the discipline.
    """
    from gemseo.discipline.factory import discipline_factory

    return discipline_factory.get_default_option_values(discipline_name)


def get_scenario_differentiation_modes() -> tuple[
    OptimizationProblem.DifferentiationMethod
]:
    """Return the names of the available differentiation modes of a scenario.

    Returns:
        The names of the available differentiation modes of a scenario.
    """
    from gemseo.optimization.problem import OptimizationProblem

    return tuple(OptimizationProblem.DifferentiationMethod)


def get_available_scenario_types() -> list[str]:
    """Return the names of the available scenario types.

    Returns:
        The names of the available scenario types.
    """
    from gemseo.scenario.factory import scenario_factory

    return sorted(n.removesuffix("Scenario") for n in scenario_factory.class_names)


def _get_schema(
    json_grammar: JSONGrammar,
    output_json: bool = False,
    pretty_print: bool = False,
) -> str | dict[str, Any]:
    """Return the schema of a JSON grammar.

    Args:
        json_grammar: The JSON grammar to be considered.
        output_json: Whether to apply the JSON format to the schema.
        pretty_print: Whether to print the schema in a tabular way.

    Returns:
        The schema of the JSON grammar if any.
    """
    if not json_grammar:
        return {}

    dict_schema = json_grammar.schema

    if pretty_print:
        _pretty_print_schema(dict_schema)

    if output_json:
        return json_grammar.to_json()

    return dict_schema


def _pretty_print_schema(schema: dict[str, Any]):
    """Pretty print a json schema.

    Args:
        schema: The json schema to pretty print.
    """
    from prettytable import PrettyTable

    title = schema["name"].replace("_", " ") if "name" in schema else None
    table = PrettyTable(title=title, max_table_width=150)
    names = []
    descriptions = []
    types = []
    for name, value in schema["properties"].items():
        names.append(name)
        descriptions.append(value.get("description"))
        if descriptions[-1] is not None:
            descriptions[-1] = descriptions[-1].split(":type")[0]
            descriptions[-1] = descriptions[-1].capitalize()
            descriptions[-1] = descriptions[-1].replace("\n", " ")
        types.append(value.get("type"))
    table.add_column("Name", names)
    table.add_column("Description", descriptions)
    table.add_column("Type", types)
    table.sortby = "Name"
    table.min_width = 25
    print(table)  # noqa: T201
    logger.info("%s", table)


def get_available_mdas() -> list[str]:
    """Return the names of the available multidisciplinary analyses (MDAs).

    Returns:
        The names of the available MDAs.
    """
    from gemseo.mda.factory import mda_factory

    return mda_factory.class_names


def get_mda_options_schema(
    mda_name: str,
    output_json: bool = False,
    pretty_print: bool = False,
) -> str | dict[str, Any]:
    """Return the schema of the options of a multidisciplinary analysis (MDA).

    Args:
        mda_name: The name of the MDA.
        output_json: Whether to apply the JSON format to the schema.
        pretty_print: Whether to print the schema in a tabular way.

    Returns:
        The schema of the options of the MDA.
    """
    from gemseo.mda.factory import mda_factory

    grammar = mda_factory.get_options_grammar(mda_name)
    return _get_schema(grammar, output_json, pretty_print)


def create_scenario(
    disciplines: Sequence[Discipline] | Discipline,
    objective_name: str,
    design_space: DesignSpace | StrPath,
    name: str = "",
    scenario_type: str = "MDO",
    maximize_objective: bool = False,
    formulation_settings_model: BaseFormulationSettings | None = None,
    **formulation_settings: Any,
) -> MDOScenario:
    """Initialize a scenario.

    Args:
        disciplines: The disciplines
            used to compute the objective, constraints and observables
            from the design variables.
        objective_name: The name(s) of the discipline output(s) used as objective.
            If multiple names are passed, the objective will be a vector.
        design_space: The search space including at least the design variables
            (some formulations requires additional variables,
            e.g. [IDF][gemseo.formulation.idf.IDF] with the coupling variables).
        name: The name to be given to this scenario.
            If empty, use the name of the class.
        scenario_type: The type of the scenario, e.g. `"MDO"` or `"DOE"`.
        maximize_objective: Whether to maximize the objective.
        formulation_settings_model: The formulation settings as a Pydantic model,
            including the formulation name (use the keyword `"formulation"`).
            If `None`, use `**settings`.
        **formulation_settings: The formulation settings.
            These arguments are ignored when `settings_model` is not `None`.
    """
    from gemseo.formulation.factory import mdo_formulation_factory
    from gemseo.scenario.mdo import MDOScenario

    if not isinstance(disciplines, Collection):
        disciplines = [disciplines]

    if isinstance(design_space, (str, Path)):
        design_space = read_design_space(design_space)

    if scenario_type in ["DOE", "MDO"]:
        cls = MDOScenario
    else:
        msg = f"Unknown scenario type: {scenario_type}, use one of : 'MDO' or 'DOE'."
        raise ValueError(msg)

    if formulation_settings_model is None:
        formulation_name = formulation_settings.pop("formulation_name")
        settings = mdo_formulation_factory.get_class(formulation_name).settings_class(
            **formulation_settings
        )
    else:
        settings = formulation_settings_model

    scenario = cls(disciplines, design_space, name=name, formulation_settings=settings)
    scenario.add_objective(objective_name, minimize=not maximize_objective)
    return scenario


def configure_logger(
    logger_name: str = "",
    level: str | int = _logging_level,
    date_format: str = _logging_date_format,
    message_format: str = _logging_message_format,
    filename: StrPath = _logging_file_path,
    filemode: str = _logging_file_mode,
) -> Logger:
    """Configure GEMSEO logging.

    Args:
        logger_name: The name of the logger to configure.
            If empty, configure the root logger.
        level: The numerical value or name of the logging level,
            as defined in `logging`.
            Values can either be
            `logging.NOTSET` (`"NOTSET"`),
            `logging.DEBUG` (`"DEBUG"`),
            `logging.INFO` (`"INFO"`),
            `logging.WARNING` (`"WARNING"` or `"WARN"`),
            `logging.ERROR` (`"ERROR"`), or
            `logging.CRITICAL` (`"FATAL"` or `"CRITICAL"`).
        date_format: The logging date format.
        message_format: The logging message format.
        filename: The path to the log file, if outputs must be written in a file.
        filemode: The logging output file mode,
            either 'w' (overwrite) or 'a' (append).

    Returns:
        The configured logger.
    """
    warnings.warn(
        "configure_logger() is deprecated; use gemseo.configuration.logging instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    if logger_name == "":
        configuration.logging.level = level
        configuration.logging.date_format = date_format
        configuration.logging.message_format = message_format
        configuration.logging.file_path = filename
        configuration.logging.file_mode = filemode

    return _configure_logger(
        logger_name, level, message_format, date_format, filename, filemode
    )


@overload
def create_discipline(
    discipline_name: str, *args: Any, **kwargs: Any
) -> Discipline: ...


@overload
def create_discipline(
    discipline_name: Iterable[str], *args: Any, **kwargs: Any
) -> list[Discipline]: ...


# TODO: rename to create_disciplines (plural)
def create_discipline(
    discipline_name: str | Iterable[str],
    *args: Any,
    **kwargs: Any,
) -> Discipline | list[Discipline]:
    """Instantiate one or more disciplines.

    Args:
        discipline_name: Either the class name of a discipline
            or the class names of several disciplines.
        *args: The required arguments of the disciplines' constructors.
        **kwargs: The keyword arguments,
            including
            both the keyword arguments to be passed to the disciplines' constructors
            and the keyword arguments that are generic to all the disciplines.

    Returns:
        The disciplines.
    """
    from gemseo.discipline.factory import discipline_factory

    factory = discipline_factory
    if isinstance(discipline_name, str):
        return factory.create(discipline_name, *args, **kwargs)

    return [factory.create(d_name, *args, **kwargs) for d_name in discipline_name]


# TODO: API: remove cls argument.
def import_discipline(
    file_path: StrPath, cls: type[Discipline] | None = None
) -> Discipline:
    """Import a discipline from a pickle file.

    Args:
        file_path: The path to the file containing the discipline
            saved with the function [to_pickle()][gemseo.util.pickle.to_pickle].
        cls: A class of discipline.
            If `None`, use `Discipline`.

    Returns:
        The discipline.
    """
    return from_pickle(file_path)


def create_scalable(
    name: str,
    data: Dataset,
    sizes: Mapping[str, int] = read_only_empty_dict,
    **parameters: Any,
) -> DataDrivenScalableDiscipline:
    """Create a scalable discipline from a dataset.

    Args:
        name: The name of the class of the scalable model.
        data: The training dataset.
        sizes: The sizes of the input and output variables.
        **parameters: The parameters of the scalable model.

    Returns:
        The scalable discipline.
    """
    from gemseo.problem.mdo.scalable.data_driven.discipline import (  # noqa:F811
        DataDrivenScalableDiscipline,
    )

    return DataDrivenScalableDiscipline(name, data, sizes, **parameters)


def create_surrogate(
    regressor: str | BaseRegressor | BaseRegressorSettings,
    data: IODataset | None = None,
    transformer: TransformerType = BaseRegressor.default_transformer,
    name: str = "",
) -> SurrogateDiscipline:
    """Create a surrogate model.

    This discipline is based on a regressor.
    The default input values correspond to
    the average of the input values used to train the regressor.

    Args:
        regressor: Either a regressor, a regressor class name or regressor settings.
        data: The training dataset.
            This argument is mandatory when `regressor` is not a regressor.
            This argument is ignored when `regressor` is a regressor.
        transformer: The policy to transform the input and output variables.
            This argument is ignored when `regressor` is a regressor;
            in this case, the policy is defined by the regressor.
            This argument is used instead of `regressor.transformer`
            when `regressor` defines the regressor settings.
            When used,
            the input and output variables are scaled between 0 and 1 by default.
            Use a dictionary to change this behavior.
            The values of the dictionary are transformers
            ([BaseTransformer][gemseo.machine_learning.transformer.core.base_transformer.BaseTransformer])
            while a key can be either
            a variable name (apply the transformer to this variable),
            `"inputs"` (apply the transformer to all the input variables),
            or `"outputs"` (apply the transformer to all the output variables).
        name: The name of the discipline.
            If empty,
            the concatenation of the short name of the surrogate algorithm
            and the name of the training dataset is used.
    """
    from gemseo.discipline.surrogate import SurrogateDiscipline  # noqa:F811

    if isinstance(regressor, BaseRegressor):
        return SurrogateDiscipline(regressor, name=name)

    if isinstance(regressor, str):
        settings = regressor_factory.get_class(regressor).settings_class()
    else:
        settings = regressor

    return SurrogateDiscipline.from_settings(
        settings,
        data,
        transformer=transformer,
        name=name,
    )


def create_mda(
    mda_name: str,
    disciplines: Sequence[Discipline],
    settings_model: BaseMDASettings | None = None,
    **kwargs: Any,
) -> BaseMDA:
    """Create a multidisciplinary analysis (MDA).

    Args:
        mda_name: The name of the MDA.
        disciplines: The disciplines.
        settings_model: The MDA settings as a Pydantic model.
            If `None`, use `**settings`.
            The MDA settings model can be imported from
            [gemseo.mda][gemseo.mda].
        **kwargs: The MDA arguments,
            including the settings as key/value pairs when `settings_model` is `None`.

    Returns:
        The MDA.
    """
    from gemseo.mda.factory import mda_factory

    settings_class = mda_factory.get_class(mda_name).settings_class
    settings = {
        name: value
        for name, value in kwargs.items()
        if name in settings_class.model_fields
    }
    kwargs = {
        name: value
        for name, value in kwargs.items()
        if name not in settings_class.model_fields
    }
    return mda_factory.create(
        mda_name,
        disciplines,
        settings=create_model(
            settings_class,
            settings_model=settings_model,
            **settings,
        ),
        **kwargs,
    )


def execute_post(
    to_post_proc: MDOScenario | OptimizationProblem | OptimizationDataset | StrPath,
    settings_model: BasePostSettings | None = None,
    **settings: Any,
) -> BasePost:
    """Post-process a result.

    Args:
        to_post_proc: The result to be post-processed,
            either an MDO scenario,
            an optimization problem,
            an optimization dataset
            or a path to an HDF file containing a saved optimization problem.
        settings_model: The post-processor settings as a Pydantic model.
            If `None`, use `**settings`.
        **settings: The post-processor settings,
            including the algorithm name (use the keyword `"post_name"`).
            These arguments are ignored when `settings_model` is not `None`.

    Returns:
        The post-processor.
    """
    from gemseo.optimization.problem import OptimizationProblem
    from gemseo.post.factory import post_factory

    data: OptimizationProblem | OptimizationDataset
    if isinstance(to_post_proc, MDOScenario):
        data = to_post_proc.formulation.problem
    elif isinstance(to_post_proc, (OptimizationProblem, OptimizationDataset)):
        data = to_post_proc
    elif isinstance(to_post_proc, (str, PathLike)):
        data = OptimizationProblem.from_hdf(to_post_proc)
    else:
        msg = f"Cannot post process type: {type(to_post_proc)}"
        raise TypeError(msg)

    if settings_model is None:
        post_name = settings.pop("post_name")
        settings = post_factory.get_class(post_name).settings_class(**settings)
    else:
        settings = settings_model
    return post_factory.execute(data, settings)


def execute_algo(
    opt_problem: OptimizationProblem,
    algo_type: str = "opt",
    settings_model: BaseSettings | None = None,
    **settings: Any,
) -> OptimizationResult:
    """Solve an optimization problem.

    Args:
        opt_problem: The optimization problem to be solved.
        algo_type: The type of algorithm,
            either "opt" for optimization
            or "doe" for design of experiments.
        settings_model: The algorithm settings as a Pydantic model.
            If `None`, use `**settings`.
        **settings: The algorithm settings,
            including the algorithm name (use the keyword `"algo_name"`).
            These arguments are ignored when `settings_model` is not `None`.
    """
    if algo_type == "opt":
        from gemseo.optimization.factory import optimization_library_factory

        factory = optimization_library_factory

    elif algo_type == "doe":
        from gemseo.doe.factory import doe_library_factory

        factory = doe_library_factory
    else:
        msg = f"Unknown algo type: {algo_type}, please use 'doe' or 'opt' !"
        raise ValueError(msg)

    if settings_model is None:
        algo_name = settings.pop("algo_name")
        settings = factory.create_settings(algo_name, **settings)
    else:
        settings = settings_model
    return factory.execute(opt_problem, settings=settings)


def monitor_scenario(
    scenario: MDOScenario,
    observer: Any,
) -> None:
    """Add an observer to a scenario.

    The observer must have an `update` method
    that handles the execution status change of an atom.
    `update(atom)` is called everytime an atom execution changes.

    Args:
        scenario: The scenario to monitor.
        observer: The observer that handles an update of status.
    """
    from gemseo.core.monitoring import Monitoring

    # Monitoring object is a singleton
    monitor = Monitoring(scenario.get_process_flow().get_execution_flow())
    monitor.add_observer(observer)


def check_jacobian(
    discipline: Discipline,
    input_value: StrKeyMapping = read_only_empty_dict,
    atol: float = 1e-8,
    rtol: float = 1e-8,
    input_names: Iterable[str] = (),
    output_names: Iterable[str] = (),
    reference_jacobian_path: StrPath = "",
    save_reference_jacobian: bool = False,
    approximation_mode: ApproximationMode = ApproximationMode.FINITE_DIFFERENCES,
    step: float | None = 1e-7,
    n_processes: int = 1,
    use_threading: bool = False,
    wait_time_between_fork: float = 0.0,
    linearization_mode: DerivationMode = DerivationMode.AUTO,
    plot_result: bool = False,
    file_path: StrPath = "jacobian_errors.pdf",
    show: bool = False,
    fig_size_x: float = 10,
    fig_size_y: float = 10,
    indices: Mapping[
        str, int | Sequence[int] | Ellipsis | slice
    ] = read_only_empty_dict,
) -> bool:
    """Check the analytical Jacobian of a discipline against an approximation.

    Args:
        discipline: The discipline whose Jacobian is to be checked.
        input_value: The input at which to check the Jacobian.
            If empty, use the default input data of the discipline.
        atol: The absolute tolerance.
        rtol: The relative tolerance.
        input_names: The names of the inputs wrt which to differentiate the outputs.
        output_names: The names of the outputs to be differentiated.
        reference_jacobian_path: The path of the reference Jacobian file.
            If empty, compute the reference Jacobian numerically.
        save_reference_jacobian: Whether to save the reference Jacobian
            to `reference_jacobian_path`.
        approximation_mode: The numerical differentiation method.
            Valid values are the members of
            [ApproximationMode][gemseo.util.derivative.approximation_mode.ApproximationMode].
        step: The step of the numerical differentiation method.
            If `None`, an optimal step will be used.
            The latter is not compatible with
            `approximation_mode=ApproximationMode.COMPLEX_STEP`.
        n_processes: The maximum number of threads to run simultaneously
            if `use_threading` is `True`,
            or processes otherwise,
            used to parallelize the execution.
            If `0`, use the number of CPUs available on the system.
        use_threading: Whether to use threads instead of processes
            to parallelize the execution;
            multiprocessing will copy (serialize) all the data,
            while threading will share all the memory.
        wait_time_between_fork: The time waited between two forks
            of the process or thread.
        linearization_mode: The mode of linearization: direct, adjoint
            or automated switch depending on dimensions of inputs and outputs.
        plot_result: Whether to plot the result of the validation
            (computed vs approximated Jacobians).
        file_path: The path to the output file if `plot_result` is `True`.
        show: Whether to open the figure.
        fig_size_x: The x-size of the figure in inches.
        fig_size_y: The y-size of the figure in inches.
        indices: The indices of the inputs and outputs
            for the different sub-Jacobian matrices,
            formatted as `{variable_name: variable_components}`
            where `variable_components` can be either
            an integer, e.g. `2`,
            a sequence of integers, e.g. `[0, 3]`,
            a slice, e.g. `slice(0, 3)`,
            the ellipsis symbol (`...`)
            or `None`, which is the same as ellipsis.
            If a variable name is missing, consider all its components.
            If empty, consider all the components
            of all the `input_names` and `output_names`.

    Returns:
        Whether the analytical Jacobian is correct
        with respect to the reference one.
    """
    from gemseo.util.derivative.check.discipline import DisciplineJacobianChecker

    return DisciplineJacobianChecker(discipline).check(
        input_value,
        atol=atol,
        rtol=rtol,
        inputs=input_names,
        outputs=output_names,
        reference_jacobian_path=reference_jacobian_path,
        save_reference_jacobian=save_reference_jacobian,
        approximation_mode=approximation_mode,
        step=step,
        n_processes=n_processes,
        use_threading=use_threading,
        wait_time_between_fork=wait_time_between_fork,
        linearization_mode=linearization_mode,
        plot_result=plot_result,
        file_path=file_path,
        show=show,
        fig_size_x=fig_size_x,
        fig_size_y=fig_size_y,
        indices=indices,
    )


def print_configuration() -> None:
    """Print the current configuration.

    The log message contains the successfully loaded modules
    and failed imports with the reason.
    """
    from gemseo.discipline.factory import DisciplineFactory
    from gemseo.doe.factory import DOELibraryFactory
    from gemseo.formulation.factory import MDOFormulationFactory
    from gemseo.machine_learning.regression.model.factory import RegressorFactory
    from gemseo.mda.factory import MDAFactory
    from gemseo.optimization.factory import OptimizationLibraryFactory
    from gemseo.post.factory import PostFactory

    settings = _log_settings()
    logger.info("%s", settings)
    print(settings)  # noqa: T201
    for factory in (
        DisciplineFactory,
        OptimizationLibraryFactory,
        DOELibraryFactory,
        RegressorFactory,
        MDOFormulationFactory,
        MDAFactory,
        PostFactory,
    ):
        factory_repr = repr(factory())
        logger.info("%s", factory_repr)
        print(factory_repr)  # noqa: T201


def read_design_space(
    file_path: StrPath,
    header: Iterable[str] = (),
    delimiter: str = "",
) -> DesignSpace:
    """Read a design space from a CSV or HDF file.

    In the case of a CSV file,
    the following columns must be in the file:
    "name", "lower_bound" and "upper_bound".
    This file shall contain space-separated values
    (the number of spaces is not important)
    with a row for each variable
    and at least the bounds of the variable.

    Args:
        file_path: The path to the file.
            If the content of the file is in HDF format,
            whatever the extension,
            the file will be considered as an HDF file,
            otherwise as a CSV file.
            A design space with a variable that is neither real nor integer
            requires an HDF file.
        header: The names of the fields saved in the CSV file.
            If empty, read them in the first row of the CSV file.
        delimiter: The string used to separate values for CSV files. If empty, any
            consecutive whitespaces act as delimiter.

    Returns:
        The design space.

    Raises:
        ValueError: If the file is a CSV file
            whose header lacks a minimal field,
            that has fewer columns than `header` has fields,
            a variable whose rows are not consecutive,
            a variable of unknown type,
            a variable whose rows have different types,
            a variable that is neither real nor integer,
            as only an HDF file can store it,
            a bound or value cell that is not a number,
            or a variable with invalid bounds or an invalid value.
    """
    from gemseo.space.design import DesignSpace

    return DesignSpace.from_file(file_path, header=header, delimiter=delimiter)


def write_design_space(
    design_space: DesignSpace,
    output_file: StrPath,
    fields: Sequence[str] = (),
    delimiter: str = " ",
    append: bool = False,
) -> None:
    """Save a design space to a CSV or HDF file.

    Args:
        design_space: The design space to be saved.
        output_file: The path to the file.
            If the extension starts with `".hdf"` or `".h5"`, e.g. `".hdf5"`,
            the design space will be saved in an HDF file,
            otherwise in a CSV file.
            A design space with a variable that is neither real nor integer
            requires an HDF file.
        fields: The fields to be exported in the CSV file, without repetition,
            including `"name"`;
            `"type"` is added when a variable is not real.
            If empty, export all fields.
        delimiter: The string used to separate values for CSV files.
        append: If `False`, the file is truncated
            and the design space is exported.
            If `True` and the file does not contain a design space,
            the design space is exported
            and the rest of the file is left untouched.
            If `True` and the file already contains a design space,
            both design spaces must have the same structure
            (variables, sizes and types)
            and the same catalogs;
            the bounds are overwritten,
            and the current value is overwritten,
            or removed when the exported design space has none.
            This argument is ignored for CSV files.

    Raises:
        ValueError: If the HDF file already stores a design space with a
            different structure,
            or, if `append` is `True`, with different catalogs
            for the catalog variables,
            or, if the file is not an HDF file,
            if the design space has a variable that is neither real nor integer,
            if a field is unknown or repeated,
            or if `"name"` is not a field.
    """
    design_space.to_file(output_file, fields=fields, delimiter=delimiter, append=append)


def create_design_space() -> DesignSpace:
    """Create an empty design space.

    Returns:
        An empty design space.
    """
    from gemseo.space.design import DesignSpace

    return DesignSpace()


def create_random_space() -> RandomSpace:
    """Create an empty random space.

    Returns:
        An empty random space.
    """
    from gemseo.space.random import RandomSpace  # noqa: F811

    return RandomSpace()


def get_available_caches() -> list[str]:
    """Return the names of the available caches.

    Returns:
        The names of the available caches.
    """
    from gemseo.core.cache.factory import CacheFactory

    return CacheFactory().class_names


def create_cache(
    cache_type: str,
    name: str = "",
    **options: Any,
) -> BaseCache:
    """Return a cache.

    Args:
        cache_type: The type of the cache.
        name: The name to be given to the cache.
            If empty, use `cache_type`.
        **options: The options of the cache.

    Returns:
        The cache.
        +--------------+-----------------+
    """
    from gemseo.core.cache.factory import CacheFactory

    return CacheFactory().create(cache_type, name=name, **options)


def create_dataset(
    name: str = "",
    data: ndarray | StrPath = "",
    variable_names: str | Iterable[str] = (),
    variable_names_to_n_components: dict[str, int] = read_only_empty_dict,
    variable_names_to_group_names: dict[str, str] = read_only_empty_dict,
    delimiter: str = ",",
    header: bool = True,
    class_name: DatasetClassName = DatasetClassName.DATASET,
) -> Dataset:
    """Create a dataset from a NumPy array or a data file.

    Args:
        name: The name to be given to the dataset.
        data: The data to be stored in the dataset,
            either a NumPy array or a file path.
            If empty, return an empty dataset.
        variable_names: The names of the variables.
            If empty, use default names.
        variable_names_to_n_components: The number of components of the variables.
            If empty,
            assume that all the variables have a single component.
        variable_names_to_group_names: The groups of the variables.
            If empty, use
            [Dataset.default_group][gemseo.dataset.dataset.Dataset.default_group]
            for all the variables.
        delimiter: The field delimiter.
        header: If `True` and `data` is a string,
            read the variables names on the first line of the file.
        class_name: The name of the dataset class.

    Returns:
        The dataset generated from the NumPy array or data file.

    Raises:
        ValueError: If `data` is neither a file nor an array.
    """
    from gemseo.dataset.factory import dataset_factory

    dataset_class = dataset_factory.get_class(class_name)

    if isinstance(data, ndarray):
        dataset = dataset_class.from_array(
            data,
            variable_names=variable_names,
            variable_name_to_n_components=variable_names_to_n_components,
            variable_name_to_group_name=variable_names_to_group_names,
        )
    elif not data:
        dataset = dataset_class()
    elif isinstance(data, (PathLike, str)):
        data = Path(data)
        extension = data.suffix
        if extension == ".csv":
            dataset = dataset_class.from_csv(data, delimiter=delimiter)
        elif extension == ".txt":
            dataset = dataset_class.from_txt(
                data,
                variable_names=variable_names,
                variable_name_to_n_components=variable_names_to_n_components,
                variable_name_to_group_name=variable_names_to_group_names,
                delimiter=delimiter,
                header=header,
            )
        else:
            msg = (
                "The dataset can be created from a file with a .csv or .txt extension, "
                f"not {extension}."
            )
            raise ValueError(msg)
    else:
        msg = (
            "The dataset can be created from an array or a .csv or .txt file, "
            f"not a {type(data)}."
        )
        raise ValueError(msg)

    if name:
        dataset.name = name
    return dataset


def create_benchmark_dataset(
    dataset_type: DatasetType,
    **options: Any,
) -> Dataset:
    """Instantiate a dataset.

    Typically, benchmark datasets can be found in
    [gemseo.dataset.dataset][gemseo.dataset.dataset].

    Args:
        dataset_type: The type of the dataset.
        **options: The options for creating the dataset.

    Returns:
        The dataset.
    """
    from gemseo.problem.dataset.burgers import create_burgers_dataset
    from gemseo.problem.dataset.iris import create_iris_dataset
    from gemseo.problem.dataset.rosenbrock import create_rosenbrock_dataset

    return {
        DatasetType.BURGER: create_burgers_dataset,
        DatasetType.IRIS: create_iris_dataset,
        DatasetType.ROSENBROCK: create_rosenbrock_dataset,
    }[dataset_type](**options)


def import_database(
    file_path: StrPath,
    hdf_node_path: str = "",
) -> Database:
    """Load a database from an HDF file path.

    This file could be generated using
    [Database.to_hdf()][gemseo.core.problem.database.Database.to_hdf],
    [OptimizationProblem.to_hdf()][gemseo.optimization.problem.OptimizationProblem.to_hdf]
    or
    [MDOScenario.to_hdf()][gemseo.scenario.mdo.MDOScenario.to_hdf].

    Args:
        file_path: The path of the HDF file.
        hdf_node_path: The path of the HDF node from which
            the database should be exported.
            If empty, the root node is considered.

    Returns:
        The database.
    """
    from gemseo.core.problem.database import Database
    from gemseo.optimization.problem import OptimizationProblem

    try:
        return OptimizationProblem.from_hdf(
            file_path, hdf_node_path=hdf_node_path
        ).database
    except KeyError:
        return Database.from_hdf(file_path, hdf_node_path=hdf_node_path)


def compute_doe(
    variables_space: BaseVariableSpace | int,
    unit_sampling: bool = False,
    settings_model: BaseDOESettings | None = None,
    **settings: DriverSettingType,
) -> ndarray:
    """Compute a design of experiments (DOE) in a variables space.

    The space is sampled through its mapping from the unit hypercube,
    which is geometric for a
    [DesignSpace][gemseo.space.design.DesignSpace]
    and iso-probabilistic for a
    [RandomSpace][gemseo.space.random.RandomSpace].

    Args:
        variables_space: Either the variables space to be sampled or its dimension.
        unit_sampling: Whether to sample in the unit hypercube.
            If the value provided in `variables_space` is the dimension,
            the samples will be generated in the unit hypercube
            whatever the value of `unit_sampling`.
        settings_model: The DOE settings as a Pydantic model.
            If `None`, use `**settings`.
        **settings: The DOE settings,
            including the algorithm name (use the keyword `"algo_name"`).
            These arguments are ignored when `settings_model` is not `None`.

    Returns:
          The design of experiments
          whose rows are the samples and columns the variables.
    """
    from gemseo.doe.factory import doe_library_factory
    from gemseo.util.pydantic import get_algo_name

    algo_name = get_algo_name(settings_model, settings)
    library = doe_library_factory.create(algo_name)
    settings = create_model(
        library.ALGORITHM_INFOS[algo_name].settings_class,
        settings_model=settings_model,
        **settings,
    )
    if isinstance(variables_space, int):
        return library.sample_unit_hypercube(variables_space, settings=settings)

    return library.sample_space(
        variables_space, settings=settings, use_unit_samples=unit_sampling
    )


def _log_settings() -> str:
    from gemseo.core.algorithm.base_driver_library import BaseDriverLibrary
    from gemseo.core.discipline import Discipline
    from gemseo.core.function.evaluation_function import EvaluationFunction
    from gemseo.util.string import MultiLineString

    add_not_prefix = lambda x: "" if x else " not"  # noqa: E731
    text = MultiLineString()
    text.add("Settings")
    text.indent()
    text.add("Discipline")
    text.indent()
    text.add(
        "The caches are {}enabled.",
        add_not_prefix(Discipline.default_cache_type is not Discipline.CacheType.NONE),
    )
    text.add(
        "The counters are {}enabled.",
        add_not_prefix(_ExecutionStatistics.is_enabled),
    )
    text.add(
        "The input data are{} checked before running the discipline.",
        add_not_prefix(Discipline.validate_input_data),
    )
    text.add(
        "The output data are{} checked after running the discipline.",
        add_not_prefix(Discipline.validate_output_data),
    )
    text.dedent()
    text.add("EvaluationFunction")
    text.indent()
    text.add(
        "The counters are {}enabled.",
        add_not_prefix(EvaluationFunction.enable_statistics),
    )
    text.dedent()
    text.add("BaseDriverLibrary")
    text.indent()
    text.add(
        "The progress bar is {}enabled.",
        add_not_prefix(BaseDriverLibrary.enable_progress_bar),
    )
    return str(text)


def configure(
    enable_discipline_statistics: bool = _enable_discipline_statistics,
    enable_function_statistics: bool = _enable_function_statistics,
    enable_progress_bar: bool = _enable_progress_bar,
    enable_discipline_cache: bool = _enable_discipline_cache,
    validate_input_data: bool = _validate_input_data,
    validate_output_data: bool = _validate_output_data,
    check_desvars_bounds: bool = _check_desvars_bounds,
    enable_parallel_execution: bool = _enable_parallel_execution,
    enable_discipline_status: bool = _enable_discipline_status,
) -> None:
    """Set the configuration of GEMSEO.

    Args:
        enable_discipline_statistics: Whether to record execution statistics of the
            disciplines such as the execution time,
            the number of executions and the number of linearizations.
        enable_function_statistics: Whether to record the statistics
            attached to the functions,
            in charge of counting their number of evaluations.
        enable_progress_bar: Whether to enable the progress bar
            attached to the drivers,
            in charge to log the execution of the process:
            iteration, execution time and objective value.
        enable_discipline_cache: Whether to enable the discipline cache.
        validate_input_data: Whether to validate the input data of a discipline
            before execution.
        validate_output_data: Whether to validate the output data of a discipline
            after execution.
        check_desvars_bounds: Whether to check the membership of design variables
            in the bounds when evaluating the functions in
            [EvaluationProblem][gemseo.core.problem.evaluation.EvaluationProblem].
        enable_parallel_execution: Whether to let GEMSEO
            use parallelism (multi-processing or multi-threading) by default.
        enable_discipline_status: Whether to enable discipline statuses.
    """
    warnings.warn(
        "configure() is deprecated; use gemseo.configuration instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    configuration.check_desvars_bounds = check_desvars_bounds
    configuration.enable_discipline_cache = enable_discipline_cache
    configuration.enable_discipline_statistics = enable_discipline_statistics
    configuration.enable_discipline_status = enable_discipline_status
    configuration.enable_function_statistics = enable_function_statistics
    configuration.enable_parallel_execution = enable_parallel_execution
    configuration.enable_progress_bar = enable_progress_bar
    configuration.validate_input_data = validate_input_data
    configuration.validate_output_data = validate_output_data


def wrap_discipline_in_job_scheduler(
    discipline: Discipline,
    scheduler_name: str,
    workdir_path: StrPath,
    **options: Any,
) -> JobSchedulerDiscipline:
    """Wrap the discipline within another one to delegate its execution to a job
    scheduler.

    The discipline is serialized to the disk, its input too, then a job file is
    created from a template to execute it with the provided options.
    The submission command is launched, it will setup the environment, deserialize
    the discipline and its inputs, execute it and serialize the outputs.
    Finally, the deserialized outputs are returned by the wrapper.

    Process classes such as [BaseMDA][gemseo.mda.core.base.BaseMDA] inherit from
    [Discipline][gemseo.core.discipline.discipline.Discipline] so can be sent to HPCs in this way.

    The job scheduler template script can be provided directly or the predefined
    templates file names in gemseo.wrapper.job_scheduler.template can be used.
    SLURM and LSF templates are provided, but one can use other job schedulers
    or to customize the scheduler commands according to the user needs
    and infrastructure requirements.

    The command to submit the job can also be overloaded.

    Args:
        discipline: The discipline to wrap in the job scheduler.
        scheduler_name: The name of the job scheduler (for instance LSF, SLURM, PBS).
        workdir_path: The path to the workdir.
        **options: The submission options.

    Raises:
        OSError: if the job template does not exist.

    Warning:
        This method serializes the passed discipline so it has to be serializable.
        All disciplines provided in GEMSEO are serializable but it is possible that
        custom ones are not and this will make the submission proess fail.
        Also,
        see [Handling paths for cross-platforms][handling-paths-for-different-oses].
    """  # noqa:D205 D212 D415 E501
    from gemseo.discipline.wrapper.job_scheduler.factory import (
        JobSchedulerDisciplineFactory,
    )

    return JobSchedulerDisciplineFactory().wrap_discipline(
        discipline=discipline,
        scheduler_name=scheduler_name,
        workdir_path=workdir_path,
        **options,
    )


def create_scenario_result(
    scenario: MDOScenario | StrPath,
    name: str = "",
    **options: Any,
) -> ScenarioResult | None:
    """Create the result of a scenario execution.

    Args:
        scenario: The scenario to post-process or its path to its HDF5 file.
        name: The class name of the
            [ScenarioResult][gemseo.scenario.scenario_result.scenario_result.ScenarioResult].
            If empty,
            use the
            [default_scenario_result_class_name][gemseo.formulation.core.base.BaseFormulation.default_scenario_result_class_name]
            of the
            [BaseMDOFormulation][gemseo.formulation.core.base_mdo.BaseMDOFormulation]
            attached to the [MDOScenario][gemseo.scenario.mdo.MDOScenario].
        **options: The options of the
            [ScenarioResult][gemseo.scenario.scenario_result.scenario_result.ScenarioResult].

    Returns:
        The result of a scenario execution or `None` if not yet executed`.
    """
    # TODO: use Scenario.get_result
    if scenario.optimization_result is None:
        return None

    from gemseo.scenario.scenario_result.factory import ScenarioResultFactory

    return ScenarioResultFactory().create(
        name or scenario.formulation.default_scenario_result_class_name,
        scenario=scenario,
        **options,
    )


def sample_disciplines(
    disciplines: Sequence[Discipline],
    input_space: BaseVariableSpace,
    output_names: str | Iterable[str],
    formulation_name: str = "MDF",
    formulation_settings: StrKeyMapping = read_only_empty_dict,
    name: str = "Sampling",
    backup_settings: BackupSettings | None = None,
    algo_settings_model: BaseDOESettings | None = None,
    **algo_settings: Any,
) -> IODataset:
    """Sample a set of disciplines associated with an MDO formulation.

    Args:
        disciplines: The disciplines to be sampled.
        input_space: The input space on which to sample the discipline.
        output_names: The names of the outputs of interest.
        formulation_name: The name of the MDO formulation.
        formulation_settings: The settings of the MDO formulation.
            If empty, use the default ones.
        name: The name of the returned dataset.
            If empty, use the name of the discipline.
        backup_settings: The settings of the backup file to store the evaluations
            if any.
        algo_settings_model: The DOE settings as a Pydantic model.
            If `None`, use `**settings`.
        **algo_settings: The DOE settings.
            These arguments are ignored when `settings_model` is not `None`.

    Returns:
        The input-output samples of the disciplines.
    """
    settings = dict(formulation_settings)
    from gemseo.formulation.factory import mdo_formulation_factory
    from gemseo.scenario.evaluation import EvaluationScenario
    from gemseo.util.string import convert_strings_to_iterable

    formulation_class = mdo_formulation_factory.get_class(formulation_name)
    formulation_settings = formulation_class.settings_class(**settings)
    scenario = EvaluationScenario(
        disciplines,
        input_space,
        name=name,
        formulation_settings=formulation_settings,
    )
    for output_name in convert_strings_to_iterable(output_names):
        scenario.add_observable(output_name)

    if not algo_settings_model:
        if "log_problem" not in algo_settings:
            algo_settings["log_problem"] = False

        if "use_one_line_progress_bar" not in algo_settings:
            algo_settings["use_one_line_progress_bar"] = True

    if backup_settings is not None and backup_settings.file_path:
        scenario.set_backup_settings(
            backup_settings.file_path,
            at_each_iteration=backup_settings.at_each_iteration,
            at_each_function_call=backup_settings.at_each_function_call,
            erase=backup_settings.erase,
            load=backup_settings.load,
        )

    if algo_settings_model is None:
        algo_name = algo_settings.pop("algo_name")
        factory = DOELibraryFactory()
        algo_settings_model = factory.create_settings(algo_name, **algo_settings)

    scenario.execute(algo_settings_model)
    return scenario.formulation.problem.to_dataset(name=name, export_gradients=True)


def generate_xdsm(
    process: EvaluationScenario | BaseDiscipline,
    directory_path: StrPath = ".",
    file_name: str = "xdsm",
    show_html: bool = False,
    save_html: bool = True,
    save_json: bool = False,
    save_pdf: bool = False,
    pdf_build: bool = True,
    pdf_cleanup: bool = True,
    pdf_batchmode: bool = True,
) -> XDSM:
    """Visualize a disciplinary process using an XDSM diagram.

    An XDSM (eXtended Design Structure Matrix) diagram
    describes the data flow and execution sequence of a multidisciplinary process.
    The main multidisciplinary disciplinary process is the scenario.
    However,
    GEMSEO can also create an XDSM from a discipline.
    In this case,
    it will be supplemented by a block named *Caller*
    that calls this discipline using all of its inputs
    and receives all of its outputs from it.

    Args:
        process: The multidisciplinary process,
            which can be either a scenario or a discipline.
        directory_path: The path of the directory to save the files.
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
        The XDSM diagram of the multidisciplinary process.
    """
    from gemseo.util.xdsm.xdsmizer import XDSMizer

    return XDSMizer(process).run(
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


def set_data_converters(
    to_array: dict[str, Callable[[Any], NumberArray]],
    from_array: dict[str, Callable[[NumberArray], Any]],
    to_size: dict[str, Callable[[Any], int]],
) -> None:
    """Set data converters for custom disciplines variable types.

    Natively, GEMSEO supports disciplines that have the following variable types:
    `int`, `float`, `complex`, `str` and 1D NumPy array.
    Using custom variable types may require to add converters to transform the value of
    a variable to a 1D NumPy array back and forth, as well as to provide the size of the
    expected 1D NumPy array.

    See this
    [example][use-data-converters].

    Warning:
        The converters are stored as global state shared by every grammar and
        discipline, and are keyed only by variable name.
        Two variables sharing the same name will therefore use the same converters,
        regardless of the discipline they belong to.
        Each call replaces the previously set converters rather than merging with
        them; pass all the converters in a single call.

    Args:
        to_array: The mapping from disciplines variable names
            to functions converting a variable value to an array.
        from_array: The mapping from discipline variable names
            to functions converting an array to a variable value.
        to_size: The mapping from disciplines variable names
            to functions returning the size of a variable value.
    """
    from gemseo.core.data_converter.base import BaseDataConverter

    BaseDataConverter.value_to_array_converters = to_array
    BaseDataConverter.array_to_value_converters = from_array
    BaseDataConverter.value_size_getters = to_size
