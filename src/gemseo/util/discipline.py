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

"""Discipline utilities."""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import starmap
from typing import TYPE_CHECKING
from typing import Any
from typing import Final
from typing import NamedTuple
from uuid import uuid4

from pandas import read_csv
from pandas import read_excel
from prettytable import PrettyTable

from gemseo.core.discipline.data_processor import NameMapping
from gemseo.core.discipline.discipline import Discipline
from gemseo.core.discipline.namespace import namespaces_separator
from gemseo.util.repr_html import repr_html_wrapper
from gemseo.util.string import pretty_repr

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import Self

    from pandas import DataFrame

    from gemseo.core._base_monitored_process import BaseMonitoredProcess
    from gemseo.core.discipline.base_discipline import BaseDiscipline
    from gemseo.core.grammar.base import BaseGrammar
    from gemseo.formulation.core.base import BaseFormulation
    from gemseo.scenario.mdo import MDOScenario
    from gemseo.util.typing import StrKeyMapping
    from gemseo.util.typing import StrPath

# TODO: API: limit the type annotations of the disciplines arguments to
# Iterable[BaseDiscipline].

logger = logging.getLogger(__name__)


class DummyDiscipline(Discipline):
    """A dummy discipline that does nothing."""

    def __init__(
        self,
        name: str = "",
        input_names: Iterable[str] = (),
        output_names: Iterable[str] = (),
    ) -> None:
        """
        Args:
            input_names: The names of the input variables, if any.
            output_names: The names of the output variables, if any.
        """  # noqa: D205 D212 D415
        super().__init__(name=name)
        self.io.input_grammar.update_from_names(input_names)
        self.io.output_grammar.update_from_names(output_names)

    def _run(self, input_data: StrKeyMapping) -> StrKeyMapping | None:
        pass


def __get_all_disciplines(
    disciplines: Iterable[Discipline | MDOScenario],
    skip_scenarios: bool,
) -> list[Discipline]:
    """Return the non-scenario disciplines or also the disciplines of the scenario ones.

    Args:
        disciplines: The disciplines including potentially
            [MDOScenario][gemseo.scenario.mdo.MDOScenario] objects.
        skip_scenarios: If `True`,
            skip the
            [MDOScenario][gemseo.scenario.mdo.MDOScenario] objects.
            Otherwise, return their disciplines.

    Returns:
        The non-scenario disciplines
        or also the disciplines of the scenario ones if any and `skip_scenario=False`.
    """
    from gemseo.scenario.mdo import MDOScenario

    non_scenarios = [disc for disc in disciplines if not isinstance(disc, MDOScenario)]
    scenarios = [disc for disc in disciplines if isinstance(disc, MDOScenario)]

    if skip_scenarios:
        return non_scenarios

    disciplines_in_scenarios = list(
        set.union(*(set(scenario.disciplines) for scenario in scenarios))
    )
    return disciplines_in_scenarios + non_scenarios


def get_all_inputs(
    disciplines: Iterable[Discipline],
    skip_scenarios: bool = True,
) -> list[str]:
    """Return all the input names of the disciplines.

    Args:
        disciplines: The disciplines including potentially
            [MDOScenario][gemseo.scenario.mdo.MDOScenario] objects.
        skip_scenarios: If `True`,
            skip the
            [MDOScenario][gemseo.scenario.mdo.MDOScenario] objects.
            Otherwise, consider their disciplines.

    Returns:
        The names of the inputs.
    """
    return sorted(
        set.union(
            *(
                set(discipline.io.input_grammar)
                for discipline in __get_all_disciplines(
                    disciplines, skip_scenarios=skip_scenarios
                )
            )
        )
    )


def get_all_outputs(
    disciplines: Iterable[Discipline | MDOScenario],
    skip_scenarios: bool = True,
) -> list[str]:
    """Return all the output names of the disciplines.

    Args:
        disciplines: The disciplines including potentially
            [MDOScenario][gemseo.scenario.mdo.MDOScenario] objects.
        skip_scenarios: If `True`,
            skip the
            [MDOScenario][gemseo.scenario.mdo.MDOScenario] objects.
            Otherwise, consider their disciplines.

    Returns:
        The names of the outputs.
    """
    return sorted(
        set.union(
            *(
                set(discipline.io.output_grammar)
                for discipline in __get_all_disciplines(
                    disciplines, skip_scenarios=skip_scenarios
                )
            )
        )
    )


def get_sub_disciplines(
    disciplines: Iterable[BaseMonitoredProcess | BaseFormulation],
    recursive: bool = False,
) -> list[BaseMonitoredProcess]:
    """Replace disciplines by the disciplines they are made of.

    A discipline exposing a non-empty `disciplines` attribute is replaced by these
    disciplines, which can be composite themselves;
    this covers
    [ProcessDiscipline][gemseo.core.discipline.process_discipline.ProcessDiscipline],
    [EvaluationScenario][gemseo.scenario.evaluation.EvaluationScenario]
    and [BaseFormulation][gemseo.formulation.core.base.BaseFormulation] objects.
    Anything else is kept as is.

    Args:
        disciplines: The disciplines to flatten.
        recursive: Whether to descend until reaching disciplines containing no
            other discipline, so that the result contains no composite discipline.
            Otherwise, descend by one level only
            and the result can contain composite disciplines.

    Returns:
        The disciplines, without duplicates, in order of first appearance.
    """
    sub_disciplines = []
    for discipline in disciplines:
        inner_disciplines = getattr(discipline, "disciplines", ())
        if not inner_disciplines:
            sub_disciplines.append(discipline)
        elif recursive:
            sub_disciplines.extend(
                get_sub_disciplines(inner_disciplines, recursive=True)
            )
        else:
            sub_disciplines.extend(inner_disciplines)

    return list(dict.fromkeys(sub_disciplines))


_message: Final[str] = "Two disciplines, among which {}, compute the same outputs: {}"


def check_disciplines_consistency(
    disciplines: Iterable[Discipline],
    log_message: bool,
    raise_error: bool,
) -> bool:
    """Check if disciplines are consistent.

    The disciplines are consistent
    if each output is computed by one and only one discipline.

    Args:
        disciplines: The disciplines of interest.
        log_message: Whether to log a message when the disciplines are not consistent.
        raise_error: Whether to raise an error when the disciplines are not consistent.

    Returns:
        Whether the disciplines are consistent.

    Raises:
        ValueError: When two disciplines compute the same output
            and `raise_error` is `True`.
    """
    output_names_until_now = set()
    for discipline in disciplines:
        new_output_names = set(discipline.io.output_grammar)
        already_existing_output_names = new_output_names & output_names_until_now
        if already_existing_output_names:
            if raise_error:
                raise ValueError(
                    _message.format(discipline.name, already_existing_output_names)
                )

            if log_message:
                logger.warning(
                    _message.replace("{}", "%s"),
                    discipline.name,
                    already_existing_output_names,
                )

            return False

        output_names_until_now |= new_output_names

    return True


class VariableRenamer:
    """Renamer of discipline input and output variable names."""

    __translations: tuple[VariableTranslation, ...]
    """The translations of the discipline input and output variables."""

    __translators: Mapping[str, tuple[Mapping[str, str], Mapping[str, str]]]
    """The translators."""

    def __init__(self) -> None:  # noqa: D107
        self.__translations = ()
        self.__translators = defaultdict(lambda: ({}, {}))

    def __get_pretty_table(self) -> PrettyTable:
        """Return a tabular view.

        Returns:
            A tabular view of the variable renamer.
        """
        pretty_table = PrettyTable()
        pretty_table.field_names = [
            "Discipline name",
            "Is input?",
            "Variable name",
            "New variable name",
        ]
        for translation in self.__translations:
            pretty_table.add_row([
                translation.discipline_name,
                translation.is_input,
                translation.variable_name,
                translation.new_variable_name,
            ])

        return pretty_table

    def __repr__(self) -> str:
        return str(self.__get_pretty_table())

    def _repr_html_(self) -> str:
        return repr_html_wrapper.format(self.__get_pretty_table().get_html_string())

    @property
    def translations(self) -> tuple[VariableTranslation, ...]:
        """The translations of the discipline input and output variables."""
        return self.__translations

    @property
    def translators(self) -> Mapping[str, tuple[Mapping[str, str], Mapping[str, str]]]:
        """The translators.

        As
        ```python
        {
            discipline_name: (
                {input_name: new_input_name, ...},
                {output_name: new_output_name, ...}
            ),
            ...
        }
        ```
        """
        return self.__translators

    @classmethod
    def from_translations(
        cls, *translations: VariableTranslation | tuple[str, bool, str, str]
    ) -> VariableRenamer:
        """Create from translations.

        Args:
            *translations: The translations
                of the discipline input and output variables.
                If `tuple`, formatted as
                `(discipline_name, is_input, variable_name, new_variable_name)`.

        Returns:
            A renamer.
        """
        renamer = cls()
        for translation in translations:
            renamer.add_translation(translation)

        return renamer

    @classmethod
    def from_dictionary(
        cls,
        translations: Mapping[str, tuple[Mapping[str, str], Mapping[str, str]]],
    ) -> VariableRenamer:
        """Create from dictionaries.

        Args:
            translations: The translations of the discipline input and output variables.

                Formatted as
                ```python
                {
                    discipline_name: (
                        {input_name: new_input_name, ...},
                        {output_name: new_output_name, ...}
                    ),
                    ...
                }
                ```

        Returns:
            A renamer.
        """
        renamer = cls()
        for discipline_name, translation_dicts in translations.items():
            renamer.add_translations_by_discipline(discipline_name, *translation_dicts)

        return renamer

    @classmethod
    def from_spreadsheet(cls, file_path: StrPath) -> Self:
        """Create from a spreadsheet file.

        Structured as
        `discipline_name, is_input, variable_name, new_variable_name`.
        The `is_input` column must contain either `True` or `False`;
        any other value raises a `TypeError`.

        Args:
            file_path: The path to the spreadsheet file.

        Returns:
            A renamer.
        """
        return cls.__from_dataframe(read_excel(file_path, header=None))

    @classmethod
    def from_csv(cls, file_path: StrPath, sep: str = ",") -> Self:
        """Create from a CSV file.

        Structured as
        `discipline_name, is_input, variable_name, new_variable_name`.
        The `is_input` column must contain either `True` or `False`;
        any other value raises a `TypeError`.

        Args:
            file_path: The path to the CSV file.
            sep: The separator character.

        Returns:
            A renamer.
        """
        return cls.__from_dataframe(read_csv(file_path, sep=sep, header=None))

    @classmethod
    def __from_dataframe(cls, dataframe: DataFrame) -> Self:
        """Create from a pandas dataframe.

        Args:
            dataframe: A pandas dataframe.

        Returns:
            A renamer.
        """
        translations = [
            VariableTranslation(
                discipline_name=discipline_name,
                is_input=is_input,
                variable_name=variable_name,
                new_variable_name=new_variable_name,
            )
            for (
                discipline_name,
                is_input,
                variable_name,
                new_variable_name,
            ) in dataframe.to_numpy()
        ]
        return cls.from_translations(*translations)

    def add_translation(
        self,
        translation: VariableTranslation | tuple[str, bool, str, str],
    ) -> None:
        """Add a translation.

        Args:
            translation: A variable translation.
                If `tuple`, formatted as
                    `(discipline_name, is_input, variable_name, new_variable_name)`.

        Raises:
            TypeError: When `is_input` is neither `True` nor `False`.
            ValueError: When a variable has already been renamed.
        """
        if not isinstance(translation, VariableTranslation):
            translation = VariableTranslation(
                discipline_name=translation[0],
                is_input=translation[1],
                variable_name=translation[2],
                new_variable_name=translation[3],
            )

        if not isinstance(translation.is_input, bool):
            msg = (
                f"In discipline {translation.discipline_name!r}, "
                f"the translation of the variable {translation.variable_name!r} "
                f"uses {translation.is_input!r} to try to differentiate an input "
                f"from an output; expected the boolean `True` or `False`."
            )
            raise TypeError(msg)

        self.__translations = (*self.__translations, translation)

        translator = self.__translators[translation.discipline_name]
        new_variable_name = translator[not translation.is_input].get(
            translation.variable_name
        )
        if new_variable_name is not None:
            msg = (
                f"In discipline {translation.discipline_name!r}, "
                f"the variable {translation.variable_name!r} cannot be renamed "
                f"to {translation.new_variable_name!r} "
                f"because it has already been renamed to {new_variable_name!r}."
            )
            if new_variable_name == translation.new_variable_name:
                logger.warning(msg)
            else:
                raise ValueError(msg)

        translator[not translation.is_input][translation.variable_name] = (
            translation.new_variable_name
        )  # noqa: E501

    def add_translations_by_discipline(
        self,
        discipline_name: str,
        input_name_to_new_input_name: Mapping[str, str],
        output_name_to_new_output_name: Mapping[str, str],
    ) -> None:
        """Add one or more translations for a given discipline.

        Args:
            discipline_name: The name of the discipline.
            input_name_to_new_input_name: The new input name bound
                to the old input name.
            output_name_to_new_output_name: The new output name bound
                to the old output name.
        """
        for is_input, mapping in (
            (True, input_name_to_new_input_name),
            (False, output_name_to_new_output_name),
        ):
            for variable_name, new_variable_name in mapping.items():
                self.add_translation(
                    VariableTranslation(
                        discipline_name=discipline_name,
                        is_input=is_input,
                        variable_name=variable_name,
                        new_variable_name=new_variable_name,
                    )
                )

    def add_translations_by_variable(
        self,
        new_variable_name: str,
        discipline_name_and_io_mapping: Mapping[str, tuple[str, bool]],
    ) -> None:
        """Add one or more translations for a same variable.

        Args:
            new_variable_name: The new name of the variable
                to rename discipline variables.
            discipline_name_and_io_mapping: The `(variable_name, is_input)` pair
                bound to the discipline name,
                where `is_input` is `True` for an input variable
                and `False` for an output one.
        """
        for discipline_name, io_mapping in discipline_name_and_io_mapping.items():
            variable_name, is_input = io_mapping
            self.add_translation(
                VariableTranslation(
                    discipline_name=discipline_name,
                    is_input=is_input,
                    variable_name=variable_name,
                    new_variable_name=new_variable_name,
                )
            )


class VariableTranslation(NamedTuple):
    """The translation of a discipline input or output variable."""

    discipline_name: str
    """The name of the discipline."""

    is_input: bool
    """Identifier to check if the translation refers to an input or output variable."""

    variable_name: str
    """The name of the variable."""

    new_variable_name: str
    """The new name of the variable."""

    def __repr__(self) -> str:
        return (
            f"{self.discipline_name!r}.{self.is_input!r}.{self.variable_name!r}"
            f"={self.new_variable_name!r}"
        )


def rename_discipline_variables(
    disciplines: Iterable[BaseDiscipline],
    translators: Mapping[str, Sequence[Mapping[str, str]]],
) -> None:
    """Rename input and output variables of disciplines.

    The execution and the linearization of a discipline use the new names,
    while the methods `gemseo.core.discipline.discipline.Discipline._run()`
    and `gemseo.core.discipline.discipline.Discipline._compute_jacobian()`
    of the discipline keep using the original ones;
    `gemseo.core.discipline.discipline.Discipline._compute_jacobian()`
    uses the new ones when the discipline has namespaces.
    The data processor of the discipline, if any, is kept,
    and a discipline can be renamed several times.

    The translators are checked before renaming anything,
    so the disciplines are left unchanged when this function raises.
    A new name can be the current name of another renamed variable,
    e.g. to swap the names of two variables.
    A discipline passed several times is renamed once.

    Args:
        disciplines: The disciplines.
        translators: The translators.
            Formatted as
            ```python
            {
                discipline_name: (
                    {input_name: new_input_name, ...},
                    {output_name: new_output_name, ...}
                ),
                ...
            }
            ```

    Raises:
        TypeError: When a translator is not a pair of mappings
            or a `new_variable_name` is not a string;
            the problems that would raise a `ValueError` are added as a note.
        ValueError: When a translator uses a `variable_name` that does not exist,
            a `new_variable_name` containing the namespace separator,
            a `new_variable_name` that another variable of the same grammar
            would have after renaming,
            or a grammar that the translator of another discipline renames too.
    """
    disciplines_and_translators = []
    type_error_messages = []
    value_error_messages = []
    discipline_ids = set()
    discipline_names = set()
    renamed_grammar_ids = set()
    for discipline in disciplines:
        if id(discipline) in discipline_ids:
            continue

        discipline_ids.add(id(discipline))
        discipline_names.add(discipline_name := discipline.name)
        translator = translators.get(discipline_name)
        if translator is None:
            logger.warning("The discipline '%s' has no translator.", discipline_name)
            continue

        messages = __check_translator_type(discipline_name, translator)
        if messages:
            type_error_messages.extend(messages)
            continue

        input_names, output_names = translator
        for io_type, grammar, mapping in (
            ("input", discipline.io.input_grammar, input_names),
            ("output", discipline.io.output_grammar, output_names),
        ):
            value_error_messages.extend(
                __check_mapping(discipline_name, io_type, grammar, mapping)
            )
            if not mapping:
                continue

            if id(grammar) in renamed_grammar_ids:
                value_error_messages.append(
                    f"The {io_type} grammar of the discipline {discipline_name!r} "
                    "is shared with another discipline to rename."
                )
            else:
                renamed_grammar_ids.add(id(grammar))

        disciplines_and_translators.append((discipline, translator))

    for discipline_name in translators:
        if discipline_name not in discipline_names:
            logger.warning(
                "The translator of the discipline '%s' is not used "
                "because no discipline has this name.",
                discipline_name,
            )

    if type_error_messages:
        msg = __join_error_messages(type_error_messages)
        error = TypeError(msg)
        if value_error_messages:
            error.add_note(__join_error_messages(value_error_messages))

        raise error

    if value_error_messages:
        msg = __join_error_messages(value_error_messages)
        raise ValueError(msg)

    for discipline, translator in disciplines_and_translators:
        input_names, output_names = translator
        __rename_elements(discipline.io.input_grammar, input_names)
        __rename_elements(discipline.io.output_grammar, output_names)
        data_processor = discipline.io.data_processor
        if isinstance(data_processor, NameMapping):
            # The discipline has already been renamed:
            # the new names are mapped to the names used by its _run() method.
            global_to_local_mappings = (
                data_processor.input_mapping,
                data_processor.output_mapping,
            )
            data_processor = data_processor.data_processor
        else:
            global_to_local_mappings = ({}, {})

        discipline.io.data_processor = NameMapping(
            *starmap(
                _rename_global_names,
                zip(global_to_local_mappings, translator, strict=True),
            ),
            data_processor,
        )


def _rename_global_names(
    global_to_local: Mapping[str, str], name_to_new_name: Mapping[str, str]
) -> dict[str, str]:
    """Rename the global names of a mapping from global names to local names.

    Args:
        global_to_local: The mapping from the global names to the local names;
            a global name missing from it is also the local name.
        name_to_new_name: The mapping from the global names to the new global names.

    Returns:
        The mapping from the new global names to the local names.
    """
    return {
        name: local_name
        for name, local_name in global_to_local.items()
        if name not in name_to_new_name
    } | {
        new_name: global_to_local.get(name, name)
        for name, new_name in name_to_new_name.items()
    }


def __check_translator_type(discipline_name: str, translator: Any) -> tuple[str, ...]:
    """Check that a translator is a pair of mappings to strings.

    Args:
        discipline_name: The name of the discipline.
        translator: The translator.

    Returns:
        The error messages, if any.
    """
    if not (
        isinstance(translator, Sequence)
        and len(translator) == 2
        and all(isinstance(mapping, Mapping) for mapping in translator)
    ):
        return (
            (
                f"The translator of the discipline {discipline_name!r} "
                "must be a pair of mappings, "
                "the first one for the input variables "
                "and the second one for the output variables; "
                f"got {translator!r}."
            ),
        )

    return tuple(
        f"The discipline {discipline_name!r} cannot rename "
        f"the {io_type} variable {name!r} to {new_name!r} "
        "because a name must be a string."
        for io_type, mapping in zip(("input", "output"), translator, strict=True)
        for name, new_name in mapping.items()
        if not isinstance(new_name, str)
    )


def __check_mapping(
    discipline_name: str,
    io_type: str,
    grammar: BaseGrammar,
    mapping: Mapping[str, str],
) -> tuple[str, ...]:
    """Check a mapping from current names to new names of grammar elements.

    Args:
        discipline_name: The name of the discipline.
        io_type: Either `"input"` or `"output"`.
        grammar: The grammar.
        mapping: The new names bound to the current names.

    Returns:
        The error messages, if any.
    """
    error_messages = [
        f"The discipline {discipline_name!r} has no {io_type} variable {name!r}."
        for name in mapping
        if name not in grammar
    ]
    error_messages.extend(
        f"The discipline {discipline_name!r} cannot rename "
        f"the {io_type} variable {name!r} to {new_name!r} "
        f"because a name cannot contain {namespaces_separator!r}."
        for name, new_name in mapping.items()
        if namespaces_separator in new_name
    )
    new_name_to_names = defaultdict(list)
    for name in grammar:
        new_name_to_names[mapping.get(name, name)].append(name)

    error_messages.extend(
        f"The discipline {discipline_name!r} would have several {io_type} variables "
        f"named {new_name!r}: {pretty_repr(names)}."
        for new_name, names in new_name_to_names.items()
        if len(names) > 1
    )
    return tuple(error_messages)


def __join_error_messages(error_messages: Iterable[str]) -> str:
    """Join error messages into the message of a single error.

    Args:
        error_messages: The error messages.

    Returns:
        The message of the error.
    """
    # Several disciplines can have the same name and the same problem.
    errors = "\n".join(f"- {message}" for message in dict.fromkeys(error_messages))
    return f"The translators cannot be applied:\n{errors}"


def __rename_elements(grammar: BaseGrammar, mapping: Mapping[str, str]) -> None:
    """Rename grammar elements through temporary names.

    The temporary names allow a new name to be the current name of a renamed element.

    Args:
        grammar: The grammar.
        mapping: The new names bound to the current names.
    """
    prefix = uuid4().hex
    for i, name in enumerate(mapping):
        grammar.rename_element(name, f"{prefix}{i}")

    for i, new_name in enumerate(mapping.values()):
        grammar.rename_element(f"{prefix}{i}", new_name)


@dataclass
class DisciplineVariableProperties:
    """The properties of a discipline variable."""

    current_name: str
    """The current name of the variable."""

    current_name_without_namespace: str
    """The current name of the variable without namespace."""

    description: str
    """The description of the variable."""

    original_name: str
    """The original name of the variable."""


def get_discipline_variable_properties(
    discipline: Discipline,
) -> tuple[
    dict[str, DisciplineVariableProperties], dict[str, DisciplineVariableProperties]
]:
    """Return the properties of the input and output variables of a discipline.

    Args:
        discipline: The discipline.

    Returns:
        The properties of the input variables,
        then the properties of the output variables.
    """
    input_name_to_properties = {}
    output_name_to_properties = {}
    data_processor = discipline.io.data_processor
    is_name_mapping = isinstance(data_processor, NameMapping)
    if is_name_mapping:
        mappings = (data_processor.input_mapping, data_processor.output_mapping)

    for is_output, (grammar, name_to_properties) in enumerate(
        zip(
            (discipline.io.input_grammar, discipline.io.output_grammar),
            (input_name_to_properties, output_name_to_properties),
            strict=False,
        )
    ):
        from_namespaced = grammar.from_namespaced
        for current_name in grammar:
            current_name_without_namespace = from_namespaced.get(
                current_name, current_name
            )

            if is_name_mapping:
                original_name = mappings[is_output].get(
                    current_name_without_namespace, current_name_without_namespace
                )
            else:
                original_name = current_name_without_namespace

            name_to_properties[current_name] = DisciplineVariableProperties(
                current_name=current_name,
                current_name_without_namespace=current_name_without_namespace,
                original_name=original_name,
                description=grammar.descriptions.get(current_name, ""),
            )

    return input_name_to_properties, output_name_to_properties


def update_default_input_values(
    disciplines: Iterable[Discipline],
    input_name_to_default_value: StrKeyMapping,
    input_names: Iterable[str] = (),
) -> None:
    """Update the default values of certain inputs of given disciplines.

    Args:
        disciplines: The disciplines.
        input_name_to_default_value: The mapping
            between the names of the input variables and their default input values.
        input_names: The names of the input variables to be considered.
            If empty, all the input variables are considered.
    """
    input_names = input_names or set(input_name_to_default_value)
    for discipline in disciplines:
        defaults = discipline.io.input_grammar.defaults
        for input_name in set(discipline.io.input_grammar).intersection(input_names):
            defaults[input_name] = input_name_to_default_value[input_name]
