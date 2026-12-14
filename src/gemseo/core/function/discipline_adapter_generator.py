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
#        :author: Francois Gallard, Charlie Vanaret
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
"""A class to create function from a discipline."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING
from typing import ClassVar

from gemseo.core.function.discipline_adapter import DisciplineAdapter
from gemseo.space._catalog_input import get_fed_input_names
from gemseo.space.catalog._input import raise_errors
from gemseo.util.constant import read_only_empty_dict
from gemseo.util.string import pretty_str

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Mapping
    from collections.abc import MutableMapping
    from collections.abc import Sequence

    from numpy import ndarray

    from gemseo.core.discipline import Discipline
    from gemseo.core.grammar.base import BaseGrammar
    from gemseo.space.catalog.catalog import Catalog
    from gemseo.space.variable.base_categorical import BaseCategoricalVariable


class DisciplineAdapterGenerator:
    """A generator of discipline adapter.

    Given a discipline,
    a
    [DisciplineAdapter][gemseo.core.function.discipline_adapter.DisciplineAdapter]
    computes specific outputs from specific inputs.
    """

    discipline: Discipline
    """The discipline from which to generate discipline adapters."""

    _adapter_class: ClassVar[type[DisciplineAdapter]] = DisciplineAdapter
    """The class of discipline adapter generated."""

    __name_to_size: MutableMapping[str, int]
    """The map from an input name to its size, if known."""

    __name_to_categorical_variable: Mapping[str, BaseCategoricalVariable]
    """The map from the name of a categorical input to its variable."""

    __name_to_weighted_catalog: Mapping[str, Catalog]
    """The map from the name of a weights input to its catalog."""

    def __init__(
        self,
        discipline: Discipline,
        name_to_size: MutableMapping[str, int] = read_only_empty_dict,
        name_to_categorical_variable: Mapping[
            str, BaseCategoricalVariable
        ] = read_only_empty_dict,
        name_to_weighted_catalog: Mapping[str, Catalog] = read_only_empty_dict,
    ) -> None:
        """
        Args:
            discipline: The discipline from which to generate discipline adapters.
            name_to_size: The sizes of the input variables.
                If empty,
                determine them from the default inputs and local data of the discipline.
            name_to_categorical_variable: The map
                from the name of a categorical input to its variable;
                the discipline receives its label
                instead of its position in the input vector.
                If empty, no input is categorical.
                A name cannot be both in this map and in `name_to_weighted_catalog`.
                A catalog input that is not a discipline input is accepted
                when the numerical properties of its catalog feed the discipline.
            name_to_weighted_catalog: The map
                from the name of a weights input, which is not a discipline input,
                to a catalog;
                such an input has one component per alternative of the catalog,
                its weight,
                and feeds the discipline
                with the numerical properties of the catalog that are discipline inputs,
                combined from these weights.
                A name cannot be both in this map
                and in `name_to_categorical_variable`.
                If empty, no input is a weights input.
        """  # noqa: D205, D212, D415
        self.discipline = discipline
        self.__name_to_size = name_to_size or {}
        self.__name_to_categorical_variable = dict(name_to_categorical_variable)
        self.__name_to_weighted_catalog = dict(name_to_weighted_catalog)

    def get_function(
        self,
        input_names: Sequence[str],
        output_names: Sequence[str],
        default_input_data: Mapping[str, ndarray] = read_only_empty_dict,
        is_differentiable: bool = True,
        differentiated_input_names_substitute: Sequence[str] = (),
    ) -> DisciplineAdapter:
        """Build a function executing a discipline for some inputs and outputs.

        Args:
            input_names: The discipline input names defining the function input vector.
                If empty,
                use all the discipline inputs.
            output_names: The discipline output names
                defining the function output vector.
                If empty,
                use all the discipline outputs.
            default_input_data: The default values of the input variables.
                If empty,
                use the default input values of the discipline.
            is_differentiable: Whether the function is differentiable.
            differentiated_input_names_substitute: The names of the inputs
                with respect to which to differentiate the functions.
                If empty,
                use `input_names`.
                This argument is not used when `is_differentiable` is `False`.

        Returns:
            The function.

        Raises:
            ValueError: When either
                an input name is neither a discipline input name,
                nor the name of a catalog variable feeding the discipline,
                nor the name of a weights input,
                a weights input cannot feed the discipline,
                a weights input is also a categorical input,
                a differentiated input name is neither a discipline input name
                nor the name of a weights input
                or an output name is not a discipline output name.
        """
        input_grammar = self.discipline.io.input_grammar
        input_names = self.__get_names(
            "inputs",
            input_names,
            input_grammar,
            accepted_names=(
                *(
                    name
                    for name, variable in self.__name_to_categorical_variable.items()
                    if get_fed_input_names(name, variable, input_grammar)
                ),
                *self.__name_to_weighted_catalog,
            ),
        )
        name_to_weighted_property_names = self.__get_weighted_property_names(
            input_names
        )
        output_names = self.__get_names(
            "outputs",
            output_names,
            self.discipline.io.output_grammar,
        )
        if differentiated_input_names_substitute:
            self.__get_names(
                "inputs",
                differentiated_input_names_substitute,
                input_grammar,
                accepted_names=tuple(name_to_weighted_property_names),
            )
        else:
            # A categorical input is not differentiable,
            # its label is not a number,
            # and a catalog input may not even be a discipline input.
            differentiated_input_names_substitute = [
                name
                for name in input_names
                if name not in self.__name_to_categorical_variable
            ]

        if is_differentiable:
            # An empty list would mean all the inputs: when all of them are
            # categorical, no input is differentiated.
            # The discipline is differentiated with respect to the properties
            # combined from the weights, not the weights.
            differentiated_input_names = [
                property_name
                for name in differentiated_input_names_substitute
                for property_name in name_to_weighted_property_names.get(name, (name,))
            ]
            if differentiated_input_names:
                self.discipline.add_differentiated_inputs(differentiated_input_names)

            self.discipline.add_differentiated_outputs(output_names)

        return self._adapter_class(
            input_names,
            output_names,
            default_input_data or {},
            self.discipline,
            self.__name_to_size,
            differentiated_input_names_substitute=differentiated_input_names_substitute,
            name_to_categorical_variable=self.__name_to_categorical_variable,
            name_to_weighted_catalog=self.__name_to_weighted_catalog,
        )

    def __get_weighted_property_names(
        self, input_names: Sequence[str]
    ) -> dict[str, tuple[str, ...]]:
        """Return the names of the properties fed by the weights inputs.

        Args:
            input_names: The names of the inputs of the function.

        Returns:
            The names of the numerical properties of the catalog
            that are discipline inputs,
            for each weights input of the function.

        Raises:
            ValueError: When a weights input is a discipline input,
                or a categorical input,
                or feeds no discipline input,
                or feeds a discipline input that is not continuous
                or that another input of the function feeds.
        """
        input_grammar = self.discipline.io.input_grammar
        name_to_property_names = {
            name: tuple(
                property_name
                for property_name in catalog.numerical_property_names
                if property_name in input_grammar
            )
            for name, catalog in self.__name_to_weighted_catalog.items()
            if name in input_names
        }
        if not name_to_property_names:
            return name_to_property_names

        # The inputs of the function feeding each discipline input.
        input_name_to_feeders = defaultdict(list)
        for name in input_names:
            if name in name_to_property_names:
                feeder = f"the weights input {name}"
                fed_input_names = name_to_property_names[name]
            elif name in self.__name_to_categorical_variable:
                feeder = f"the categorical input {name}"
                fed_input_names = get_fed_input_names(
                    name, self.__name_to_categorical_variable[name], input_grammar
                )
            else:
                feeder = f"the input {name}"
                fed_input_names = (name,)

            for fed_input_name in fed_input_names:
                input_name_to_feeders[fed_input_name].append(feeder)

        is_continuous = input_grammar.data_converter.is_continuous
        discipline_name = self.discipline.name
        error_messages = []
        for name, property_names in name_to_property_names.items():
            if name in input_grammar:
                error_messages.append(
                    f"The weights input {name} must not be an input "
                    f"of the discipline {discipline_name}."
                )

            if name in self.__name_to_categorical_variable:
                error_messages.append(
                    f"The weights input {name} must not also be a categorical input."
                )

            if not property_names:
                error_messages.append(
                    f"The catalog of the weights input {name} "
                    "must have at least one numerical property "
                    f"among the inputs of the discipline {discipline_name}."
                )

            if names := [name_ for name_ in property_names if not is_continuous(name_)]:
                error_messages.append(
                    f"The catalog of the weights input {name} feeds inputs "
                    f"of the discipline {discipline_name} that are not continuous: "
                    f"{pretty_str(names, sort=False)}; "
                    "a weights input can feed only continuous inputs."
                )

            feeder = f"the weights input {name}"
            property_name_to_other_feeders = {
                property_name: [
                    feeder_
                    for feeder_ in input_name_to_feeders[property_name]
                    if feeder_ != feeder
                ]
                for property_name in property_names
            }
            error_messages.extend(
                f"The property {property_name} "
                f"of the catalog of the weights input {name} "
                f"is also fed by {pretty_str(other_feeders, sort=False)}; "
                "a property can be fed by only one input."
                for property_name, other_feeders in (
                    property_name_to_other_feeders.items()
                )
                if other_feeders
            )

        raise_errors(
            f"The weights inputs cannot feed the discipline {discipline_name}:",
            error_messages,
        )
        return name_to_property_names

    def __get_names(
        self,
        group_name: str,
        names: Sequence[str],
        grammar: BaseGrammar,
        accepted_names: Collection[str] = (),
    ) -> Sequence[str]:
        """Return the variable names.

        Args:
            group_name: The name of the group to which these variables shall belong.
            names: The candidate variable names.
                If empty,
                return the names of all the variables in the group of interest.
            grammar: The grammar defining the variables available in the group.
            accepted_names: The names accepted although not defined in the grammar.

        Returns:
            The variable names.

        Raises:
            ValueError: When a variable name is neither defined in the grammar
                nor accepted.
        """
        if names:
            wrong_names = set(names).difference(grammar, accepted_names)
            if wrong_names:
                msg = (
                    f"{sorted(wrong_names)} are not names of {group_name} "
                    f"in the discipline {self.discipline.name}; "
                    f"expected names among {sorted({*grammar, *accepted_names})}."
                )
                raise ValueError(msg)

            return names

        return list(grammar)
