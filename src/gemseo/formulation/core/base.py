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
"""The base class for all formulations."""

from __future__ import annotations

import logging
from abc import abstractmethod
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar
from typing import Generic
from typing import TypeVar

from numpy import arange
from numpy import empty
from numpy import zeros
from scipy.sparse import block_array
from scipy.sparse import csr_array

from gemseo.core.function.array_function import ArrayFunction
from gemseo.core.function.function_from_discipline import FunctionFromDiscipline
from gemseo.core.function.taylor_polynomial import compute_linear_approximation
from gemseo.formulation.core.base_settings import BaseFormulationSettings
from gemseo.scenario.scenario_result.scenario_result import ScenarioResult
from gemseo.space._catalog_input import cast_property_values
from gemseo.space._catalog_input import get_catalog_input_values
from gemseo.space._catalog_input import get_catalog_variables
from gemseo.space._catalog_input import get_fed_input_names
from gemseo.space._catalog_input import get_feeding_variable_names
from gemseo.space.catalog._input import raise_errors
from gemseo.util.constant import read_only_empty_dict
from gemseo.util.discipline import check_disciplines_consistency
from gemseo.util.discipline import get_sub_disciplines
from gemseo.util.metaclass import ABCGoogleDocstringInheritanceMeta
from gemseo.util.pydantic import create_model
from gemseo.util.string import pretty_repr

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Mapping
    from collections.abc import Sequence

    from numpy import ndarray

    from gemseo.core.discipline import Discipline
    from gemseo.core.discipline.base_discipline import BaseDiscipline
    from gemseo.core.grammar.base import BaseGrammar
    from gemseo.core.grammar.json import JSONGrammar
    from gemseo.core.problem.evaluation import EvaluationProblem
    from gemseo.scenario.mdo import MDOScenario
    from gemseo.space.base import BaseVariableSpace
    from gemseo.space.variable.catalog import CatalogVariable
    from gemseo.util.typing import StrKeyMapping

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseFormulationSettings)
_SpaceT = TypeVar("_SpaceT", bound="BaseVariableSpace")


class BaseFormulation(Generic[T, _SpaceT], metaclass=ABCGoogleDocstringInheritanceMeta):
    """Base class for formulating a multidisciplinary evaluation problem.

    A formulation is responsible
    for creating the functions of an evaluation problem
    from a collection of disciplines,
    depending on an execution process.

    Functions can be of type *observable* regardless of the evaluation problem,
    and *objective* or *constraint* if the evaluation problem is an optimization one.
    """

    default_scenario_result_class_name: ClassVar[str] = ScenarioResult.__name__
    """The name of the [ScenarioResult][gemseo.scenario.scenario_result.scenario_result.ScenarioResult] class to be used for post-processing."""  # noqa: E501

    problem: EvaluationProblem[_SpaceT]
    """The evaluation problem."""

    extra_constraint_functions: list[ArrayFunction]
    """A collection of constraint functions automatically created by the formulation,
    in addition to those manually created by the user with `create_constraint`."""

    variable_sizes: dict[str, int]
    """The sizes of the input variables and differentiated inputs substitutes."""

    __disciplines: tuple[Discipline, ...]
    """The original disciplines."""

    settings_class: ClassVar[type[T]]
    """The type of formulation settings."""

    _settings: T
    """The formulation settings."""

    def __init__(
        self,
        problem: EvaluationProblem[_SpaceT],
        disciplines: Sequence[Discipline],
        settings: T | None = None,
    ) -> None:
        r"""
        Args:
            problem: The evaluation problem
                to which the evaluation functions will be attached.
            disciplines: The disciplines
                from which the evaluation functions will be created.
            settings: The settings of the formulation.
                If `None`, use the default settings.

        Raises:
            ValueError: When the catalog variables of the input space
                cannot feed the top-level disciplines unambiguously.
        """  # noqa: D205, D212, D415
        self.extra_constraint_functions = []
        self._settings = create_model(self.settings_class, settings_model=settings)
        self.__disciplines = tuple(disciplines)
        self.__check_disciplines()
        self.problem = problem
        self.variable_sizes = {
            name: variable.size
            for name, variable in problem.input_space.variables.items()
        }
        # The input space is read before the formulation updates it,
        # so as to detect a catalog variable removed by mistake.
        catalog_variables = get_catalog_variables(problem.input_space.variables)
        self._create_multidisciplinary_process()
        self._update_input_space()
        if catalog_variables:
            self.__check_catalog_variables(catalog_variables)

    @abstractmethod
    def create_objective(
        self, output_names: Iterable[str], objective_name: str = ""
    ) -> ArrayFunction:
        """Create an objective function associated with outputs to be minimized.

        Args:
            output_names: The names of the outputs.
            objective_name: The name of the objective to be stored.
                If empty, use the default function name.

        Returns:
            The objective function.
        """

    def create_function(
        self,
        output_names: Iterable[str],
        discipline: BaseDiscipline | None = None,
        name: str = "",
    ) -> FunctionFromDiscipline:
        """Create a function mapping from the input space to the output space.

        Args:
            output_names: The name of the output(s) defining the output space.
            discipline: The discipline computing these outputs.
                If `None`, the discipline is inferred by the formulation.
            name: The name of the function.
                If empty, use the default one.

        Returns:
            The function mapping from the input space to the output space.
        """
        function = FunctionFromDiscipline(output_names, self, discipline=discipline)
        if function.discipline_adapter.is_linear:
            function = compute_linear_approximation(
                function, zeros(function.discipline_adapter.input_dimension)
            )
        if name:
            function.name = name
            function.has_default_name = False
        return function

    @abstractmethod
    def _create_multidisciplinary_process(self) -> None:
        """Create the elements of the multidisciplinary process."""

    @abstractmethod
    def _update_input_space(self) -> None:
        """Update the input space."""

    @property
    def disciplines(self) -> tuple[Discipline, ...]:
        """The disciplines."""
        return self.__disciplines

    @property
    def differentiated_input_names_substitute(self) -> Sequence[str]:
        """The names of the inputs with respect to which to differentiate the functions.

        If empty, consider the variables of their input space.
        """
        return self._settings.differentiated_input_names_substitute

    def __check_disciplines(self) -> None:
        """Check that two disciplines do not compute the same output."""
        sub_scenarios = self.get_sub_scenarios()
        disciplines = [d for d in self.disciplines if d not in sub_scenarios]
        if disciplines:
            check_disciplines_consistency(disciplines, False, True)

    def __check_catalog_variables(
        self, catalog_variables: Mapping[str, CatalogVariable]
    ) -> None:
        """Check that the catalog variables feed the disciplines without ambiguity.

        A catalog variable feeds the inputs named after its numerical properties.

        Args:
            catalog_variables: The catalog variables of the input space
                before its update, by name.

        Raises:
            ValueError: When a fed input is an output of a top-level discipline,
                when a feeding catalog variable was removed from the input space
                and is not a variable of a sub-scenario,
                when a property named like its catalog variable is an input,
                or when an input is named after a non-numerical property
                or a property with non-finite values.
        """
        input_space = self.problem.input_space
        disciplines = self.get_top_level_disciplines()
        input_names = {name for d in disciplines for name in d.io.input_grammar}
        error_messages = []
        for name, variable in catalog_variables.items():
            catalog = variable.catalog
            numerical_property_names = catalog.numerical_property_names
            error_messages.extend(
                f"The input {property_name!r} is named after a property "
                f"of the catalog variable {name!r} "
                "that is not numerical or holds non-finite values, "
                "so the catalog cannot feed it: "
                "clean the catalog or rename the input."
                for property_name in catalog.properties
                if property_name in input_names
                and property_name != name
                and property_name not in numerical_property_names
            )
            property_names = tuple(
                input_name
                for input_name in get_fed_input_names(name, variable, input_names)
                if input_name != name
            )
            if name not in input_space:
                if property_names and not any(
                    name in scenario.formulation.input_space
                    for scenario in self.get_sub_scenarios()
                ):
                    error_messages.append(
                        f"The catalog variable {name!r} was removed "
                        "from the input space by the formulation, "
                        "whereas the disciplines take as inputs "
                        f"properties of its catalog ({pretty_repr(property_names)}): "
                        "keep this variable in the input space "
                        "or rename these inputs."
                    )
                continue

            if name in input_names and name in numerical_property_names:
                error_messages.append(
                    f"The catalog variable {name!r} has a property of the same name "
                    "and this name is an input of a discipline, "
                    "which would receive the label of the alternative "
                    "instead of the value of this property: "
                    "rename the property or the input."
                )

            error_messages.extend(
                self._get_catalog_output_errors(name, property_names, disciplines)
            )

        raise_errors(
            "The catalog variables cannot feed the disciplines unambiguously:",
            error_messages,
        )

    @staticmethod
    def _get_catalog_output_errors(
        variable_name: str,
        property_names: Iterable[str],
        disciplines: Sequence[Discipline],
    ) -> list[str]:
        """Return the errors of the properties of a catalog variable that are outputs.

        A process discipline, e.g. an MDA, is replaced by the disciplines
        it is made of, so that the messages name the disciplines of the user.

        Args:
            variable_name: The name of the catalog variable.
            property_names: The names of the properties feeding discipline inputs.
            disciplines: The disciplines whose outputs are checked.

        Returns:
            One error message per property and discipline outputting it.
        """
        sub_disciplines = get_sub_disciplines(disciplines, recursive=True)
        return [
            f"The input {property_name!r} is both a property "
            f"of the catalog variable {variable_name!r} "
            f"and an output of the discipline {discipline.name!r}: "
            "rename the property or the output."
            for property_name in property_names
            for discipline in sub_disciplines
            if property_name in discipline.io.output_grammar
        ]

    @property
    def input_space(self) -> _SpaceT:
        """The input space on which the formulation is applied."""
        return self.problem.input_space

    @abstractmethod
    def create_constraint(
        self,
        output_names: Iterable[str],
        constraint_type: ArrayFunction.ConstraintType = ArrayFunction.ConstraintType.EQ,
        constraint_name: str = "",
        value: float = 0,
        positive: bool = False,
        **kwargs: Any,
    ) -> ArrayFunction | None:
        r"""Create a constraint function associated with outputs names.

        An equality constraint is written as $c(x)=a$,
        a positive inequality constraint is written as $c(x)\geq a$
        and a negative inequality constraint is written as $c(x)\leq a$.

        This constraint is in addition to those created by the formulation,
        e.g. consistency constraints in IDF.

        The strategy of repartition of the constraints is defined by the formulation.

        Args:
            output_names: The names of the outputs computed by $c(x)$.
                A single discipline must provide all outputs.
            constraint_type: The type of constraint.
            constraint_name: The name of the constraint to be stored.
                If empty,
                the name of the constraint is generated
                from `output_name`, `constraint_type`, `value` and `positive`.
            value: The value $a$.
            positive: Whether the inequality constraint is positive.

        Returns:
            The constraint function;
            if `None`, the constraint function is used internally
            (for instance, BiLevel can add the constraint to a sub-scenario).
        """

    @abstractmethod
    def add_observable(
        self,
        output_names: Iterable[str],
        observable_name: str = "",
        discipline: Discipline | None = None,
    ) -> None:
        """Add an observable to the optimization problem.

        The repartition strategy of the observable is defined in the formulation class.

        Args:
            output_names: The names of the outputs to observe.
            observable_name: The name of the observable.
                If empty, the output name is used by default.
            discipline: The discipline computing the observed outputs.
                If `None`, the discipline is detected from inner disciplines.
        """

    @abstractmethod
    def get_top_level_disciplines(
        self, include_sub_formulations: bool = False
    ) -> tuple[Discipline, ...]:
        """Return the top level disciplines that are executed in the foreground.

        A formulation structures the optimization problem
        into multiple levels of disciplines.
        The top level disciplines map
        from the
        [input_space][gemseo.formulation.core.base.BaseFormulation.input_space]
        to the objective, constraint and observable spaces.
        They can be composed of
        both user disciplines and process disciplines added by the formulation,
        e.g. [DisciplineChain][gemseo.discipline.chain.chain.DisciplineChain].
        These process disciplines may also include
        both user disciplines and process disciplines,
        and so on.

        Args:
            include_sub_formulations: Whether to include the top level disciplines
                of the formulations that make up the current one.

        Returns:
            The top level disciplines.
        """

    def _get_dv_indices(
        self,
        names: Iterable[str],
        variable_sizes: Mapping[str, int] = read_only_empty_dict,
    ) -> dict[str, tuple[int, int, int]]:
        """Return the indices associated with specific variables.

        Args:
            names: The names of the variables.
            variable_sizes: The sizes of the variables.
                If empty, use the formulation's `variable_sizes` attribute.

        Returns:
            For each variable,
            a 3-length tuple
            whose first dimensions are its first and last indices in the input space
            and last dimension is its size.
        """
        start = end = 0
        sizes = variable_sizes or self.variable_sizes
        name_to_indices = {}
        for name in names:
            size = sizes[name]
            end += size
            name_to_indices[name] = (start, end, size)
            start = end

        return name_to_indices

    def unmask_x_swap_order(
        self,
        masking_data_names: Sequence[str],
        x_masked: ndarray,
        all_data_names: Iterable[str] = (),
        n_samples: int = 1,
    ) -> ndarray:
        """Unmask a vector or matrix from names, with respect to other names.

        This method eventually swaps the order of the values
        if the order of the data names is inconsistent between these sets.

        Args:
            masking_data_names: The names of the variables
                whose values come from `x_masked` (the other are zeros).
            x_masked: The vector or matrix to unmask.
            all_data_names: The names of the variables
                whose values the full array will concatenate.
                If empty, use the names of all the input variables.
            n_samples: The number of samples.
                It is only used when no variable is masking,
                as `x_masked` then has no column to tell it.

        Returns:
            The vector or matrix related to the input mask.

        Raises:
            ValueError: when the sizes of variables are inconsistent.
        """
        if not all_data_names:
            all_data_names = list(self.problem.input_space.variables)

        name_to_size = self.variable_sizes
        mask_size = sum(name_to_size[name] for name in masking_data_names)
        if not mask_size:
            # Nothing to unmask: the full array is made of zeros,
            # with the layout of the other cases, one block of columns per sample.
            full_size = sum(name_to_size[name] for name in all_data_names)
            if n_samples > 1:
                return csr_array((x_masked.shape[0], n_samples * full_size))

            return zeros((*x_masked.shape[:-1], full_size), dtype=x_masked.dtype)

        if (n_samples := x_masked.shape[-1] // mask_size) == 1:
            return self.__unmask_x_swap_order_if_one_sample(
                x_masked, all_data_names, masking_data_names
            )

        return self.__unmask_x_swap_order_if_several_samples(
            x_masked,
            all_data_names,
            masking_data_names,
            mask_size,
            n_samples,
        )

    def __unmask_x_swap_order_if_one_sample(
        self,
        x_masked: ndarray,
        all_data_names: Iterable[str],
        masking_data_names: Sequence[str],
    ) -> ndarray:
        """Unmasking function if there is only one sample.

        Args:
            x_masked: The array to unmask.
            all_data_names: All the variable names.
            masking_data_names: The names of the variables to unmask.

        Returns:
            The unmasked array.
        """
        name_to_size = self.variable_sizes
        x_unmasked = zeros(
            (
                *x_masked.shape[:-1],
                sum(name_to_size[name] for name in all_data_names),
            ),
            dtype=x_masked.dtype,
        )
        indices = self._get_dv_indices(all_data_names)
        masked_position = 0
        for variable_name in masking_data_names:
            unmasked_position, _, size = indices[variable_name]
            x_unmasked[..., unmasked_position : unmasked_position + size] = x_masked[
                ..., masked_position : masked_position + size
            ]
            masked_position += size

        return x_unmasked

    def __unmask_x_swap_order_if_several_samples(
        self,
        x_masked: ndarray,
        all_data_names: Iterable[str],
        masking_data_names: Sequence[str],
        mask_size: int,
        n_samples: int,
    ) -> ndarray:
        """Unmasking function if there are several samples.

        Args:
            x_masked: The array to unmask.
            all_data_names: All the variable names.
            masking_data_names: The names of the variables to unmask.
            mask_size: The size of the mask.
            n_samples: The number of samples.

        Returns:
            The unmasked array.
        """
        masked_position = 0
        name_to_indices = {
            name: index
            for index, name in enumerate(all_data_names)
            if name in masking_data_names
        }
        n_variables = len(all_data_names)
        arrays = [None] * n_samples * n_variables
        name_to_size = self.variable_sizes
        for variable_name, variable_index in name_to_indices.items():
            size = name_to_size[variable_name]
            a = variable_index - n_variables
            b = masked_position - mask_size
            for _ in range(n_samples):
                a += n_variables
                b += mask_size
                arrays[a] = x_masked[..., b : b + size]

            masked_position += size
        return block_array([arrays])

    def mask_x_swap_order(
        self,
        masking_data_names: Iterable[str],
        x_vect: ndarray,
        all_data_names: Iterable[str] = (),
    ) -> ndarray:
        """Mask a vector from a subset of names, with respect to a set of names.

        This method eventually swaps the order of the values
        if the order of the data names is inconsistent between these sets.

        Args:
            masking_data_names: The names of the kept data.
            x_vect: The vector to mask.
            all_data_names: The set of all names.
                If empty, use the variables stored in the input space.

        Returns:
            The masked version of the input vector.

        Raises:
            IndexError: when the sizes of variables are inconsistent.
        """
        x_mask = self.get_x_mask_x_swap_order(masking_data_names, all_data_names)
        return x_vect[x_mask]

    def get_x_mask_x_swap_order(
        self,
        masking_data_names: Iterable[str],
        all_data_names: Iterable[str] = (),
    ) -> ndarray:
        """Mask a vector from a subset of names, with respect to a set of names.

        This method eventually swaps the order of the values
        if the order of the data names is inconsistent between these sets.

        Args:
            masking_data_names: The names of the kept data.
            all_data_names: The set of all names.
                If empty, use the variables stored in the input space.

        Returns:
            The masked version of the input vector.

        Raises:
            ValueError: If the sizes or the sizes of variables are inconsistent.
        """
        design_space = self.problem.input_space
        if not all_data_names:
            all_data_names = design_space

        variable_sizes = {
            name: variable.size for name, variable in design_space.variables.items()
        }
        total_size = sum(variable_sizes[var] for var in masking_data_names)
        indices = self._get_dv_indices(all_data_names, variable_sizes)
        x_mask = empty(total_size, dtype="int")
        i_masked_min = i_masked_max = 0
        try:
            for key in masking_data_names:
                i_min, i_max, loc_size = indices[key]
                i_masked_max += loc_size
                x_mask[i_masked_min:i_masked_max] = arange(i_min, i_max)
                i_masked_min = i_masked_max
        except KeyError as err:
            msg = (
                "Inconsistent inputs of masking. "
                f"Key {err} is in masking_data_names {masking_data_names} "
                f"but not in provided all_data_names : {all_data_names}!"
            )
            raise ValueError(msg) from None

        return x_mask

    def _remove_unused_variables(self) -> None:
        """Remove variables in the input space that feed no discipline input."""
        input_space = self.problem.input_space
        disciplines = self.get_top_level_disciplines()
        all_inputs = {var for disc in disciplines for var in disc.io.input_grammar}
        feeding_names = set(
            get_feeding_variable_names(input_space.variables, all_inputs)
        )
        for name in list(input_space.variables):
            if name not in feeding_names:
                input_space.remove_variable(name)
                logger.info(
                    "Variable %s was removed from the input space, it is not an input"
                    " of any discipline.",
                    name,
                )

    def _remove_sub_scenario_variables_from_space(self) -> None:
        """Remove the design variables of the sub-scenarios from the input space."""
        for scenario in self.get_sub_scenarios():
            for var in scenario.formulation.input_space:
                if var in self.problem.input_space:
                    self.problem.input_space.remove_variable(var)

    # TODO: API: remove; use list(formulation.input_space.variables) instead.
    def get_optim_variable_names(self) -> list[str]:
        """Get the optimization unknown names to be provided to the optimizer.

        This is different from the design variable names provided by the user,
        since it depends on the formulation,
        and can include target values for coupling for instance in IDF.

        Returns:
            The optimization variable names.
        """
        return list(self.problem.input_space.variables)

    def get_x_names_of_disc(
        self,
        discipline: Discipline,
    ) -> list[str]:
        """Get the design variables names of a given discipline.

        A catalog variable is a design variable of a discipline
        when a numerical property of its catalog is an input of this discipline.

        Args:
            discipline: The discipline.

        Returns:
             The names of the design variables, in the order of the input space.
        """
        return list(
            get_feeding_variable_names(
                self.problem.input_space.variables, discipline.io.input_grammar
            )
        )

    def get_sub_scenarios(self) -> list[MDOScenario]:
        """List the disciplines that are actually scenarios.

        Returns:
            The scenarios.
        """
        from gemseo.scenario.mdo import MDOScenario

        return [disc for disc in self.disciplines if isinstance(disc, MDOScenario)]

    def pre_execute(self) -> None:
        """Prepare the formulation for an execution of its scenario.

        This method is called by the scenario
        right before it applies its algorithm.
        It does nothing by default.
        """

    def _set_default_input_values_from_space(self) -> None:
        """Initialize the top level disciplines from the input space.

        The default input values are read from the reference value of the input
        space, so that they need not be set discipline by discipline and follow
        the definition of the space, e.g. the probability distributions of a
        random space.
        The numerical properties of the current alternative of a catalog variable
        are also default input values.
        """
        for discipline in self.get_top_level_disciplines():
            input_grammar = discipline.io.input_grammar
            input_grammar.defaults.update(
                self._get_input_values_from_space(input_grammar)
            )

    def _get_input_values_from_space(
        self, input_grammar: BaseGrammar
    ) -> dict[str, Any]:
        """Return the values of the inputs of a grammar read from the input space.

        The value of a variable is the reference value of the input space,
        e.g. the label of a catalog variable.
        The numerical properties of the current alternative of a catalog variable
        are the values of the inputs named after them.

        Args:
            input_grammar: The input grammar.

        Returns:
            The values of the inputs of the grammar, by name,
            empty if the input space has no reference value.
        """
        input_space = self.problem.input_space
        values = input_space.reference_value
        if not values:
            return {}

        to_value = input_grammar.data_converter.convert_array_to_value
        if get_catalog_variables(input_space.variables):
            # The label prevails over a property named like its catalog variable,
            # as in the discipline adapters.
            values = {
                **{
                    name: cast_property_values(name, value, input_grammar)
                    for name, value in get_catalog_input_values(
                        input_space, input_grammar
                    ).items()
                },
                **values,
            }

        return {
            name: to_value(name, value)
            for name, value in values.items()
            if name in input_grammar
        }

    @classmethod
    def get_default_sub_option_values(cls, **options: str) -> StrKeyMapping:
        """Return the default values of the sub-options of the formulation.

        When some options of the formulation depend on higher level options,
        the default values of these sub-options may be obtained here,
        mainly for use in the API.

        Args:
            **options: The options required to deduce the sub-options grammar.

        Returns:
            Either `None` or the sub-options default values.
        """
        return {}

    @classmethod
    def get_sub_options_grammar(cls, **options: str) -> JSONGrammar:
        """Get the sub-options grammar.

        When some options of the formulation depend on higher level options,
        the schema of the sub-options may be obtained here,
        mainly for use in the API.

        Args:
            **options: The options required to deduce the sub-options grammar.

        Returns:
            Either `None` or the sub-options grammar.
        """
        return {}
