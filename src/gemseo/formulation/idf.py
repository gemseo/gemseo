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
#    INITIAL AUTHORS - initial API and implementation and/or
#                        initial documentation
#        :author: Francois Gallard, Charlie Vanaret
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
"""The Individual Discipline Feasible (IDF) formulation."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
from typing import ClassVar
from typing import TypeVar
from typing import cast

from numpy import abs as np_abs
from numpy import concatenate
from numpy import isfinite
from numpy import zeros

from gemseo.core.coupling_structure import CouplingStructure
from gemseo.core.function.consistency_constraint import ConsistencyConstraint
from gemseo.core.function.taylor_polynomial import compute_linear_approximation
from gemseo.discipline.chain.parallel_chain import ParallelDisciplineChain
from gemseo.formulation._idf_chain import IDFChain
from gemseo.formulation.core.base_mdo import BaseMDOFormulation
from gemseo.formulation.idf_settings import IDF_Settings
from gemseo.mda.chain import MDAChain
from gemseo.space._catalog_input import get_catalog_variables
from gemseo.space.catalog._input import raise_errors
from gemseo.space.design import DesignSpace
from gemseo.util.pydantic import create_model
from gemseo.util.string import pretty_repr

if TYPE_CHECKING:
    from collections.abc import Container
    from collections.abc import Iterable
    from collections.abc import Sequence

    from gemseo.core.discipline import Discipline
    from gemseo.core.discipline.process_discipline import ProcessDiscipline
    from gemseo.core.problem.evaluation import EvaluationProblem
    from gemseo.space.base import BaseVariableSpace
    from gemseo.util.typing import RealArray

logger = logging.getLogger(__name__)

_SpaceT = TypeVar("_SpaceT", bound="BaseVariableSpace")


class IDF(BaseMDOFormulation[IDF_Settings, _SpaceT]):
    r"""The Individual Discipline Feasible (IDF) formulation.

    The IDF formulation expresses an MDO problem as

    $$
       \begin{aligned}
       & \underset{x,z,y^t}{\text{min}} & & f(x, z, y^t) \\
       & \text{subject to}     & & g(x, z, y^t) \le 0 \\
       &                       & & h(x, z, y^t) = 0 \\
       &                       & & y_i(x_i, z, y^t_{j \neq i}) - y_i^t = 0,
                                   \quad \forall i \in \{1,\ldots, N\}
       \end{aligned}
    $$

    where

    - $N$ is the number of disciplines,
    - $f$ is the objective function,
    - $g$ are the inequality constraint functions,
    - $h$ are the equality constraint functions,
    - $z$ are the global design variables,
    - $x=(x_1,x_2,\ldots,x_N)$ are the local design variables,
    - $x_i$ are the design variables specific to the $i$-th discipline,
    - $y=(y_1,y_2,\ldots,y_N)$ are the coupling variables
      outputted by the disciplines,
    - $y_i$ are the coupling variables outputted by the $i$-th discipline,
    - $y^t=(y_1^t,y_2^t,\ldots,y_N^t)$ are the *target* coupling variables
      used by the disciplines in input,
    - $y_i^t$ are the target coupling variables
      used by the $i$-th discipline,

    Note that:

    1. the search space includes
       both the design variables and the target coupling variables,
    2. the original constraints are supplemented
       by equality constraints called *consistency constraints*.
    3. the disciplinary analysis is made at each optimization iteration
       while the multidisciplinary analysis, i.e. $y=y^t$, is made at the optimum.
    4. the use of the target coupling variables in input of the disciplines
       instead of the coupling variables decouples the multidisciplinary process
       and makes it possible to evaluate the disciplines in parallel.
    """  # noqa: E501

    settings_class: ClassVar[type[IDF_Settings]] = IDF_Settings

    __coupling_structure: CouplingStructure
    """The coupling structure of the disciplines."""

    _process_discipline: ProcessDiscipline | None
    """The process to execute the disciplines.

    This argument is used
    when `include_weak_coupling_targets` is `False`
    or when `n_processes > 1`.
    """

    def __init__(
        self,
        problem: EvaluationProblem[_SpaceT],
        disciplines: Sequence[Discipline],
        settings: IDF_Settings | None = None,
    ) -> None:
        """
        Args:
            problem: The evaluation problem
                to which the evaluation functions will be attached.
            disciplines: The disciplines
                from which the evaluation functions will be created.
            settings: The settings of the formulation.
                If `None`, use the default settings.

        Raises:
            ValueError: When `start_at_equilibrium` is `True`
                and the input space is not a `DesignSpace`.
        """  # noqa: D205 D212
        settings_ = create_model(self.settings_class, settings_model=settings)
        input_space = problem.input_space
        if settings_.start_at_equilibrium and not isinstance(input_space, DesignSpace):
            msg = (
                "IDF formulation: "
                "starting the target coupling variables at equilibrium "
                "requires a DesignSpace as input space; "
                f"got a {input_space.__class__.__name__}."
            )
            raise ValueError(msg)

        super().__init__(problem, disciplines, settings=settings_)
        # The disciplines are executed once the catalog variables have been checked.
        if self._settings.start_at_equilibrium:
            self._compute_equilibrium()

    def _create_multidisciplinary_process(self) -> None:
        self.__coupling_structure = CouplingStructure(self.disciplines)
        if not self._settings.include_weak_coupling_targets:
            self._process_discipline = IDFChain(
                self.__coupling_structure.sequence,
                self._settings.n_processes,
                self._settings.use_threading,
            )
        elif (n_processes := self._settings.n_processes) > 1:
            logger.info(
                "IDF formulation: running in parallel on %s processes.",
                n_processes,
            )
            self._process_discipline = ParallelDisciplineChain(
                self.disciplines,
                use_threading=self._settings.use_threading,
                n_processes=n_processes,
            )
        else:
            self._process_discipline = None

        self._update_top_level_disciplines()
        self._build_consistency_constraints()

    def _update_input_space(self) -> None:
        strong_couplings = self.__coupling_structure.strong_couplings
        design_space = self.problem.input_space
        if not self._settings.include_weak_coupling_targets:
            for coupling in self.__coupling_structure.all_couplings:
                if coupling in design_space and coupling not in strong_couplings:
                    design_space.remove_variable(coupling)

    @property
    def all_couplings(self) -> list[str]:
        """The inputs of disciplines that are also outputs of other disciplines."""
        return self.__coupling_structure.all_couplings

    @property
    def coupling_structure(self) -> CouplingStructure:
        """The coupling structure of the disciplines."""
        return self.__coupling_structure

    @property
    def normalize_constraints(self) -> bool:
        """Whether the outputs of the coupling consistency constraints are scaled."""
        return self._settings.normalize_constraints

    def _compute_equilibrium(self) -> None:
        """Perform an MDA to bring the target coupling variables at equilibrium."""
        design_space = cast("DesignSpace", self.problem.input_space)

        # Perform the MDA.
        mda_chain = MDAChain(
            self.disciplines,
            settings=self._settings.mda_chain_settings_for_start_at_equilibrium,
        )
        initial = design_space.get_current_value(as_dict=True)
        # The disciplines read the labels and the properties of the current
        # alternatives, not their positions, as from their default input values.
        initial.update(self._get_input_values_from_space(mda_chain.io.input_grammar))
        final = mda_chain.execute(initial)

        # Set the target coupling variables to their equilibrium values.
        msg = "IDF formulation: the initial MDA sets %s to %s (before: %s)."
        for name in self.__coupling_structure.all_couplings:
            # The input space no longer has the weak coupling targets it excludes.
            if name in design_space:
                logger.info(msg, name, current := final[name], initial[name])
                design_space.set_current_variable(name, current)

    def _update_top_level_disciplines(self) -> None:
        """Update the default input values of the top-level disciplines.

        Raises:
            ValueError: When a coupling variable is not defined in the input space
                or is a numerical property of a catalog variable.
        """
        couplings = set(
            self.__coupling_structure.all_couplings
            if self._settings.include_weak_coupling_targets
            else self.__coupling_structure.strong_couplings
        )
        variable_names = self.problem.input_space
        if not couplings.issubset(variable_names):
            missing_variables = couplings.difference(variable_names)
            msg = (
                "IDF formulation: "
                f"the variables {pretty_repr(missing_variables)} "
                "must be added to the input space."
            )
            raise ValueError(msg)

        # Reading the input space would only report an input fed by two variables.
        self.__check_catalog_properties(couplings)
        self._set_default_input_values_from_space()

    def __check_catalog_properties(self, couplings: Container[str]) -> None:
        """Check that no target coupling variable is a property of a catalog variable.

        Both the target coupling variable and the catalog variable
        would feed the input named after this property.

        Args:
            couplings: The names of the target coupling variables.

        Raises:
            ValueError: When a target coupling variable
                is a numerical property of a catalog variable.
        """
        error_messages = []
        for name, variable in get_catalog_variables(
            self.problem.input_space.variables
        ).items():
            property_names = tuple(
                property_name
                for property_name in variable.catalog.numerical_property_names
                if property_name in couplings and property_name != name
            )
            error_messages.extend(
                self._get_catalog_output_errors(name, property_names, self.disciplines)
            )

        raise_errors(
            "The catalog variables cannot feed the disciplines unambiguously:",
            error_messages,
        )

    def get_top_level_disciplines(  # noqa:D102
        self, include_sub_formulations: bool = False
    ) -> tuple[Discipline, ...]:
        if self._process_discipline is None:
            return self.disciplines

        return (self._process_discipline,)

    def _get_normalization_factor(
        self,
        output_couplings: Iterable[str],
    ) -> RealArray:
        """Compute the normalization factor for all output couplings.

        A normalization factor is the difference between the lower and upper bounds.

        Args:
            output_couplings: The names of the coupling variables.

        Returns:
            The concatenation of the normalization factors for all output couplings.

        Raises:
            ValueError: When the bound range of a coupling variable is not finite.
        """
        variables = self.problem.input_space.variables
        name_to_factor = {
            name: np_abs(variables[name].upper_bound - variables[name].lower_bound)
            for name in output_couplings
        }
        unbounded_names = [
            name
            for name, factor in name_to_factor.items()
            if not isfinite(factor).all()
        ]
        if unbounded_names:
            msg = (
                "IDF formulation: "
                f"the variables {pretty_repr(unbounded_names)} "
                "have a non-finite bound range, "
                "so the consistency constraints cannot be scaled; "
                "use the setting normalize_constraints=False."
            )
            raise ValueError(msg)

        return concatenate(list(name_to_factor.values()))

    def _build_consistency_constraints(self) -> None:
        """Create the consistency constraints and add them to the optimization problem.

        The consistency constraints are equality constraints of the form "y = y_copy".
        """
        get_output_couplings = self.__coupling_structure.get_output_couplings
        return_strong_couplings_only = not self._settings.include_weak_coupling_targets
        for discipline in self.disciplines:
            if couplings := get_output_couplings(
                discipline, strong=return_strong_couplings_only
            ):
                constraint = ConsistencyConstraint(couplings, self)
                discipline_adapter = constraint.coupling_function.discipline_adapter
                if discipline_adapter.is_linear:
                    constraint = compute_linear_approximation(
                        constraint,
                        zeros(discipline_adapter.input_dimension),
                        f_type=constraint.ConstraintType.EQ,
                    )
                self.extra_constraint_functions.append(constraint)
