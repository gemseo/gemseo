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
"""The base class of the penalty optimization drivers."""

from __future__ import annotations

import logging
from abc import abstractmethod
from copy import deepcopy
from itertools import starmap
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar
from typing import TypeVar

from numpy import allclose
from numpy import arange
from numpy import array_equal
from numpy import atleast_1d
from numpy import atleast_2d
from numpy import real
from numpy import result_type
from numpy import size
from numpy import zeros
from scipy.sparse import issparse

from gemseo.core.algorithm.base_driver_library import BaseDriverLibrary
from gemseo.core.function._nan import check_for_nan
from gemseo.core.function.array_function import ArrayFunction
from gemseo.core.function.evaluation_function import EvaluationFunction
from gemseo.core.problem.database import Database
from gemseo.core.problem.evaluation import EvaluationProblem
from gemseo.core.problem.termination_criterion import DesvarIsNan
from gemseo.core.problem.termination_criterion import FunctionIsNan
from gemseo.core.problem.termination_criterion import MaxTimeReached
from gemseo.core.problem.termination_criterion import TerminationCriterion
from gemseo.enum._variable_type import VariableType
from gemseo.optimization.core.base_optimization_library import BaseOptimizationLibrary
from gemseo.optimization.penalty.settings.base_penalty_optimization import (
    BasePenaltyOptimizationSettings,
)
from gemseo.optimization.penalty.strategy.factory import additive_penalty_factory
from gemseo.optimization.problem import OptimizationProblem
from gemseo.space.transformation._working import get_default_transformation_factories
from gemseo.space.transformation.normalization import SpaceNormalization
from gemseo.space.transformation.relaxation import SpaceRelaxation
from gemseo.util.derivative.approximation_mode import ApproximationMode

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Container
    from collections.abc import Mapping
    from collections.abc import Sequence

    from gemseo.optimization.core.base_optimizer_settings import BaseOptimizerSettings
    from gemseo.optimization.penalty.strategy.base_additive import BaseAdditivePenalty
    from gemseo.optimization.penalty.strategy.settings.base_additive import (
        BaseAdditivePenaltySettings,
    )
    from gemseo.optimization.result import OptimizationResult
    from gemseo.space.design import DesignSpace
    from gemseo.space.encoding.base import BaseSpaceEncoding
    from gemseo.space.transformation.base import BaseSpaceTransformation
    from gemseo.util.typing import IntegerArray
    from gemseo.util.typing import NumberArray
    from gemseo.util.typing import RealArray

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BasePenaltyOptimizationSettings)


class _DecodedFunction(ArrayFunction):
    """A function of the original space executed at a value of an encoded space.

    The function is executed at the relaxed value
    that a differentiable decoding maps the value of the encoded space to.
    Its Jacobian is the product of the ones of the function and of the decoding,
    when both are implemented.
    """

    _function: ArrayFunction
    """The function of the original space."""

    _decoding: ArrayFunction
    """The map from the encoded space to the original space."""

    def __init__(self, function: ArrayFunction, decoding: ArrayFunction) -> None:
        """
        Args:
            function: The function of the original space.
            decoding: The map from the encoded space to the original space.
        """  # noqa: D205, D212
        self._function = function
        self._decoding = decoding
        super().__init__(
            self._compute_output,
            name=function.name,
            f_type=function.f_type,
            jac=(
                self._compute_jacobian
                if function.has_jac and decoding.has_jac
                else None
            ),
            expr=function.expr,
            input_names=decoding.input_names,
            dim=function.dim,
            output_names=function.output_names,
            force_real=function.force_real,
        )

    def _compute_output(self, value: NumberArray) -> NumberArray:
        """Execute the function at the decoding of a value of the encoded space.

        Args:
            value: The value of the encoded space.

        Returns:
            The output of the function.
        """
        return self._function.func(atleast_1d(self._decoding.func(value)))

    def _compute_jacobian(self, value: NumberArray) -> NumberArray:
        """Compute the Jacobian with respect to a value of the encoded space.

        Args:
            value: The value of the encoded space.

        Returns:
            The Jacobian of the function composed with the decoding.
        """
        decoding_jacobian = self._decoding.jac(value)
        if not issparse(decoding_jacobian):
            # The Jacobian of a decoding to a space of dimension 1 may be 1-D.
            decoding_jacobian = atleast_2d(decoding_jacobian)

        return (
            self._function.jac(atleast_1d(self._decoding.func(value)))
            @ decoding_jacobian
        )


class _Insertion:
    """The map inserting the values of some components into a point.

    It is defined at the module level,
    so that the functions composed with it can be sent to other processes.
    """

    __indices: IntegerArray
    """The indices of the components in the point."""

    __jacobian: RealArray
    """The Jacobian of the map, constant."""

    __point: NumberArray
    """The point."""

    def __init__(self, point: NumberArray, indices: IntegerArray) -> None:
        """
        Args:
            point: The point.
            indices: The indices of the components in the point.
        """  # noqa: D205, D212
        self.__indices = indices
        self.__point = point
        self.__jacobian = zeros((point.size, indices.size))
        self.__jacobian[indices, arange(indices.size)] = 1.0

    def compute_output(self, value: NumberArray) -> NumberArray:
        """Insert the values of the components into the point.

        Args:
            value: The values of the components.

        Returns:
            The point with these values, complex when they are.
        """
        point = self.__point.astype(result_type(self.__point, value))
        point[self.__indices] = value
        return point

    def compute_jacobian(self, value: NumberArray) -> RealArray:
        """Compute the Jacobian of the map.

        Args:
            value: The values of the components.

        Returns:
            The Jacobian.
        """
        return self.__jacobian


class BasePenaltyOptimization(BaseOptimizationLibrary[T]):
    r"""The base class of the penalty optimization drivers.

    Such a driver solves a sequence of sub-problems
    whose objective is the objective $f$ of the problem
    modified by penalty strategies,
    e.g. $f + \sum_i \mu_i P_i$ for an additive strategy,
    whose parameters, e.g. the coefficients $\mu_i$,
    are updated from one sub-problem to the next.
    The constraints of the problem are passed to the sub-driver.
    Each sub-problem starts from the solution of the previous one, as it is,
    so that the outer iterates follow a continuation.

    A penalty $P_i$ is a non-negative function
    that the driver wants to be small at the solution,
    e.g. to drive relaxed integer variables to integer values.
    The derived class creates the penalties of the variables
    in `_create_variable_penalties()`,
    so that the user declares no penalty;
    a single strategy, set by `strategy_settings`, handles them all,
    except for the variables named in `variable_strategy_settings`,
    each of which has its own strategy.
    The derived class may also make the driver iterate on an encoded space
    in `_create_encoding()`,
    and may change the projection onto the domain the user declared
    in `_project_onto_declared_domain()`.
    With an encoding,
    the database of the problem holds no Jacobian,
    and `xtol_abs`, `xtol_rel` and the perturbations of an approximated Jacobian
    apply to the encoded variables.

    The driver iterates on a working problem, which is not normalized,
    since the sub-driver normalizes,
    and whose integer and discrete variables are relaxed:
    always for the kinds of variables the driver declares to handle,
    and according to `relax_integer_variables` and `relax_discrete_variables`
    for the other ones.

    ```mermaid
    flowchart TD
        A[Create the penalties and their strategies] --> B[Initial coefficients]
        B --> C[Solve the penalized sub-problem with the sub-driver]
        C --> N{"Stopped by a NaN or no solution?"}
        N -- yes --> H
        N -- no --> D[Record the outer iterate projected onto the declared domain]
        D --> E{"Converged, unchanged, max_iter or max_time?"}
        E -- no --> F[Update the coefficients] --> C
        E -- yes --> R{"reoptimize_continuous_variables?"}
        R -- yes --> G[Re-optimize the real variables, the others fixed] --> H
        R -- no --> H[Return the best feasible point of the database]
    ```

    The outer iterate is unchanged
    when each of its components changes within `xtol_abs` and `xtol_rel`,
    from the second sub-problem on,
    which stops the run unless `xtol_abs` is `None`,
    and `max_time` is checked between two sub-problems
    and before the re-optimization of the real variables.

    The functions are evaluated through a database of the driver,
    shared by all the sub-problems,
    so that a point is evaluated once over the whole sequence.
    The database of the problem receives the outer iterates
    projected onto the domain the user declared,
    e.g. with the relaxed integer variables rounded,
    with the values of the functions and of the penalties;
    each outer iterate is an iteration,
    even when its projection is already recorded,
    and a NaN at a projection stops the run.
    Without database (`use_database=False`),
    the driver records the objective and the penalties at the outer iterates
    in its own database only, for the strategies.

    As for the other drivers,
    the solution is the best feasible point of the database of the problem.
    It may come from an earlier outer iterate than the last one,
    e.g. the rounded solution of a sub-problem little penalized;
    without integer nor discrete variable,
    it is usually the unpenalized solution.
    The functions of the problem are evaluated at each projected outer iterate
    before it is recorded, and last at the solution,
    so that the disciplines hold the data of these points,
    e.g. for a BiLevel formulation or a scenario adapter.
    A warning is logged when a penalty is greater than the tolerance of its strategy
    at the last outer iterate of the continuation;
    a strategy without tolerance is not expected to converge.
    When the run stops because the outer iterate no longer changes,
    the warning suggests that the coefficients may be too small
    or increase too slowly,
    and that `xtol_abs=None` disables this stop.

    A penalty may leave the real variables optimal
    for relaxed values of the other variables,
    so that the projection of the last outer iterate breaks a constraint.
    With `reoptimize_continuous_variables`,
    the sub-driver then solves a last sub-problem, without penalty,
    with respect to the real variables only,
    the other ones being fixed at this projection,
    and its solution is recorded as an outer iterate,
    unless `max_time` is reached,
    in which case a warning says that this sub-problem is skipped.
    With an approximated Jacobian,
    the functions of this sub-problem are differentiated
    with respect to the real variables only.
    """

    _iterates_on_working_problem: ClassVar[bool] = True
    """The driver iterates on a working problem, whose variables are relaxed.

    The working problem keeps the coordinates the user declared,
    which the original functions of the problem take in the sub-problems.
    """

    _nan_message_prefixes: ClassVar[tuple[str, ...]] = (
        "Found a NaN in the output data of the function ",
        "Found a NaN in the input array ",
        FunctionIsNan._message,
        DesvarIsNan._message,
    )
    """The beginnings of the messages of a driver stopped by a NaN.

    A sub-driver stopped by a NaN returns a result
    that tells why it stopped only through its message,
    which starts with the message of the NaN criterion.
    """

    __decoding: ArrayFunction | None
    """The map from the encoded space to the relaxed original space, if any."""

    __encoding: BaseSpaceEncoding | None
    """The encoding of the space the driver iterates on, if any."""

    __encoding_constraints: tuple[ArrayFunction, ...]
    """The constraints of the encoding of the run, empty without encoding."""

    __last_recorded_point: NumberArray | None
    """The last projected outer iterate recorded in the database of the problem."""

    __n_obj_calls: int
    """The total number of objective calls of the sub-problems of the run."""

    __penalties: tuple[ArrayFunction, ...]
    """The penalties of the run."""

    __sub_algorithm_settings: BaseOptimizerSettings | None
    """The settings of the sub-driver of the run, created at launch."""

    __strategies: tuple[BaseAdditivePenalty[Any], ...]
    """The penalty strategies of the run."""

    def _get_default_transformation_factories(  # noqa: D102
        self, problem: OptimizationProblem
    ) -> list[Callable[[DesignSpace], BaseSpaceTransformation[DesignSpace]]]:
        # A penalty driver handles a kind of variable by relaxing and penalizing it,
        # so the kinds it declares to handle are relaxed,
        # as well as the ones its settings ask to relax.
        # The space is not normalized:
        # the sub-problems are built on the original functions,
        # which take the coordinates the user declared,
        # and the sub-driver normalizes according to its own settings.
        description = self.ALGORITHM_INFOS[self._algo_name]
        settings = self._settings
        return get_default_transformation_factories(
            problem.input_space,
            relax_integer=(
                description.handle_integer_variables or settings.relax_integer_variables
            ),
            relax_discrete=(
                description.handle_discrete_variables
                or settings.relax_discrete_variables
            ),
        )

    def _reset(self) -> None:
        super()._reset()
        self.__decoding = None
        self.__encoding = None
        self.__encoding_constraints = ()
        self.__last_recorded_point = None
        self.__n_obj_calls = 0
        self.__penalties = ()
        self.__strategies = ()
        self.__sub_algorithm_settings = None

    @abstractmethod
    def _create_variable_penalties(
        self, problem: OptimizationProblem
    ) -> Mapping[str, Sequence[ArrayFunction]]:
        """Create the penalties of the variables.

        Args:
            problem: The problem the user built,
                whose variables have the types and the domains the user declared.
                The penalties take the outer iterates as they are, relaxed,
                or in the encoded space with an encoding (see `_create_encoding()`).

        Returns:
            The penalties bound to the names of the variables they penalize,
            which `variable_strategy_settings` refers to,
            empty when no variable is penalized;
            the penalties of several variables may be bound to another name.
            A penalty must not be a function bound to the problem,
            e.g. got without `get_original=True`,
            whose hooks would count each evaluation of a sub-driver as an iteration,
            and its name must differ from the names of the other penalties
            and of the functions of the problem.
        """

    def __create_penalties(
        self, problem: OptimizationProblem
    ) -> list[tuple[BaseAdditivePenaltySettings, Sequence[ArrayFunction]]]:
        """Create the penalties and the settings of their strategies.

        The strategy set by `strategy_settings`, first,
        handles the penalties of the variables
        that `variable_strategy_settings` does not name,
        and each variable it names has its own strategy, in the order of the names.

        Args:
            problem: The problem the user built.

        Returns:
            The settings of each strategy with the penalties it handles,
            empty when no variable is penalized.

        Raises:
            ValueError: When `variable_strategy_settings` names a variable
                that the driver does not penalize.
        """
        name_to_penalties = self._create_variable_penalties(problem)
        settings = self._settings
        variable_strategy_settings = settings.variable_strategy_settings
        unknown_names = sorted(variable_strategy_settings.keys() - name_to_penalties)
        if unknown_names:
            expected = (
                f"the variables it penalizes are {', '.join(sorted(name_to_penalties))}"
                if name_to_penalties
                else "it penalizes no variable"
            )
            msg = (
                "The variable strategy settings name variables "
                f"that {self._algo_name} does not penalize: "
                f"{', '.join(unknown_names)}; {expected}."
            )
            raise ValueError(msg)

        if not name_to_penalties:
            logger.warning(
                "The problem has no variable to penalize; "
                "%s runs its sub-driver once, without penalty.",
                self._algo_name,
            )
            return []

        shared_penalties = [
            penalty
            for name, penalties in name_to_penalties.items()
            if name not in variable_strategy_settings
            for penalty in penalties
        ]
        strategies = [
            (strategy_settings, name_to_penalties[name])
            for name, strategy_settings in variable_strategy_settings.items()
        ]
        if shared_penalties:
            strategies.insert(0, (settings.strategy_settings, shared_penalties))

        return strategies

    def _create_encoding(
        self, problem: OptimizationProblem
    ) -> tuple[BaseSpaceEncoding, ArrayFunction] | None:
        """Create the encoding of the space the driver iterates on, if any.

        It is called before `_create_variable_penalties()`.

        Args:
            problem: The problem the user built,
                whose variables have the types and the domains the user declared.

        Returns:
            The encoding of the design space of the problem and the decoding,
            or `None` to iterate on the relaxed design space.
            The decoding is the differentiable map, with a Jacobian,
            from a 1-D value of the encoded space, which the driver relaxes,
            to the 1-D relaxed value of the original space
            at which the functions of the problem are executed.
            For any value `x` of the declared domain,
            `encode(x)` must satisfy the constraints of the encoding,
            whose names must differ from the names of the functions of the problem,
            and both the decoding and `decode` must give `x` back at `encode(x)`.
            The penalties must then not be functions of the problem,
            since they take a value of the encoded space.
            When `reoptimize_continuous_variables` is `True`,
            only the real variables that the encoded space holds under their names
            are re-optimized.
        """
        return None

    def _project_onto_declared_domain(self, x: NumberArray) -> NumberArray:
        """Project a relaxed value onto the domain the user declared.

        By default,
        an integer variable is rounded
        and a discrete variable is set at its nearest choice.

        Args:
            x: The relaxed value, in the coordinates the user declared.

        Returns:
            The projection.
        """
        return self._transformation.project(x)

    def _pre_run(self, problem: OptimizationProblem) -> None:
        # The database of the problem receives points of the declared domain only,
        # the starting point included,
        # which a missing value sets at the center of a relaxed variable.
        input_space = problem.input_space
        input_space.initialize_missing_current_values()
        input_space.set_current_value(
            self._project_onto_declared_domain(input_space.get_current_value())
        )
        super()._pre_run(problem)

    def _check_algorithm(self, problem: OptimizationProblem) -> None:
        # The run is refused before the working problem is built
        # and before any evaluation,
        # so the penalties are created here, from the problem the user built.
        super()._check_algorithm(problem)
        if self._settings.scaling_threshold is not None:
            msg = (
                f"{self._algo_name} does not support scaling_threshold, "
                "since its sub-problems are built on the original functions."
            )
            raise ValueError(msg)

        encoding_and_decoding = self._create_encoding(problem)
        if encoding_and_decoding is not None:
            self.__encoding, self.__decoding = encoding_and_decoding
            self.__check_decoding()
            self.__encoding_constraints = self.__encoding.create_constraints()
            self.__check_encoding_constraint_names(problem)

        self.__check_sub_driver(problem)
        self.__strategies, self.__penalties = self.__create_strategies(
            problem, self.__create_penalties(problem)
        )
        if self.__encoding is not None:
            self.__check_penalties_of_encoded_space(problem)
        # The base class warns only for a driver iterating on no working problem,
        # while this one does not normalize its working space either.
        settings = self._settings
        if (
            "normalize_design_space" in settings.model_fields_set
            and settings.normalize_design_space
        ):
            logger.warning(
                "The setting normalize_design_space is ignored by %s, "
                "whose sub-driver normalizes according to its own settings.",
                self._algo_name,
            )

    @staticmethod
    def __create_strategies(
        problem: OptimizationProblem,
        penalties: Sequence[
            tuple[BaseAdditivePenaltySettings, Sequence[ArrayFunction]]
        ],
    ) -> tuple[tuple[BaseAdditivePenalty[Any], ...], tuple[ArrayFunction, ...]]:
        """Create the penalty strategies.

        Args:
            problem: The problem to be solved.
            penalties: The settings of each strategy with the penalties it handles.

        Returns:
            The strategies and the penalties.

        Raises:
            ValueError: When a penalty is named as another penalty
                or as another function of the problem.
        """
        functions = tuple(
            function for _, functions in penalties for function in functions
        )
        names = tuple(function.name for function in functions)
        # A penalty may be an observable of the problem,
        # recognized by identity, which then does not take its name.
        penalty_ids = {id(function) for function in functions}
        problem_names = {
            problem.objective.name,
            *problem.constraints.get_names(),
            *(
                observable.name
                for observable in problem.observables
                if id(observable.original) not in penalty_ids
            ),
        }
        shared_names = sorted({name for name in names if names.count(name) > 1})
        taken_names = sorted(set(names) & problem_names)
        errors = []
        if shared_names:
            errors.append(
                f"these names are used by several penalties: {', '.join(shared_names)}"
            )

        if taken_names:
            errors.append(
                "these names are names of functions of the problem: "
                f"{', '.join(taken_names)}"
            )

        if errors:
            msg = f"A penalty must have a name of its own; {'; '.join(errors)}."
            raise ValueError(msg)

        strategies = tuple(
            starmap(additive_penalty_factory.create_from_settings, penalties)
        )
        return strategies, functions

    def __create_sub_algorithm_settings(self) -> BaseOptimizerSettings:
        """Create the settings of the sub-driver.

        The sub-driver uses a database, from which its solution is read,
        and the tolerances on the constraints set on this driver, if any.
        A warning is logged for each of these settings
        given to the sub-driver with another value.

        Returns:
            The settings of the sub-driver.
        """
        settings = self._settings
        sub_settings = settings.sub_algorithm_settings
        imposed_values = {"use_database": True}
        for name in ("eq_tolerance", "ineq_tolerance"):
            if name in settings.model_fields_set:
                imposed_values[name] = getattr(settings, name)

        for name, value in imposed_values.items():
            if (
                name in sub_settings.model_fields_set
                and getattr(sub_settings, name) != value
            ):
                reason = (
                    "which needs the database of each sub-problem to read its solution"
                    if name == "use_database"
                    else "which passes its own to the sub-problems, "
                    "since the constraints of the sub-problems "
                    "are the ones of the problem"
                )
                logger.warning(
                    "The setting %s of the sub-driver is ignored by %s, %s.",
                    name,
                    self._algo_name,
                    reason,
                )

        return sub_settings.model_copy(update=imposed_values)

    def __check_sub_driver(self, problem: OptimizationProblem) -> None:
        """Check that the sub-driver handles the constraints of the sub-problems.

        They are the constraints of the problem and of the encoding, if any.

        Args:
            problem: The problem to be solved.

        Raises:
            ValueError: When the sub-driver does not handle
                the equality or inequality constraints of the sub-problems.
        """
        # Imported here: importing the factory with this module would create it
        # before this class is defined, so it would never be discovered.
        from gemseo.optimization.factory import optimization_library_factory

        algo_name = self._settings.sub_algorithm_settings.target_class_name
        library = optimization_library_factory.create(algo_name)
        # The description that the sub-driver checks may depend on its settings,
        # e.g. on a local method.
        # They are created once, at launch, logging their warnings once.
        self.__sub_algorithm_settings = self.__create_sub_algorithm_settings()
        library._settings = self.__sub_algorithm_settings
        description = library._get_algorithm_description_to_check()
        f_types = {constraint.f_type for constraint in problem.constraints}
        f_types.update(constraint.f_type for constraint in self.__encoding_constraints)
        for kind, has_constraints, is_handled in (
            (
                "equality",
                ArrayFunction.FunctionType.EQ in f_types,
                description.handle_equality_constraints,
            ),
            (
                "inequality",
                ArrayFunction.FunctionType.INEQ in f_types,
                description.handle_inequality_constraints,
            ),
        ):
            if has_constraints and not is_handled:
                msg = (
                    f"The sub-driver {algo_name} of {self._algo_name} "
                    f"does not handle the {kind} constraints of its sub-problems; "
                    f"use a sub-driver handling {kind} constraints."
                )
                raise ValueError(msg)

    def __check_decoding(self) -> None:
        """Check that the decoding has a Jacobian.

        Raises:
            ValueError: When the decoding has no Jacobian.
        """
        if not self.__decoding.has_jac:
            msg = (
                f"The decoding of the encoding of {self._algo_name} "
                "must have a Jacobian, "
                "to differentiate the functions of the problem "
                "with respect to the encoded variables."
            )
            raise ValueError(msg)

    def __check_penalties_of_encoded_space(self, problem: OptimizationProblem) -> None:
        """Check that no penalty is a function of the problem.

        Args:
            problem: The problem to be solved.

        Raises:
            ValueError: When a penalty is a function of the problem.
        """
        function_ids = {id(function) for function in problem.original_functions}
        names = [
            penalty.name for penalty in self.__penalties if id(penalty) in function_ids
        ]
        if names:
            msg = (
                f"The penalties of {self._algo_name} "
                "cannot be functions of the problem, "
                "since they take a value of the encoded space: "
                f"{', '.join(names)}."
            )
            raise ValueError(msg)

    def __check_encoding_constraint_names(self, problem: OptimizationProblem) -> None:
        """Check that the constraints of the encoding have names of their own.

        Args:
            problem: The problem to be solved.

        Raises:
            ValueError: When a constraint of the encoding
                is named as a function of the problem.
        """
        taken_names = sorted(
            {constraint.name for constraint in self.__encoding_constraints}
            & set(problem.function_names)
        )
        if taken_names:
            msg = (
                f"The constraints of the encoding of {self._algo_name} "
                "must have names of their own; "
                "these names are names of functions of the problem: "
                f"{', '.join(taken_names)}."
            )
            raise ValueError(msg)

    def __encode(self, x: NumberArray) -> NumberArray:
        """Encode a value of the declared domain, if there is an encoding.

        Args:
            x: The value of the declared domain.

        Returns:
            The value of the space the driver iterates on.
        """
        if self.__encoding is None:
            return x

        return real(self.__encoding.encode(x))

    def __project(self, x: NumberArray) -> tuple[NumberArray, NumberArray]:
        """Project an outer iterate onto the declared domain.

        With an encoding,
        the outer iterate is decoded to a value of the declared domain
        whose components that are not encoded are then projected,
        and this value is encoded back.

        Args:
            x: The outer iterate.

        Returns:
            The projection in the coordinates the user declared
            and in the coordinates of the space the driver iterates on.
        """
        if self.__encoding is None:
            x_projected = self._project_onto_declared_domain(x)
            return x_projected, x_projected

        x_projected = self._project_onto_declared_domain(
            real(self.__encoding.decode(x))
        )
        return x_projected, self.__encode(x_projected)

    def _run(self, problem: OptimizationProblem) -> tuple[str, Any]:
        settings = self._settings
        sub_algorithm_settings = self.__sub_algorithm_settings
        strategies = self.__strategies
        driver_problem = self.__create_driver_problem(problem)
        functions = {function.name: function for function in driver_problem.observables}
        objective_name = problem.objective.name
        penalty_names = tuple(penalty.name for penalty in self.__penalties)
        names = [objective_name, *penalty_names]
        x_0 = real(problem.design_space.get_current_value())
        # The outer iterates are in the coordinates of the space
        # the driver iterates on, encoded or not.
        x = self.__encode(x_0)
        self.__check_scalar_functions(driver_problem, x, names)
        coefficients = {}
        for strategy in strategies:
            coefficients.update(strategy.get_initial_coefficients())

        from gemseo.optimization.factory import optimization_library_factory

        # With a database,
        # each outer iterate is counted as an iteration by the evaluation counter,
        # which the evaluation at the starting point may not have enabled,
        # e.g. when the database already holds it;
        # without database, no iteration is counted, as for the other drivers.
        # The criteria are checked first,
        # as the hooks of the functions of the problem do at a first new point,
        # e.g. when the iterations of a previous run already reach `max_iter`.
        if settings.use_database:
            self._problem.evaluation_counter.enabled = True

        # The database of the problem receives the projected outer iterates only,
        # whose relaxed variables take admissible values,
        # so it holds no relaxed variable.
        self._original_problem.database.relaxed_variable_names = set()
        self._check_stopping_criteria()
        message = "The maximum number of outer iterations is reached."
        # The last point at which the functions of the problem were evaluated
        # by this driver, if known,
        # and the last projected outer iterate, the starting point at first.
        last_recorded_point = last_projected_point = x_0
        misses_a_tolerance = False
        # Whether the continuation stopped because the outer iterate no longer changes.
        is_outer_iterate_unchanged = False
        # The last outer iterate and its projection
        # in the coordinates of the space the driver iterates on,
        # from which the real variables can be re-optimized,
        # `None` when the run stops on a NaN, without solution
        # or on a termination criterion.
        reoptimization_start = None
        for iteration in range(1, settings.max_iter + 1):
            sub_problem = self.__create_sub_problem(
                problem, driver_problem, functions, coefficients, x
            )
            sub_result = optimization_library_factory.execute(
                sub_problem, sub_algorithm_settings
            )
            self.__n_obj_calls += sub_problem.objective.n_calls
            # A sub-driver stopped by a NaN returns its best point,
            # so the run stops on this NaN, as the other drivers do,
            # with the message of the NaN criterion.
            # A meta sub-driver, such as MultiStart,
            # which tolerates a NaN in one of its sub-optimizations,
            # does not stop the run.
            # On these early stops,
            # the last outer iterate is already counted,
            # so the counter is disabled,
            # as when a criterion stops another driver.
            if isinstance(sub_result.message, str) and sub_result.message.startswith(
                self._nan_message_prefixes
            ):
                message = self.__name_nan(
                    sub_result.message, sub_problem.database, driver_problem.database
                )
                self._problem.evaluation_counter.enabled = False
                last_recorded_point = reoptimization_start = None
                break

            if sub_result.x_opt is None:
                message = (
                    f"The sub-driver found no solution of the sub-problem {iteration}."
                )
                self._problem.evaluation_counter.enabled = False
                last_recorded_point = reoptimization_start = None
                break

            # With the complex step, the design space is complex.
            x_new = real(sub_result.x_opt)
            # The continuation is driven by the relaxed outer iterate,
            # whose objective and penalties the sub-driver has evaluated,
            # while the database of the problem receives its projection
            # onto the domain the user declared,
            # e.g. an integer variable rounded,
            # so that the best feasible point of this database
            # is the best admissible point visited by the run.
            values = self.__get_values(driver_problem, x_new, names)
            x_projected, x_projected_driver = self.__project(x_new)
            nan_message = self.__record_outer_iterate(
                problem, driver_problem, x_projected, x_projected_driver
            )
            last_recorded_point = last_projected_point = x_projected
            if nan_message:
                # A NaN at the projected outer iterate stops the run,
                # as at a point of a sub-problem.
                message = nan_message
                self._problem.evaluation_counter.enabled = False
                reoptimization_start = None
                break

            reoptimization_start = (x_new, x_projected_driver)

            penalty_values = {name: values[name] for name in penalty_names}
            convergences = [
                strategy.has_converged(penalty_values) for strategy in strategies
            ]
            misses_a_tolerance = any(
                strategy.settings.tolerance is not None and not has_converged
                for strategy, has_converged in zip(
                    strategies, convergences, strict=True
                )
            )
            if all(convergences):
                message = "Every penalty strategy has converged."
                break

            # The first outer iterate is not compared with the starting point,
            # since the first sub-problem may be unpenalized:
            # starting from its solution would stop the run before any penalty.
            # The components are compared one by one,
            # so that a large one does not hide the changes of a small one.
            # Without `xtol_abs`,
            # the run goes on when a sub-problem returns its starting point,
            # since the next ones, with other coefficients, may move it.
            if (
                iteration > 1
                and settings.xtol_abs is not None
                and allclose(x_new, x, rtol=settings.xtol_rel, atol=settings.xtol_abs)
            ):
                message = "The outer iterate no longer changes."
                is_outer_iterate_unchanged = True
                break

            if iteration < settings.max_iter:
                # The functions of the sub-problems are not the ones of the problem,
                # whose hooks finalize an iteration and check the stopping criteria
                # at each new point,
                # so this is done here, between two sub-problems:
                # an outer iterate is an iteration of this driver,
                # counted by the evaluation counter of the problem,
                # unlike the starting point.
                # The run stops as it does on the other criteria.
                try:
                    if settings.use_database:
                        self._finalize_previous_iteration_using_database()
                    else:
                        self._check_stopping_criteria()
                except TerminationCriterion as termination_criterion:
                    message = (
                        f"{termination_criterion.message}GEMSEO stopped the driver."
                    )
                    # The last outer iterate is counted,
                    # so the counter is disabled,
                    # as when a criterion stops another driver.
                    self._problem.evaluation_counter.enabled = False
                    reoptimization_start = None
                    break
                new_coefficients = {}
                for strategy in strategies:
                    new_coefficients.update(
                        strategy.compute_coefficients(
                            penalty_values,
                            values[objective_name],
                            coefficients,
                            iteration,
                            driver_problem.database,
                        )
                    )

                coefficients = new_coefficients

            x = x_new

        real_names = self.__get_real_variable_names(driver_problem)
        if (
            settings.reoptimize_continuous_variables
            and reoptimization_start is not None
            and real_names
            and not array_equal(*reoptimization_start)
        ):
            if self.__is_max_time_reached():
                # The time ran out during the last sub-problem of the continuation,
                # so the run stops without the re-optimization,
                # with the message of the continuation,
                # which no criterion stopped.
                logger.warning(
                    "%s does not re-optimize the real variables "
                    "since the maximum time of %s seconds is reached.",
                    self._algo_name,
                    settings.max_time,
                )
            else:
                x_projected, nan_message = self.__reoptimize_continuous_variables(
                    problem,
                    driver_problem,
                    functions,
                    reoptimization_start[1],
                    real_names,
                )
                if x_projected is None:
                    # The disciplines hold the data of the last point
                    # the sub-driver tried.
                    last_recorded_point = None
                else:
                    last_recorded_point = last_projected_point = x_projected

                if nan_message:
                    message = nan_message
                    self._problem.evaluation_counter.enabled = False
                    last_recorded_point = None

        # The solution is the best feasible point of the database of the problem,
        # as for the other drivers,
        # and the disciplines must hold its data,
        # e.g. for a scenario adapter reading them.
        # They hold the data of the last recorded point,
        # evaluated before it was recorded,
        # except after a sub-driver stopped by a NaN or without solution,
        # where they hold the data of the last point this sub-driver tried;
        # without database, there is no solution
        # and the disciplines are left at the last projected outer iterate.
        solution = self.__get_solution_point(problem)
        if solution is None:
            solution = last_projected_point

        if last_recorded_point is None or not array_equal(
            solution, last_recorded_point
        ):
            self.__evaluate_original_functions(problem, solution)

        # A strategy without tolerance is not expected to converge,
        # e.g. a run solving `max_iter` sub-problems on purpose.
        if misses_a_tolerance:
            # The last outer iterate of the continuation is not the re-optimized one,
            # whose penalties are zero.
            if is_outer_iterate_unchanged:
                # The coefficients may be too small or increase too slowly
                # for a sub-problem to move the outer iterate.
                logger.warning(
                    "The penalty strategies have not converged: "
                    "a penalty is greater than the tolerance of its strategy "
                    "at the last outer iterate of the continuation, "
                    "which no longer changes; "
                    "the coefficients of the penalties may be too small "
                    "or increase too slowly; "
                    "xtol_abs=None disables the stop on an unchanged outer iterate."
                )
            else:
                logger.warning(
                    "The penalty strategies have not converged: "
                    "a penalty is greater than the tolerance of its strategy "
                    "at the last outer iterate of the continuation."
                )

        return message, None

    def __get_real_variable_names(self, driver_problem: EvaluationProblem) -> list[str]:
        """Return the names of the real variables to be re-optimized.

        Args:
            driver_problem: The problem of the driver.

        Returns:
            The names of the variables
            whose type is real in the space the user declared
            and that the space the driver iterates on holds,
            which an encoding may not carry over.
        """
        input_space = driver_problem.input_space
        return [
            name
            for name, variable in self._original_problem.design_space.variables.items()
            if variable.type == VariableType.REAL and name in input_space
        ]

    def __is_max_time_reached(self) -> bool:
        """Check whether the criterion on `max_time` holds.

        It is checked after the continuation,
        whose last outer iterate is not counted yet,
        so that the criterion on `max_iter`,
        checked after each counted outer iterate,
        does not hold.

        Returns:
            Whether the time ran out.
        """
        try:
            self._check_stopping_criteria()
        except MaxTimeReached:
            return True

        return False

    def __reoptimize_continuous_variables(
        self,
        problem: OptimizationProblem,
        driver_problem: EvaluationProblem,
        functions: Mapping[str, ArrayFunction],
        x: NumberArray,
        names: Sequence[str],
    ) -> tuple[NumberArray | None, str]:
        """Re-optimize the real variables with the other variables fixed.

        The sub-driver solves the problem without penalty
        with respect to the variables
        whose type is real in the space the user declared,
        the other components being fixed at their values at the starting point.
        The functions are composed with the affine map
        inserting the real variables into this point.
        The solution is recorded as an outer iterate.

        Args:
            problem: The problem to be solved.
            driver_problem: The problem of the driver.
            functions: The functions bound to the database of the driver.
            x: The starting point,
                a projected outer iterate
                in the coordinates of the space the driver iterates on.
            names: The names of the real variables to be re-optimized,
                at least one.

        Returns:
            The projection of the solution onto the domain the user declared,
            `None` when the sub-driver found no solution
            or when a NaN stopped it,
            and the message of the NaN criterion
            when a NaN stopped the sub-driver or holds at the solution,
            otherwise an empty string.
        """
        input_space = driver_problem.input_space
        indices = input_space.get_variables_indexes(names)
        design_space = input_space.filter(names, copy=True)
        design_space.set_current_value(x[indices])
        insertion_map = _Insertion(x, indices)
        insertion = ArrayFunction(
            insertion_map.compute_output,
            name="insertion",
            jac=insertion_map.compute_jacobian,
        )
        sub_problem = OptimizationProblem(design_space)
        sub_problem.stop_if_nan = problem.stop_if_nan
        sub_problem.objective = self.__create_reoptimization_function(
            driver_problem,
            functions[problem.objective.name],
            insertion,
            design_space,
        )
        for constraint in problem.constraints.get_originals():
            function = functions[constraint.name]
            function.f_type = constraint.f_type
            sub_problem.add_constraint(
                self.__create_reoptimization_function(
                    driver_problem, function, insertion, design_space
                )
            )

        from gemseo.optimization.factory import optimization_library_factory

        sub_result = optimization_library_factory.execute(
            sub_problem, self.__sub_algorithm_settings
        )
        self.__n_obj_calls += sub_problem.objective.n_calls
        if isinstance(sub_result.message, str) and sub_result.message.startswith(
            self._nan_message_prefixes
        ):
            # The run stops on this NaN, as during the continuation,
            # whose last outer iterate is an iteration.
            self.__finalize_last_outer_iterate()
            return None, self.__name_nan(
                sub_result.message,
                sub_problem.database,
                driver_problem.database,
                insertion=insertion,
            )

        if sub_result.x_opt is None:
            logger.warning(
                "The sub-driver found no solution "
                "of the re-optimization of the real variables."
            )
            return None, ""

        x_projected, x_projected_driver = self.__project(
            insertion.evaluate(real(sub_result.x_opt))
        )
        counter = self._problem.evaluation_counter
        # The last outer iterate of the continuation is not counted yet,
        # but finalized before the re-optimized one is recorded.
        if counter.enabled and counter.current + 1 >= counter.maximum:
            # The continuation used all the iterations,
            # so the re-optimized outer iterate is counted as an iteration
            # in addition to the `max_iter` ones of the continuation.
            counter.maximum += 1
            if self._progress_bar is not None:
                # The progress bar has no public way to change its total.
                self._progress_bar._tqdm_progress_bar.total += 1

        # The last outer iterate of the continuation is an iteration,
        # finalized before this new outer iterate is recorded.
        self.__finalize_last_outer_iterate()
        return x_projected, self.__record_outer_iterate(
            problem, driver_problem, x_projected, x_projected_driver
        )

    def __finalize_last_outer_iterate(self) -> None:
        """Finalize the last outer iterate of the continuation as an iteration.

        Without database or when the evaluation counter is disabled,
        no iteration is counted.
        """
        if self._settings.use_database and self._problem.evaluation_counter.enabled:
            self._finalize_previous_iteration()

    def __create_reoptimization_function(
        self,
        driver_problem: EvaluationProblem,
        function: ArrayFunction,
        insertion: ArrayFunction,
        design_space: DesignSpace,
    ) -> ArrayFunction:
        """Create a function of the re-optimization of the real variables.

        It is a function of the problem of the driver
        composed with the map inserting the real variables
        into a point of the space the driver iterates on,
        so that its evaluations are recorded in the database of the driver.
        When the Jacobians of the problem of the driver are approximated,
        the Jacobian of the composition is approximated
        with respect to the real variables only,
        with the same method and step,
        rather than as the product of a Jacobian approximated over the whole space
        and the Jacobian of the insertion,
        which would perturb the fixed variables too.
        As for the problem of the driver,
        its perturbations are not recorded,
        and they are taken in the normalized space
        when the sub-driver normalizes the design space.

        Args:
            driver_problem: The problem of the driver.
            function: The function of the problem of the driver,
                bound to its database.
            insertion: The map inserting the real variables
                into a point of the space the driver iterates on.
            design_space: The space of the real variables.

        Returns:
            The function of the re-optimization.
        """
        composition = _DecodedFunction(function, insertion)
        differentiation_method = driver_problem.differentiation_method
        if differentiation_method not in set(ApproximationMode):
            return composition

        approximation = EvaluationFunction(
            _DecodedFunction(function._wrapped_function, insertion),
            store_jacobian=False,
            design_space=design_space,
            stop_if_nan=False,
            owner=driver_problem,
            differentiation_method=differentiation_method,
            differentiation_method_options={
                "step": driver_problem.differentiation_step,
                "normalize": False,
                "parallel": driver_problem.parallel_differentiation,
                **driver_problem.parallel_differentiation_options,
            },
        )
        if self._settings.sub_algorithm_settings.normalize_design_space:
            approximation.set_perturbation_transformation(
                SpaceNormalization(design_space)
            )

        return ArrayFunction(
            composition.func,
            name=composition.name,
            f_type=composition.f_type,
            jac=approximation.jac,
            expr=composition.expr,
            input_names=composition.input_names,
            dim=composition.dim,
            output_names=composition.output_names,
            force_real=composition.force_real,
        )

    def __name_nan(
        self,
        message: str,
        sub_database: Database,
        driver_database: Database,
        insertion: ArrayFunction | None = None,
    ) -> str:
        """Name the function of the problem in the message of a NaN criterion.

        The message of the sub-driver names a function of the sub-problem,
        e.g. the objective composed with the penalties.
        It names the function of the problem instead
        when the database of the driver holds its NaN
        at a point of the database of the sub-problem,
        which is not the case without database,
        for a Jacobian not stored
        or when the sub-driver evaluates in other processes.
        With an encoding, the point is the relaxed value of the problem.

        Args:
            message: The message of the sub-driver.
            sub_database: The database of the sub-problem.
            driver_database: The database of the driver.
            insertion: The map from a point of the database of the sub-problem
                to a point of the database of the driver,
                e.g. inserting the real variables of a re-optimization
                into a point of the space the driver iterates on,
                if any.

        Returns:
            The message of the NaN criterion.
        """
        decoding = self.__decoding
        for input_value in sub_database:
            x = input_value.unwrap()
            if insertion is not None:
                x = insertion.evaluate(x)

            x_problem = x if decoding is None else atleast_1d(decoding.func(x))
            nan_message = self.__get_nan_message(
                driver_database.get(x) or {}, x_problem
            )
            if nan_message:
                return nan_message

        return message

    @staticmethod
    def __get_nan_message(values: Mapping[str, NumberArray], x: NumberArray) -> str:
        """Return the message of the NaN criterion for values at a point.

        Args:
            values: The values of functions and Jacobians at the point,
                bound to their names in a database.
            x: The point.

        Returns:
            The message of the NaN criterion when a value holds a NaN,
            otherwise an empty string.
        """
        for name, value in values.items():
            try:
                check_for_nan(value, True, name.removeprefix(Database.grad_tag), x)
            except FunctionIsNan as nan_criterion:
                return f"{nan_criterion.message}GEMSEO stopped the driver."

        return ""

    def _finalize_previous_iteration(self) -> None:
        # Called once an outer iterate is recorded,
        # the progress bar shows this projected outer iterate,
        # which may be a point the database of the problem already holds,
        # rather than the last point stored in this database.
        self._problem.evaluation_counter.current += 1
        if self._progress_bar is not None:
            self._progress_bar.update(
                Database.get_hashable_ndarray(self.__last_recorded_point)
            )

    def _check_stopping_criteria(self) -> None:
        # The criteria of the optimizers on the objective and on the design,
        # e.g. `ftol_rel`, do not apply to the outer iterates.
        BaseDriverLibrary._check_stopping_criteria(self)

    @staticmethod
    def __evaluate_original_functions(
        problem: OptimizationProblem,
        x: NumberArray,
        names: Container[str] | None = None,
    ) -> None:
        """Evaluate the original objective and constraints of the problem at a point.

        The disciplines computing them then hold the data of this point.

        Args:
            problem: The problem to be solved.
            x: The point.
            names: The names of the functions to be evaluated.
                If `None`, evaluate all of them.
        """
        for function in (
            problem.objective.original,
            *problem.constraints.get_originals(),
        ):
            if names is None or function.name in names:
                function.evaluate(x)

    def __create_driver_problem(
        self, problem: OptimizationProblem
    ) -> EvaluationProblem:
        """Create the problem of the driver, whose database is shared.

        Its observables are the original objective, constraints and penalties
        of the problem, bound to its database.
        The original functions are used, not the ones of the problem,
        whose hooks would count each evaluation of a sub-driver
        as an iteration of this driver.

        Args:
            problem: The problem to be solved.

        Returns:
            The problem of the driver.
        """
        encoding = self.__encoding
        if encoding is None:
            input_space = deepcopy(problem.design_space)
        else:
            # The encoded variables are relaxed,
            # as well as the integer and discrete variables carried over,
            # which the driver handles or the settings ask to relax,
            # since the run would be refused otherwise.
            input_space = SpaceRelaxation(
                deepcopy(encoding.encoded_space)
            ).working_space

        driver_problem = EvaluationProblem(
            input_space,
            differentiation_method=problem.differentiation_method,
            differentiation_step=problem.differentiation_step,
            parallel_differentiation=problem.parallel_differentiation,
        )
        driver_problem.parallel_differentiation_options = (
            problem.parallel_differentiation_options
        )
        # A NaN must reach the sub-problem,
        # which records it in its database before stopping its sub-driver,
        # as any problem does,
        # so that a meta sub-driver such as MultiStart
        # treats a sub-optimization stopped by a NaN as it does alone.
        driver_problem.stop_if_nan = False
        functions = (
            problem.objective.original,
            *problem.constraints.get_originals(),
        )
        decoding = self.__decoding
        decoded_functions = (
            functions
            if decoding is None
            else tuple(_DecodedFunction(function, decoding) for function in functions)
        )
        for function in (*decoded_functions, *self.__penalties):
            # Adding a function as an observable changes its type,
            # so the problem of the driver observes a wrapper
            # to leave the functions of the problem unchanged.
            driver_problem.add_observable(self.__wrap(function))

        driver_problem.bind_functions(
            use_database=self._settings.use_database,
            store_jacobian=self._settings.store_jacobian,
        )
        if driver_problem.differentiation_method in set(ApproximationMode):
            # The differentiation method of the problem is the choice of the user
            # for the functions of the problem,
            # e.g. because a discipline has no Jacobian,
            # while a penalty created by this driver has an exact Jacobian, if any:
            # such a penalty is bound without approximation,
            # unlike a penalty which is a function of the problem.
            self.__bind_penalties_without_approximation(driver_problem)

        if self._settings.sub_algorithm_settings.normalize_design_space:
            # As for a driver iterating on a working problem,
            # an approximated Jacobian perturbs in the coordinates
            # the sub-driver iterates on, here normalized,
            # so that the step is relative to the range of each variable.
            # This guess does not hold for a meta-driver,
            # which may not normalize according to this setting
            # (see the limitations of the settings).
            transformation = SpaceNormalization(driver_problem.input_space)
            # The binding makes each observable an evaluation function.
            for function in driver_problem.observables:
                function.set_perturbation_transformation(transformation)

        # The problem has evaluated its functions at the starting point,
        # so the driver need not evaluate them again.
        # The penalties are not taken from its database,
        # which may hold the ones of a previous run,
        # created from another problem or other settings.
        x_0 = real(problem.design_space.get_current_value())
        values = problem.database.get(x_0)
        # The starting point is in the declared domain (see `_pre_run`),
        # so it can be encoded.
        if values and self._settings.use_database:
            names = {function.name for function in functions}
            # The decoding of the encoded starting point is the starting point,
            # but the Jacobians are not computed
            # with respect to the encoded variables.
            driver_problem.database.store(
                self.__encode(x_0),
                {
                    name: value
                    for name, value in values.items()
                    if name in names
                    or (
                        encoding is None
                        and name.removeprefix(Database.grad_tag) in names
                    )
                },
            )

        return driver_problem

    def __bind_penalties_without_approximation(
        self, driver_problem: EvaluationProblem
    ) -> None:
        """Bind the penalties created by this driver without approximation.

        They are bound as by `bind_functions`, but without approximation.
        A penalty which is a function of the problem the user built,
        recognized by identity,
        keeps the differentiation method of this problem.

        Args:
            driver_problem: The problem of the driver.
        """
        problem = self._original_problem
        function_ids = {id(function) for function in problem.original_functions}
        names = {
            penalty.name
            for penalty in self.__penalties
            if penalty.has_jac and id(penalty) not in function_ids
        }
        observables = driver_problem.observables
        input_space = driver_problem.input_space
        for index, function in enumerate(observables):
            if function.name in names:
                observables[index] = EvaluationFunction(
                    function._wrapped_function,
                    driver_problem.database if self._settings.use_database else None,
                    store_jacobian=self._settings.store_jacobian,
                    support_sparse_jacobian=False,
                    design_space=(
                        input_space if input_space._supports_normalization else None
                    ),
                    stop_if_nan=driver_problem.stop_if_nan,
                    owner=driver_problem,
                )

    @staticmethod
    def __wrap(function: ArrayFunction) -> ArrayFunction:
        """Wrap a function, with the same name and the same Jacobian.

        The wrapper wraps the output function itself, not `evaluate`,
        and takes `force_real` over,
        so that a Jacobian approximated by complex step,
        which calls the output function, keeps its imaginary part.

        Args:
            function: The function.

        Returns:
            The wrapper.
        """
        return ArrayFunction(
            function.func,
            name=function.name,
            force_real=function.force_real,
            jac=function.jac if function.has_jac else None,
            expr=function.expr,
            input_names=function.input_names,
            dim=function.dim,
            output_names=function.output_names,
        )

    def __create_sub_problem(
        self,
        problem: OptimizationProblem,
        driver_problem: EvaluationProblem,
        functions: Mapping[str, ArrayFunction],
        coefficients: Mapping[str, NumberArray],
        x: NumberArray,
    ) -> OptimizationProblem:
        """Create the sub-problem of an outer iteration.

        Args:
            problem: The problem to be solved.
            driver_problem: The problem of the driver.
            functions: The functions bound to the database of the driver.
            coefficients: The coefficients of the penalties.
            x: The starting point of the sub-problem.

        Returns:
            The sub-problem.
        """
        # The input space of the problem of the driver is relaxed,
        # so the sub-problem starts from the previous outer iterate as it is,
        # without projecting it onto the declared domain,
        # which would break the continuation.
        design_space = deepcopy(driver_problem.input_space)
        design_space.set_current_value(x)
        sub_problem = OptimizationProblem(design_space)
        sub_problem.stop_if_nan = problem.stop_if_nan
        objective = functions[problem.objective.name]
        for strategy in self.__strategies:
            objective = objective + strategy.create_weighted_penalty(
                functions, coefficients
            )

        sub_problem.objective = objective
        for constraint in problem.constraints.get_originals():
            function = functions[constraint.name]
            # The function is an observable of the problem of the driver,
            # whose type is set back to the one of the constraint.
            function.f_type = constraint.f_type
            sub_problem.add_constraint(function)

        for constraint in self.__encoding_constraints:
            sub_problem.add_constraint(constraint)

        return sub_problem

    def __check_scalar_functions(
        self,
        driver_problem: EvaluationProblem,
        x: NumberArray,
        names: Sequence[str],
    ) -> None:
        """Check that the objective and the penalties are scalar.

        Args:
            driver_problem: The problem of the driver.
            x: The starting point.
            names: The names of the objective and of the penalties.

        Raises:
            ValueError: When the objective or a penalty is not scalar.
        """
        values = self.__evaluate(driver_problem, x, names)
        non_scalar_names = [name for name in names if size(values[name]) != 1]
        if non_scalar_names:
            msg = (
                "The objective and the penalties must be scalar; "
                f"these ones are not: {', '.join(non_scalar_names)}."
            )
            raise ValueError(msg)

    def __evaluate(
        self,
        driver_problem: EvaluationProblem,
        x: NumberArray,
        names: Sequence[str],
    ) -> dict[str, NumberArray]:
        """Return the values of functions of the problem of the driver at a point.

        They are read in the database of the driver, if any,
        and evaluated otherwise.

        Args:
            driver_problem: The problem of the driver.
            x: The point.
            names: The names of the functions.

        Returns:
            The values of the functions, bound to their names.
        """
        database = driver_problem.database
        values = database.get(x) if self._settings.use_database else None
        if values is not None and all(name in values for name in names):
            return dict(values)

        outputs, _ = driver_problem.evaluate_functions(
            input_value=x,
            input_value_is_normalized=False,
            preprocess_input_value=False,
            output_functions=[
                driver_problem.observables.get_from_name(name) for name in names
            ],
        )
        return dict(database.get(x)) if self._settings.use_database else outputs

    def __get_values(
        self,
        driver_problem: EvaluationProblem,
        x: NumberArray,
        names: Sequence[str],
    ) -> dict[str, NumberArray]:
        """Return the values of the objective and of the penalties at an outer iterate.

        Without database,
        they are recorded in the database of the driver, for the strategies.

        Args:
            driver_problem: The problem of the driver.
            x: The outer iterate.
            names: The names of the objective and of the penalties.

        Returns:
            The values of the functions at the outer iterate,
            bound to their names.
        """
        values = self.__evaluate(driver_problem, x, names)
        if not self._settings.use_database:
            driver_problem.database.store(x, values)

        return values

    def __record_outer_iterate(
        self,
        problem: OptimizationProblem,
        driver_problem: EvaluationProblem,
        x: NumberArray,
        x_driver: NumberArray,
    ) -> str:
        """Record the projection of an outer iterate in the database of the problem.

        The functions of the problem are evaluated at this point before it is recorded,
        since the new-iteration listeners, e.g. of a BiLevel formulation,
        read the disciplines.
        Without database, nothing is recorded.

        Args:
            problem: The problem to be solved.
            driver_problem: The problem of the driver.
            x: The projection of the outer iterate.
            x_driver: The projection of the outer iterate
                in the coordinates of the space the driver iterates on.

        Returns:
            The message of the NaN criterion
            when a value at this point holds a NaN
            and the problem stops on a NaN,
            otherwise an empty string.
        """
        self.__last_recorded_point = x
        if not self._settings.use_database:
            self.__evaluate_original_functions(problem, x)
            return ""

        values = driver_problem.database.get(x_driver)
        if values is not None:
            # The database holds values at this point, even partial ones,
            # e.g. the objective and the constraints without the penalties
            # after a re-optimization,
            # which the functions bound to it return without calling the disciplines:
            # they hold the data of another point.
            # The functions whose values it misses are evaluated just below,
            # so only the original functions whose values it holds are evaluated here,
            # which calls each of them once at this point.
            self.__evaluate_original_functions(problem, x, values)

        values = self.__evaluate(
            driver_problem, x_driver, driver_problem.observables.get_names()
        )

        problem.database.store(
            x,
            values
            # The Jacobians with respect to the encoded variables
            # are not the ones with respect to the variables of the problem.
            if self._settings.store_jacobian and self.__encoding is None
            else {
                name: value
                for name, value in values.items()
                if not name.startswith(Database.grad_tag)
            },
        )
        # The functions of the problem of the driver do not stop on a NaN,
        # and the sub-drivers may not have evaluated this point.
        if problem.stop_if_nan:
            return self.__get_nan_message(values, x)

        return ""

    def __get_solution_point(self, problem: OptimizationProblem) -> NumberArray | None:
        """Return the design vector of the solution, i.e. of the best feasible point.

        Args:
            problem: The problem to be solved.

        Returns:
            The design vector of the best feasible point of the database,
            or the least infeasible one,
            `None` without database or when the database is empty.
        """
        if not self._settings.use_database or not problem.database:
            return None

        design = problem.history.optimum.design
        return design if design.size else None

    def _post_run(
        self,
        problem: OptimizationProblem,
        result: OptimizationResult,
        max_input_space_dimension_to_log: int,
    ) -> None:
        result.n_obj_call = self.__n_obj_calls
        super()._post_run(problem, result, max_input_space_dimension_to_log)
