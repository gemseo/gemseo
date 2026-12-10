# Copyright 2022 Airbus SAS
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
#    INITIAL AUTHORS - API and implementation and/or documentation
#       :author: Damien Guenot
#       :author: Francois Gallard, Charlie Vanaret, Benoit Pauwels
#       :author: Gabriel Max De Mendonça Abrantes
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
"""Optimization problem."""

from __future__ import annotations

import contextlib
import logging
from copy import deepcopy
from typing import TYPE_CHECKING
from typing import ClassVar
from typing import Final
from typing import Literal
from typing import overload

import h5py
from numpy import atleast_1d
from numpy import bytes_
from numpy import eye as np_eye
from numpy import hstack
from numpy import ndarray
from numpy import zeros

from gemseo.core.function.array_function import ArrayFunction
from gemseo.core.function.concatenate import Concatenate
from gemseo.core.function.linear_composite_function import LinearCompositeFunction
from gemseo.core.function.linear_function import LinearFunction
from gemseo.core.problem.database import Database
from gemseo.core.problem.evaluation import EvaluationProblem
from gemseo.dataset.dataset import Dataset
from gemseo.dataset.io_dataset import IODataset
from gemseo.dataset.optimization_dataset import OptimizationDataset
from gemseo.dataset.optimization_metadata import OptimizationMetadata
from gemseo.optimization.aggregation.aggregation_func import (
    aggregate_positive_sum_square,
)
from gemseo.optimization.aggregation.aggregation_func import aggregate_sum_square
from gemseo.optimization.constraint_tolerances import ConstraintTolerances
from gemseo.optimization.core.constraints import Constraints
from gemseo.optimization.history import OptimizationHistory
from gemseo.optimization.multiobjective_result import MultiObjectiveOptimizationResult
from gemseo.optimization.pareto.pareto_front import ParetoFront
from gemseo.optimization.result import OptimizationResult
from gemseo.space._core.checking import check_design_space
from gemseo.space.design import DesignSpace
from gemseo.util.hdf5 import convert_h5_group_to_dict
from gemseo.util.hdf5 import get_hdf5_group
from gemseo.util.hdf5 import store_attr_h5data
from gemseo.util.hdf5 import store_h5data
from gemseo.util.string import MultiLineString
from gemseo.util.string import pretty_str
from gemseo.util.typing import RealArray

if TYPE_CHECKING:
    from collections.abc import Iterable

    from gemseo.util.typing import StrPath


logger = logging.getLogger(__name__)

BestInfeasiblePointType = tuple[
    RealArray | None, RealArray | None, bool, dict[str, RealArray]
]


class OptimizationProblem(EvaluationProblem[DesignSpace]):
    """An optimization problem.

    It extends an
    [EvaluationProblem][gemseo.core.problem.evaluation.EvaluationProblem]
    with an
    [objective][gemseo.optimization.problem.OptimizationProblem.objective]
    to minimize,
    or to maximize when
    [minimize_objective][gemseo.optimization.problem.OptimizationProblem.minimize_objective]
    is `False`,
    and with constraints added by
    [add_constraint][gemseo.optimization.problem.OptimizationProblem.add_constraint],
    which the problem rewrites as `g(x) <= 0` and `h(x) = 0`
    and judges against its
    [tolerances][gemseo.optimization.problem.OptimizationProblem.tolerances].
    The observables of an evaluation problem are still available;
    the objective and the constraints are evaluated, recorded and adapted
    exactly as they are.

    The input space is a
    [DesignSpace][gemseo.space.design.DesignSpace],
    exposed as
    [design_space][gemseo.optimization.problem.OptimizationProblem.design_space],
    which bounds the variables and gives the starting point.
    An optimization algorithm solves the problem
    and leaves its result in `solution`;
    [optimum][gemseo.optimization.problem.OptimizationProblem.optimum]
    reads the best feasible point back from the whole history,
    whatever ran it,
    a sampling algorithm included.
    """  # noqa: E501

    _is_optimization: ClassVar[bool] = True

    __constraints: Constraints
    """The constraints."""

    __tolerances: ConstraintTolerances
    """The constraint tolerances."""

    __minimize_objective: bool
    """Whether to minimize the objective."""

    _objective: ArrayFunction | None
    """The objective if set."""

    solution: OptimizationResult | None
    """The solution of the optimization problem if solved; otherwise `None`."""

    use_standardized_objective: bool
    """Whether to use standardized objective for logging and post-processing.

    The standardized objective corresponds to
    the original objective expressed as an objective to minimize.
    In other words,
    $f$ (resp. $-f$) is the standardized objective
    associated with the objective $f$ to minimize (resp. maximize).
    Drivers and databases handle standardized objectives
    but for convenience,
    it may be more relevant
    to log the expression and the values of the original objective.
    """

    # Enumerations
    AggregationFunction = Constraints.AggregationFunction
    DifferentiationMethod = EvaluationProblem.DifferentiationMethod
    ConstraintType = ArrayFunction.ConstraintType

    # HDF5 group names
    _constraints_group: Final[str] = "constraints"
    _objective_group: Final[str] = "objective"
    _observables_group: Final[str] = "observables"
    _opt_descr_group: Final[str] = "opt_description"
    _solution_group: Final[str] = "solution"
    _optim_description: ClassVar[tuple[str, ...]] = (
        "minimize_objective",
        "differentiation_step",
        "differentiation_method",
        "is_linear",
        "ineq_tolerance",
        "eq_tolerance",
    )
    _slack_variable: Final[str] = "slack_variable_{}"

    def __init__(
        self,
        design_space: DesignSpace,
        database: Database | None = None,
        differentiation_method: DifferentiationMethod = DifferentiationMethod.USER,
        differentiation_step: float = 1e-7,
        parallel_differentiation: bool = False,
        use_standardized_objective: bool = True,
    ) -> None:
        """
        Args:
            use_standardized_objective: Whether to use standardized objective
                for logging and post-processing.
        """  # noqa: D205, D212, D415
        check_design_space(
            design_space, "An OptimizationProblem", "an EvaluationProblem"
        )
        self.__tolerances = ConstraintTolerances()
        self._objective = None
        self.__constraints = Constraints(design_space, self.tolerances)
        self.__minimize_objective = True
        self.use_standardized_objective = use_standardized_objective
        self.solution = None
        super().__init__(
            design_space,
            database=database,
            differentiation_method=differentiation_method,
            differentiation_step=differentiation_step,
            parallel_differentiation=parallel_differentiation,
        )
        self._sequence_of_functions = [self.__constraints, *self._sequence_of_functions]
        self._function_names = ["_objective"]
        self.history = OptimizationHistory(self.constraints, self.database)

    @property
    def design_space(self) -> DesignSpace:
        """The design space on which the functions are evaluated.

        This is the
        [input_space][gemseo.core.problem.evaluation.EvaluationProblem.input_space]
        of the problem, which an optimization problem requires to be a design space.
        """
        return self.input_space

    @EvaluationProblem.database.setter
    def database(self, database: Database) -> None:
        """Set the database and update history."""
        # Note: Delegate the setter call to the base class
        # to get the same base behaviour.
        super(OptimizationProblem, type(self)).database.fset(self, database)
        self.history.database = database

    @property
    def is_linear(self) -> bool:
        """Whether the optimization problem is linear.

        An optimization problem is linear
        if and only if these three conditions are satisfied:

        - the objective function is linear,
        - the constraint functions are linear,
        - there is not aggregated constraint.
        """
        return (
            (
                self._objective is None
                or isinstance(
                    self.__get_fully_original(self._objective), LinearFunction
                )
            )
            and all(
                isinstance(self.__get_fully_original(function), LinearFunction)
                for function in self.__constraints
            )
            and not self.constraints.aggregated_constraint_indices
        )

    @staticmethod
    def __get_fully_original(function: ArrayFunction) -> ArrayFunction:
        """Return the function at the end of its chain of `original` functions.

        `original` stops at a wrapper a *different* problem installed, e.g.
        a sub-problem built by reusing the bound functions of the problem it
        comes from directly, such as an mNBI per-objective sub-problem
        reusing the constraints of the problem it was built from: one such
        function's own `original` is that other problem's wrapper, not the
        raw function underneath it. Deciding whether a function is linear
        needs to see past every one of these wrappers instead, so that
        reusing a bound linear function this way is not misclassified as
        non-linear only because of how the sub-problem was built.

        Args:
            function: The function to unwrap.

        Returns:
            The function at the end of its `original` chain.
        """
        while function.original is not function:
            function = function.original

        return function

    @property
    def tolerances(self) -> ConstraintTolerances:
        """The constraint tolerances."""
        return self.__tolerances

    @property
    def constraints(self) -> Constraints:
        """The constraints."""
        return self.__constraints

    @constraints.setter
    def constraints(self, functions: Iterable[ArrayFunction]) -> None:
        self.__constraints.clear()
        self.__constraints.extend(functions)

    @property
    def objective(self) -> ArrayFunction:
        """The objective function."""
        return self._objective

    @objective.setter
    def objective(self, function: ArrayFunction) -> None:
        function.f_type = function.FunctionType.OBJ
        self._objective = function
        self.history.objective_name = function.name

    @property
    def minimize_objective(self) -> bool:
        """Whether to minimize the objective."""
        return self.__minimize_objective

    @minimize_objective.setter
    def minimize_objective(self, value: bool) -> None:
        if self.__minimize_objective != value:
            self.__minimize_objective = not self.__minimize_objective
            self.objective = -self.objective

    def add_constraint(
        self,
        function: ArrayFunction,
        value: float = 0.0,
        constraint_type: ConstraintType | None = None,
        positive: bool = False,
    ) -> None:
        r"""Add an equality or inequality constraint to the optimization problem.

        An equality constraint is written as $c(x)=a$,
        a positive inequality constraint is written as $c(x)\geq a$
        and a negative inequality constraint is written as $c(x)\leq a$.

        Args:
            function: The function $c$.
                If its `f_type` is "eq",
                the constraint is $c(x)=0$ and the other arguments are ignored.
            value: The value $a$ parameterizing the constraint.
            constraint_type: The type of the constraint.
                If `None`,
                `function.f_type` must be either
                `ArrayFunction.ConstraintType.INEQ`
                or `ArrayFunction.ConstraintType.EQ`.
            positive: Whether the inequality constraint is positive.

        Raises:
            TypeError: When the constraint of a linear optimization problem
                is not an
                [LinearFunction][gemseo.core.function.linear_function.LinearFunction].
            ValueError: When the type of the constraint is missing.
        """
        if function.f_type.name in function.ConstraintType.__members__:
            formatted_constraint = function
        else:
            formatted_constraint = self.__constraints.format(
                function,
                value=value,
                constraint_type=constraint_type,
                positive=positive,
            )
        self._check_function_name(formatted_constraint)
        self.__constraints.append(formatted_constraint)

    def apply_exterior_penalty(
        self,
        objective_scale: float = 1.0,
        scale_inequality: float | RealArray = 1.0,
        scale_equality: float | RealArray = 1.0,
    ) -> None:
        r"""Reformulate the optimization problem using exterior penalty.

        Given the optimization problem with equality and inequality constraints:

        $$
            min_x f(x)

            s.t.

            g(x)\leq 0

            h(x)=0

            l_b\leq x\leq u_b
        $$

        The exterior penalty approach consists in building a penalized objective
        function that takes into account constraints violations:

        $$
            min_x \tilde{f}(x) = \frac{f(x)}{o_s} + s[\sum{H(g(x))g(x)^2}+\sum{h(x)^2}]

            s.t.

            l_b\leq x\leq u_b
        $$

        Where $H(x)$ is the Heaviside function,
        $o_s$ is the `objective_scale`
        parameter and $s$ is the scale parameter.
        The solution of the new problem approximate the one of the original problem.
        Increasing the values of `objective_scale` and scale,
        the solutions are closer but
        the optimization problem requires more and more iterations to be solved.

        Args:
            scale_equality: The equality constraint scaling constant.
            objective_scale: The objective scaling constant.
            scale_inequality: The inequality constraint scaling constant.
        """
        penalized_objective = self._objective / objective_scale
        previous_objective = self._objective
        previous_constraints = deepcopy(self.__constraints)
        self.__constraints.clear()
        for constraint in previous_constraints:
            if constraint.f_type == self.ConstraintType.INEQ:
                penalized_objective += aggregate_positive_sum_square(
                    constraint, scale=scale_inequality
                )
            else:
                penalized_objective += aggregate_sum_square(
                    constraint, scale=scale_equality
                )

            self.add_observable(constraint)

        self.objective = penalized_objective
        self.add_observable(previous_objective)

    def get_reformulated_problem_with_slack_variables(self) -> OptimizationProblem:
        r"""Add slack variables and replace inequality constraints with equality ones.

        Given the original optimization problem

        $$
        \begin{aligned}
            & \min_x f(x) \\
            & \text{subject to } g(x)\leq 0,\ h(x)=0,\ l_b\leq x\leq u_b,
        \end{aligned}
        $$

        this method adds a slack variable $s_g$ for each inequality constraint $g$
        and replaces this constraint by an equality constraint:

        $$
        \begin{aligned}
            & \min_{x,s} f(x) \\
            & \text{subject to } g(x)-s_g=0,\ h(x)=0,\ l_b\leq x\leq u_b,\ s_g\leq 0.
        \end{aligned}
        $$

        The slack variable $s_g$ has the dimension of $g$,
        and its i-th component is subtracted from the i-th component of $g(x)$.
        It is named `slack_variable_<name of g>`,
        its upper bound is 0
        and its initial value is 0.
        The new problem uses the differentiation method, the differentiation step,
        the parallel differentiation settings
        and the constraint tolerances of the original one.
        The observables are not passed to the new problem.
        The design space must have a current value,
        because this method evaluates the functions of the original problem
        at this value to get the dimension of each inequality constraint.
        The new objective is named `[f o A]`,
        where $A$ maps the new design vector to the original one,
        an equality constraint $h$ is named `[h o A]`
        and the equality constraint replacing an inequality constraint $g$
        is named `[[g o A]+offset_g]`.

        Returns:
            An optimization problem without inequality constraints,
            whose design space is a copy of the original one
            extended by the slack variables.

        Raises:
            ValueError: When the design space has no current value.
        """
        if not self.design_space.has_current_value:
            msg = (
                "The design space must have a current value "
                "to reformulate the problem with slack variables."
            )
            raise ValueError(msg)

        # Copy the original design space
        problem = OptimizationProblem(
            deepcopy(self.design_space),
            differentiation_method=self.differentiation_method,
            differentiation_step=self.differentiation_step,
            parallel_differentiation=self.parallel_differentiation,
        )
        problem.parallel_differentiation_options = dict(
            self.parallel_differentiation_options
        )
        problem.tolerances.equality = self.tolerances.equality
        problem.tolerances.inequality = self.tolerances.inequality

        # Evaluate the ArrayFunctions.
        self.evaluate_functions()

        # Add a slack variable to the copied design space for each
        # inequality constraint.
        for inequality_constraint in self.constraints.get_inequality_constraints():
            problem.input_space.add_real_variable(
                name=self._slack_variable.format(inequality_constraint.name),
                size=inequality_constraint.dim,
                value=0.0,
                upper_bound=0.0,
            )

        # Compute a restriction operator that goes from the new design space to the old
        # design space variables.
        dimension = self.design_space.dimension
        restriction_operator = hstack((
            np_eye(dimension),
            zeros((dimension, problem.input_space.dimension - dimension)),
        ))
        # Get the new problem objective function composing the initial objective
        # function with the restriction operator.
        problem.objective = LinearCompositeFunction(
            self._objective, restriction_operator
        )

        # Each constraint is passed to the new problem. Each inequality constraints is
        # modified first composing the initial constraint with the restriction operator
        # then subtracting s. Where s is the constraint slack variable previously built.
        # Each equality constraint is added composing the initial constraint with the
        # restriction operator.
        for constraint in self.__constraints:
            new_function = LinearCompositeFunction(constraint, restriction_operator)
            new_function.f_type = self.ConstraintType.EQ
            if constraint.f_type == self.ConstraintType.EQ:
                problem.add_constraint(new_function)
                continue

            slack_variable_name = self._slack_variable.format(constraint.name)
            slack_variable_indexes = problem.input_space.get_variables_indexes([
                slack_variable_name
            ])
            # The i-th component of the constraint
            # is offset by the i-th component of its slack variable.
            coefficients = zeros((
                slack_variable_indexes.size,
                problem.input_space.dimension,
            ))
            coefficients[:, slack_variable_indexes] = -np_eye(
                slack_variable_indexes.size
            )
            correction_term = LinearFunction(
                coefficients=coefficients,
                name=f"offset_{constraint.name}",
                input_names=problem.input_space.get_indexed_variable_names(),
                expr=f"-{slack_variable_name}",
            )
            problem.add_constraint(new_function + correction_term)

        return problem

    @property
    def functions(self) -> list[ArrayFunction]:  # noqa: D102
        return [self._objective, *self.__constraints, *super().functions]

    @property
    def original_functions(self) -> list[ArrayFunction]:  # noqa: D102
        return [
            self.objective.original,
            *self.__constraints.get_originals(),
            *super().original_functions,
        ]

    @property
    def standardized_objective_name(self) -> str:
        """The name of the standardized objective.

        Given an objective named `"f"`,
        the name of the standardized objective is `"f"` in the case of minimization
        and "-f" in the case of maximization.
        """
        return self._objective.name

    @property
    def objective_name(self) -> str:
        """The name of the objective."""
        if self.minimize_objective:
            return self._objective.name

        return self._objective.name[1:]

    def get_function_names(self, names: Iterable[str]) -> list[str]:
        """Return the names of the functions stored in the database.

        Args:
            names: The names of the outputs or constraints specified by the user.

        Returns:
            The names of the constraints stored in the database.
        """
        original_to_current_names = self.constraints.original_to_current_names
        function_names = []
        for name in names:
            if name in original_to_current_names:
                function_names.extend(original_to_current_names[name])
            else:
                function_names.append(name)

        return function_names

    def get_functions(
        self,
        no_db_no_norm: bool = False,
        observable_names: Iterable[str] | None = (),
        jacobian_names: Iterable[str] | None = None,
        evaluate_objective: bool = True,
        constraint_names: Iterable[str] | None = (),
    ) -> tuple[list[ArrayFunction], list[ArrayFunction]]:
        """
        Args:
            evaluate_objective: Whether to evaluate the objective.
            constraint_names: The names of the constraints to evaluate.
                If empty,
                then all the constraints are returned.
                If `None`,
                then no constraint is returned.
        """  # noqa: D205, D212
        output_functions = self._get_output_functions(
            no_db_no_norm, observable_names, evaluate_objective, constraint_names
        )
        return self._get_output_and_jacobian_functions(
            jacobian_names, output_functions, no_db_no_norm
        )

    def _get_options_for_get_functions(
        self, jacobian_names: list[str]
    ) -> dict[str, bool | list[str]]:
        return {
            "evaluate_objective": self._objective.name in jacobian_names,
            "constraint_names": [
                name
                for name in jacobian_names
                if name in self.constraints.original_to_current_names
            ],
        }

    def _get_output_functions(
        self,
        no_db_no_norm: bool,
        observable_names: Iterable[str] | None,
        evaluate_objective: bool,
        constraint_names: Iterable[str] | None,
    ) -> list[ArrayFunction]:
        """
        Args:
            evaluate_objective: Whether to evaluate the objective function.
            constraint_names: The names of the constraints to return.
                If empty,
                then all the constraints are returned.
                If `None`,
                then no constraint is returned.
        """  # noqa: D205, D212
        if not evaluate_objective:
            functions = []
        elif no_db_no_norm:
            functions = [self.objective.original]
        else:
            functions = [self._objective]

        if constraint_names:
            for name in constraint_names:
                functions.append(self.constraints.get_from_name(name, no_db_no_norm))
        elif constraint_names is not None and no_db_no_norm:
            functions += self.__constraints.get_originals()
        elif constraint_names is not None:
            functions += self.__constraints

        functions.extend(super()._get_output_functions(no_db_no_norm, observable_names))
        return functions

    # TODO: only one public use in DOELibrary and it seems to be a duplicate.
    def check(self) -> None:
        """Check if the optimization problem is ready for run.

        Raises:
            ValueError: If the objective function is missing.
        """
        if self._objective is None:
            msg = "Missing objective function in optimization problem."
            raise ValueError(msg)
        super().check()

    @property
    def optimum(self) -> OptimizationHistory.Solution:
        """The optimum solution within a given feasibility tolerance.

        This solution is defined by:

        - the value of the objective function,
        - the value of the design variables,
        - the indicator of feasibility of the optimal solution,
        - the value of the constraints,
        - the value of the gradients of the constraints.
        """
        return self.history.optimum

    def _get_string_representation(self) -> MultiLineString:
        mls = MultiLineString()
        mls.add("Optimization problem:")
        mls.indent()

        # objective representation
        if self.minimize_objective or self.use_standardized_objective:
            optimize_verb = "minimize "
            start = 0
        else:
            optimize_verb = "maximize "
            start = 1

        objective_function = [
            line for line in repr(self._objective).split("\n") if line
        ]
        if isinstance(self._objective.original, Concatenate):
            objective_function[0] = "_".join([
                function.name[start:] for function in self._objective.original.functions
            ])
        else:
            objective_function[0] = objective_function[0][start:]

        mls.add(optimize_verb + objective_function[0])
        for line in objective_function[1:]:
            mls.add(" " * len(optimize_verb) + line)

        # variables representation
        mls.add("with respect to {}", pretty_str(self.design_space, use_and=False))
        if self.__constraints:
            for type_, functions in [
                ("equality", tuple(self.constraints.get_equality_constraints())),
                ("inequality", tuple(self.constraints.get_inequality_constraints())),
            ]:
                if functions:
                    mls.add(f"under the {type_} constraints")
                    mls.indent()
                    for constraint in functions:
                        constraint = [c_i for c_i in str(constraint).split("\n") if c_i]
                        for constraint_i in constraint:
                            mls.add(constraint_i)
                    mls.dedent()

        return mls

    def _to_hdf_group(self, group: h5py.Group, append: bool) -> None:
        """Export the optimization problem to an open HDF group.

        Args:
            group: The open HDF group in which the problem should be exported.
            append: Whether to append the data to the group if not empty.
                Otherwise,
                overwrite data.
        """
        super()._to_hdf_group(group, append)
        if append and self._opt_descr_group in group:
            return

        opt_group = group.require_group(self._opt_descr_group)
        for attr_name in self._optim_description:
            if attr_name == "ineq_tolerance":
                attr = self.tolerances.inequality
            elif attr_name == "eq_tolerance":
                attr = self.tolerances.equality
            else:
                attr = getattr(self, attr_name)

            store_h5data(opt_group, attr, attr_name)

        store_attr_h5data(self._objective, group.require_group(self._objective_group))

        for functions, group_name in zip(
            [self.__constraints, self.observables],
            [self._constraints_group, self._observables_group],
            strict=True,
        ):
            if functions:
                function_group = group.require_group(group_name)
                for function in functions:
                    store_attr_h5data(
                        function, function_group.require_group(function.name)
                    )

        if self.solution is not None:
            sol_group = group.require_group(self._solution_group)
            store_attr_h5data(self.solution, sol_group)

    @classmethod
    def from_hdf(
        cls,
        file_path: StrPath,
        x_tolerance: float = 0.0,
        hdf_node_path: str = "",
    ) -> OptimizationProblem:
        """Import an optimization history from an HDF file.

        Args:
            file_path: The file containing the optimization history.
            x_tolerance: The tolerance on the design variables when reading the file.
            hdf_node_path: The path of the HDF node from which
                the database should be imported.
                If empty, the root node is considered.

        Returns:
            The read optimization problem.
        """
        msg = "Importing the optimization problem from the file %s"
        if hdf_node_path:
            msg += " at node %s"
            logger.info(msg, file_path, hdf_node_path)
        else:
            logger.info(msg, file_path)

        database = Database.from_hdf(file_path, hdf_node_path=hdf_node_path, log=False)
        design_space = database.input_space
        problem = OptimizationProblem(design_space, database=database)

        with h5py.File(file_path) as h5file:
            h5file = get_hdf5_group(h5file, hdf_node_path)
            if problem._solution_group in h5file:
                solution_data = convert_h5_group_to_dict(
                    h5file, problem._solution_group
                )
                for name in ["x_0_as_dict", "x_opt_as_dict", "x_opt_projected_as_dict"]:
                    if name in h5file:
                        solution_data[name] = convert_h5_group_to_dict(h5file, name)

                problem.solution = OptimizationResult.from_dict(solution_data)

            objective = ArrayFunction.init_from_dict_repr(
                **convert_h5_group_to_dict(h5file, problem._objective_group)
            )

            # The generated functions can be called at the x stored in
            # the database
            objective.set_pt_from_database(
                problem.database, design_space, x_tolerance=x_tolerance
            )
            problem.objective = objective

            group = get_hdf5_group(h5file, problem._opt_descr_group)
            for attr_name, attr in group.items():
                val = attr[()]
                if isinstance(val, bytes):
                    val = val.decode()

                if isinstance(val, ndarray) and isinstance(val[0], bytes_):
                    val = val[0].decode()

                if attr_name == "minimize_objective":
                    attr_name = "_OptimizationProblem__minimize_objective"

                if attr_name in ["is_linear", "pb_type"]:
                    continue

                setattr(problem, attr_name, val)

            for name, functions in zip(
                [problem._constraints_group, problem._observables_group],
                [problem.constraints, problem.observables],
                strict=False,
            ):
                if name in h5file:
                    group = get_hdf5_group(h5file, name)
                    for function_name in group:
                        functions.append(
                            ArrayFunction.init_from_dict_repr(
                                **convert_h5_group_to_dict(group, function_name)
                            )
                        )

            is_mono_objective = False
            with contextlib.suppress(ValueError):
                # Sometimes the dimension of the problem cannot be determined.
                is_mono_objective = problem.is_mono_objective

            if not is_mono_objective and problem._solution_group in h5file:
                pareto_front = (
                    ParetoFront.from_optimization_problem(problem)
                    if problem.solution.is_feasible
                    else None
                )
                problem.solution = MultiObjectiveOptimizationResult(
                    **problem.solution.__dict__, pareto_front=pareto_front
                )

        return problem

    @overload
    def to_dataset(
        self,
        name: str = "",
        categorize: Literal[True] = ...,
        export_gradients: bool = ...,
        input_values: Iterable[RealArray] = ...,
        opt_naming: Literal[False] = ...,
    ) -> IODataset: ...

    @overload
    def to_dataset(
        self,
        name: str = ...,
        categorize: Literal[True] = ...,
        export_gradients: bool = ...,
        input_values: Iterable[RealArray] = ...,
        opt_naming: Literal[True] = ...,
    ) -> OptimizationDataset: ...

    def to_dataset(
        self,
        name: str = "",
        categorize: bool = True,
        export_gradients: bool = False,
        input_values: Iterable[RealArray] = (),
        opt_naming: bool = True,
    ) -> Dataset:
        """
        Args:
            categorize: Whether to distinguish
                between the different groups of variables.
            opt_naming: Whether to
                put the design variables
                in the
                [design_group][gemseo.dataset.optimization_dataset.OptimizationDataset.design_group]
                and the functions in their specific groups
                ([objective_group][gemseo.dataset.optimization_dataset.OptimizationDataset.objective_group],
                [equality_constraint_group][gemseo.dataset.optimization_dataset.OptimizationDataset.equality_constraint_group],
                [inequality_constraint_group][gemseo.dataset.optimization_dataset.OptimizationDataset.inequality_constraint_group],
                [observable_group][gemseo.dataset.optimization_dataset.OptimizationDataset.observable_group]).
                Otherwise,
                put the design variables in the
                [input_group][gemseo.dataset.io_dataset.IODataset.input_group]
                and the functions and their derivatives in the
                [output_group][gemseo.dataset.io_dataset.IODataset.output_group].
        """  # noqa: D205, D212
        group_to_variables = {}
        if categorize:
            gradient_group = Dataset.gradient_group
            if opt_naming:
                dataset_class = OptimizationDataset
                input_group = OptimizationDataset.design_group
                output_group = OptimizationDataset.objective_group
                db_names = set(self.database.get_function_names())
                obj_name = (
                    self.standardized_objective_name
                    if self.use_standardized_objective is True
                    else self.objective.name
                )
                eq_names = [c.name for c in self.constraints.get_equality_constraints()]
                ineq_names = [
                    c.name for c in self.constraints.get_inequality_constraints()
                ]
                obs_names = [
                    o.name for o in self.observables
                ] + self.database.listener_output_names
                group_to_variables = {
                    OptimizationDataset.objective_group: [obj_name]
                    if obj_name in db_names
                    else [],
                    OptimizationDataset.equality_constraint_group: [
                        name for name in eq_names if name in db_names
                    ],
                    OptimizationDataset.inequality_constraint_group: [
                        name for name in ineq_names if name in db_names
                    ],
                    OptimizationDataset.observable_group: [
                        name for name in obs_names if name in db_names
                    ],
                }
            else:
                dataset_class = IODataset
                input_group = IODataset.input_group
                output_group = IODataset.output_group
        else:
            dataset_class = Dataset
            input_group = output_group = gradient_group = Dataset.default_group

        return self.database.to_dataset(
            name=name,
            export_gradients=export_gradients,
            input_values=input_values,
            dataset_class=dataset_class,
            input_group=input_group,
            output_group=output_group,
            gradient_group=gradient_group,
            optimization_metadata=self._get_optimization_metadata(),
            group_to_variables=group_to_variables,
        )

    @property
    def is_mono_objective(self) -> bool:
        """Whether the optimization problem is mono-objective.

        Raises:
            ValueError: When the dimension of the objective cannot be determined,
                e.g. when the objective is not set.
        """
        if self._objective is not None:
            dimension = self._objective.dim
            if dimension != 0:
                return dimension == 1

            n_output_names = len(self._objective.output_names)
            if n_output_names != 0:
                return n_output_names == 1

        msg = "Cannot determine the dimension of the objective."
        raise ValueError(msg)

    def get_functions_dimensions(
        self, names: Iterable[str] | None = None
    ) -> dict[str, int]:
        """Return the dimensions of the outputs of the problem functions.

        Args:
            names: The names of the functions.
                If `None`, then the objective and all the constraints are considered.

        Returns:
            The output dimensions of the functions associated with their names.
        """
        if names is None:
            names = [self._objective.name, *self.constraints.get_names()]

        return {name: self.get_function_dimension(name) for name in names}

    def get_function_dimension(self, name: str) -> int:
        """Return the dimension of a function of the problem (e.g. a constraint).

        Args:
            name: The name of the function.

        Returns:
            The dimension of the function.

        Raises:
            ValueError: If the function name is unknown to the problem.
            RuntimeError: If the function dimension is not available.
        """
        # Check that the required function belongs to the problem and get it
        for function in self.functions:
            if function.name == name:
                break
        else:
            msg = f"The problem has no function named {name}."
            raise ValueError(msg)

        # Get the dimension of the function output
        if function.dim:
            return function.dim

        if self.design_space.has_current_value:
            get_current_value = self.design_space.get_current_value
            if function.expects_normalized_inputs:
                current_variables = get_current_value(normalize=True)
            else:
                current_variables = get_current_value()

            return atleast_1d(function.evaluate(current_variables)).size

        msg = f"The output dimension of function {name} is not available."
        raise RuntimeError(msg)

    @property
    def scalar_constraint_names(self) -> list[str]:
        """The names of the scalar constraints.

        A scalar constraint is a constraint whose output is of dimension 1.
        """
        constraint_names = []
        for constraint in self.__constraints:
            dimension = self.get_function_dimension(constraint.name)
            if dimension == 1:
                constraint_names.append(constraint.name)
            else:
                constraint_names.extend([
                    constraint.get_indexed_name(index) for index in range(dimension)
                ])
        return constraint_names

    def _get_optimization_metadata(self) -> OptimizationMetadata:
        """Return the optimization metadata.

        Returns:
            The optimization metadata.
        """
        feasible_points_x_hist = self.history.feasible_points[0]
        feasible_iterations = [
            self.database.get_iteration(feasible_point)
            for feasible_point in feasible_points_x_hist
            if feasible_point in self.database
        ]
        optimum_iteration = (
            self.database.get_iteration(self.history.optimum.design)
            if self.database and self.history.optimum.design in self.database
            else None
        )

        return OptimizationMetadata(
            objective_name=self.objective_name,
            standardized_objective_name=self.standardized_objective_name,
            minimize_objective=self.minimize_objective,
            tolerances=self.tolerances,
            output_name_to_constraint_names=self.constraints.original_to_current_names,
            feasible_iterations=feasible_iterations,
            optimum_iteration=optimum_iteration,
            objective_output_names=tuple(self.objective.output_names),
        )
