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
"""Helpers for the tests of the base class of the penalty drivers."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING

from numpy import array
from numpy import cos
from numpy import pi
from numpy import sin

from gemseo.core.function.array_function import ArrayFunction
from gemseo.optimization import JoinesHouckAdditivePenalty_Settings
from gemseo.optimization import OptimizationProblem
from gemseo.optimization import SLSQP_Settings
from gemseo.optimization.core.base_optimization_library import (
    OptimizationAlgorithmDescription,
)
from gemseo.optimization.penalty.base_penalty_optimization import (
    BasePenaltyOptimization,
)
from gemseo.optimization.penalty.settings.base_penalty_optimization import (
    BasePenaltyOptimizationSettings,
)
from gemseo.optimization.penalty.strategy.settings.base_additive import (
    BaseAdditivePenaltySettings,
)
from gemseo.space import DesignSpace
from gemseo.util.testing.helper import assert_exception

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import ClassVar
    from typing import Final

    from gemseo.core.problem.database import Database
    from gemseo.util.typing import NumberArray

max_iter: Final[int] = 5
"""The number of outer iterations of the tests."""


not_converged_message: Final[str] = (
    "The penalty strategies have not converged: "
    "a penalty is greater than the tolerance of its strategy "
    "at the last outer iterate of the continuation."
)
"""The warning when a penalty is greater than the tolerance of its strategy."""

not_converged_unchanged_message: Final[str] = (
    "The penalty strategies have not converged: "
    "a penalty is greater than the tolerance of its strategy "
    "at the last outer iterate of the continuation, "
    "which no longer changes; "
    "the coefficients of the penalties may be too small "
    "or increase too slowly."
)
"""The warning when a penalty misses its tolerance at an unchanged outer iterate."""


class PenaltyOptimizationForTest_Settings(BasePenaltyOptimizationSettings):  # noqa: N801
    """The settings of the penalty driver of the tests."""

    penalties: Sequence[tuple[BaseAdditivePenaltySettings, tuple[str, ...]]] = ()
    """The settings of each strategy with the names of its penalties.

    The penalties are observables of the problem.
    """


class PenaltyOptimizationForTest(
    BasePenaltyOptimization[PenaltyOptimizationForTest_Settings]
):
    """A penalty driver taking its penalties among the observables of the problem."""

    ALGORITHM_INFOS: ClassVar[dict[str, OptimizationAlgorithmDescription]] = {
        "PenaltyOptimizationForTest": OptimizationAlgorithmDescription(
            algorithm_name="PenaltyOptimizationForTest",
            internal_algorithm_name="PenaltyOptimizationForTest",
            handle_equality_constraints=True,
            handle_inequality_constraints=True,
            settings_class=PenaltyOptimizationForTest_Settings,
        )
    }

    def __init__(self, algo_name: str = "PenaltyOptimizationForTest") -> None:  # noqa: D107
        super().__init__(algo_name)

    def _create_penalties(self, problem):
        return [
            (
                settings,
                [
                    problem.observables.get_from_name(name, get_original=True)
                    for name in names
                ],
            )
            for settings, names in self._settings.penalties
        ]


class Recorder:
    """The data of a run of a penalty driver, recorded by spying on public methods."""

    coefficient_history: list[dict[str, NumberArray]]
    """The coefficients of the sub-problems."""

    coefficients: dict[str, NumberArray]
    """The coefficients of the last sub-problem created."""

    database: Database | None
    """The database of the driver received by the strategies.

    `None` until a strategy receives it.
    """

    sub_problems: list[OptimizationProblem]
    """The sub-problems."""

    def __init__(self) -> None:  # noqa: D107
        self.coefficient_history = []
        self.coefficients = {}
        self.database = None
        self.sub_problems = []

    @property
    def solutions(self) -> list[float]:
        """The solutions of the sub-problems."""
        return [sub_problem.solution.x_opt.item() for sub_problem in self.sub_problems]


class CountingFunction(ArrayFunction):
    """A function counting the points at which it is called."""

    calls: Counter
    """The number of calls bound to the points, as tuples."""

    def __init__(self, func, name, jac=None) -> None:
        """
        Args:
            func: The function.
            name: The name of the function.
            jac: The Jacobian, if any.
        """  # noqa: D205, D212
        self.calls = Counter()

        def counted_func(x):
            self.calls[tuple(x.real)] += 1
            return func(x)

        super().__init__(counted_func, name=name, jac=jac)


def compute_objective(x: NumberArray) -> NumberArray:
    """Compute $(x-1)^2$.

    The function is defined at the module level to be sent to other processes.

    Args:
        x: The input value.

    Returns:
        The output value.
    """
    return (x - 1) ** 2


def compute_objective_jacobian(x: NumberArray) -> NumberArray:
    """Compute the Jacobian of $(x-1)^2$.

    Args:
        x: The input value.

    Returns:
        The Jacobian.
    """
    return 2 * (x - 1)


def compute_penalty(x: NumberArray) -> NumberArray:
    """Compute $x^2$.

    Args:
        x: The input value.

    Returns:
        The output value.
    """
    return x**2


def compute_penalty_jacobian(x: NumberArray) -> NumberArray:
    """Compute the Jacobian of $x^2$.

    Args:
        x: The input value.

    Returns:
        The Jacobian.
    """
    return 2 * x


def create_design_space(value: float = 1.5) -> DesignSpace:
    r"""Create the design space of the problems, $x \in [-2, 2]$.

    Args:
        value: The starting value of $x$.

    Returns:
        The design space.
    """
    design_space = DesignSpace()
    design_space.add_variable("x", lower_bound=-2.0, upper_bound=2.0, value=value)
    return design_space


def create_problem(
    minimize: bool = True, with_jacobian: bool = True
) -> OptimizationProblem:
    r"""Create a problem whose sub-problem $k$ has the solution $1/(1+\mu_k)$.

    The objective $(x-1)^2$, or its opposite to be maximized,
    and the penalty $x^2$ count their calls,
    and are read back from the problem by the tests which need them.

    Args:
        minimize: Whether to minimize the objective.
        with_jacobian: Whether the penalty has a Jacobian.

    Returns:
        The problem.
    """
    problem = OptimizationProblem(create_design_space())
    sign = 1.0 if minimize else -1.0
    problem.objective = CountingFunction(
        lambda x: sign * (x - 1) ** 2, "f", jac=lambda x: sign * 2 * (x - 1)
    )
    problem.minimize_objective = minimize
    problem.add_observable(
        CountingFunction(
            compute_penalty,
            "P",
            jac=compute_penalty_jacobian if with_jacobian else None,
        )
    )
    return problem


default_penalties: Final[
    tuple[tuple[BaseAdditivePenaltySettings, tuple[str, ...]], ...]
] = ((JoinesHouckAdditivePenalty_Settings(), ("P",)),)
"""The settings of the dynamic strategy penalizing P."""


def create_settings(
    penalties: Sequence[
        tuple[BaseAdditivePenaltySettings, tuple[str, ...]]
    ] = default_penalties,
    sub_settings: Mapping[str, float] | None = None,
    **settings,
) -> PenaltyOptimizationForTest_Settings:
    """Create the settings of the driver.

    Args:
        penalties: The settings of the penalty strategies
            with the names of their penalties.
        sub_settings: The settings of the SLSQP sub-driver,
            besides its maximum number of iterations, 50.
        **settings: The other settings of the driver.
            `max_iter` is the number of outer iterations of the tests by default
            and `sub_algorithm_settings` replaces the SLSQP sub-driver.

    Returns:
        The settings of the driver.
    """
    settings.setdefault(
        "sub_algorithm_settings", SLSQP_Settings(max_iter=50, **(sub_settings or {}))
    )
    settings.setdefault("max_iter", max_iter)
    return PenaltyOptimizationForTest_Settings(penalties=penalties, **settings)


def get_points(database) -> set[tuple[float, ...]]:
    """Return the points of a database.

    Args:
        database: The database.

    Returns:
        The points, as tuples.
    """
    return {tuple(x.unwrap()) for x in database}


def get_last_outer_iterate(problem) -> NumberArray:
    """Return the last outer iterate recorded in the database of a problem.

    Args:
        problem: The problem.

    Returns:
        The last outer iterate, projected onto the domain the user declared.
    """
    return problem.database.get_last_n_x_vect(1)[0]


def add_penalty(problem, name, func, jac) -> None:
    """Add a penalty to a problem.

    Args:
        problem: The problem.
        name: The name of the penalty.
        func: The function.
        jac: The Jacobian, if any.
    """
    problem.add_observable(ArrayFunction(func, name=name, jac=jac))


def create_integer_problem(with_jacobian: bool = True) -> OptimizationProblem:
    r"""Create a problem with an integer variable penalized by $\sin^2(\pi x)$.

    Args:
        with_jacobian: Whether the objective and the penalty have a Jacobian.

    Returns:
        The problem.
    """
    design_space = DesignSpace()
    design_space.add_variable(
        "x", type_="integer", lower_bound=0, upper_bound=10, value=1
    )
    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(
        lambda x: (x - 3.4) ** 2,
        name="f",
        jac=(lambda x: 2 * (x - 3.4)) if with_jacobian else None,
    )
    add_penalty(
        problem,
        "P",
        lambda x: sin(pi * x) ** 2,
        (lambda x: 2 * pi * sin(pi * x) * cos(pi * x)) if with_jacobian else None,
    )
    return problem


def assert_run_refused(driver, problem, settings, snapshot) -> None:
    """Check that a run is refused before any evaluation.

    Args:
        driver: The driver.
        problem: The problem.
        settings: The settings of the driver.
        snapshot: The snapshot of the error message.
    """
    with assert_exception(ValueError, snapshot):
        driver.execute(problem, settings=settings)

    assert not problem.database


def add_constraint(problem, constraint_type: str) -> None:
    """Add the constraint x >= 0.3 to a problem.

    Args:
        problem: The problem.
        constraint_type: The type of the constraint, either "eq" or "ineq".
    """
    problem.add_constraint(
        ArrayFunction(lambda x: 0.3 - x, name="g", jac=lambda x: array([[-1.0]])),
        constraint_type=constraint_type,
    )
