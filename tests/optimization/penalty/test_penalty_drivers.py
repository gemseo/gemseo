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
"""Tests of the penalty drivers on the same problems.

The expected values that depend on the driver are bound to its name,
so that the behaviours of the drivers can be compared.
"""

from __future__ import annotations

import pickle
from typing import TYPE_CHECKING
from typing import Final

import pytest
from numpy import array
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal

from gemseo.core.function.array_function import ArrayFunction
from gemseo.optimization import JoinesHouckAdditivePenalty_Settings
from gemseo.optimization import OptimizationProblem
from gemseo.optimization.factory import optimization_library_factory
from gemseo.space import DesignSpace
from gemseo.util.testing.helper import assert_exception

from .helper import choices

if TYPE_CHECKING:
    from gemseo.util.typing import RealArray


@pytest.mark.parametrize(
    ("mixed_problem", "settings"),
    [
        (OptimizationProblem.DifferentiationMethod.USER, {}),
        (OptimizationProblem.DifferentiationMethod.COMPLEX_STEP, {}),
        (
            OptimizationProblem.DifferentiationMethod.USER,
            {
                "max_iter": 40,
                "variable_strategy_settings": {
                    "d": JoinesHouckAdditivePenalty_Settings(C=0.5, tolerance=1e-4)
                },
            },
        ),
    ],
    ids=["user", "complex_step", "variable_strategy_settings"],
    indirect=["mixed_problem"],
)
def test_execute(penalty_driver, mixed_problem, settings) -> None:
    """Check that the driver drives the variables to the best admissible values.

    The database of the problem holds admissible points only,
    and the solution is the best one.
    With the complex step,
    the Jacobian of the objective is approximated,
    while the penalties, created by the driver, use their own.
    With the variable strategy settings,
    the discrete variable has its own strategy,
    driving it more slowly than the integer one.
    """
    result = penalty_driver.execute(mixed_problem, **settings)
    assert result.message == "Every penalty strategy has converged."
    for x in mixed_problem.database.get_x_vect_history():
        assert_array_equal(x[:3].real, x[:3].real.round())
        assert x[3].real in choices

    assert_array_equal(result.x_opt[:4], [3.0, 1.0, 7.0, 5.0])
    assert result.x_opt[4] == pytest.approx(0.3, abs=1e-6)
    assert_array_equal(result.x_opt_projected, result.x_opt)
    suffix = penalty_driver.penalty_suffix
    assert {f"n_{suffix}", f"m[0]_{suffix}", f"m[1]_{suffix}", f"d_{suffix}"} <= set(
        mixed_problem.database.get_function_names()
    )


outer_iterations_with_a_large_tolerance: Final[dict[str, int]] = {
    "sine": 2,
}
"""The numbers of outer iterations with a tolerance of 0.9, bound to the drivers.

The first sub-problem of the sine driver is unpenalized
and the penalties of its solution $(3.4, 1.4, 6.7, 3.6)$
are not all lower than 0.9,
unlike those of the second one.
"""


def test_strategy_settings(penalty_driver, mixed_problem) -> None:
    """Check that the strategy settings are used by the driver.

    With a large tolerance,
    the run stops after a few sub-problems,
    as soon as every penalty is lower than this tolerance.
    """
    result = penalty_driver.execute(
        mixed_problem,
        strategy_settings=JoinesHouckAdditivePenalty_Settings(tolerance=0.9),
    )
    assert result.message == "Every penalty strategy has converged."
    assert (
        mixed_problem.evaluation_counter.current
        == outer_iterations_with_a_large_tolerance[penalty_driver.name]
    )


x_without_reoptimization: Final[dict[str, float]] = {
    "sine": 0.42913001,
}
"""The values of the float variable without re-optimization, bound to the drivers."""


@pytest.mark.parametrize(
    "reoptimize", [False, True], ids=["no_reoptimization", "reoptimization"]
)
def test_reoptimize_continuous_variables(
    penalty_driver, constrained_mixed_problem, reoptimize
) -> None:
    """Check that the re-optimization makes the solution feasible.

    After two outer iterations,
    the integer and discrete variables are not admissible yet
    and their projection $(n, d) = (3, 1.5)$ breaks the constraint,
    unless $x$ is re-optimized for these values,
    which gives $x = 0.5$.
    """
    result = penalty_driver.execute(
        constrained_mixed_problem,
        max_iter=2,
        reoptimize_continuous_variables=reoptimize,
    )
    x = 0.5 if reoptimize else x_without_reoptimization[penalty_driver.name]
    assert_allclose(result.x_opt, [x, 3.0, 1.5], atol=1e-6)
    assert result.is_feasible is reoptimize


no_penalty_messages: Final[dict[str, str]] = {
    "sine": (
        "The problem has no integer variable "
        "and no discrete variable with several choices; "
        "SinePenaltyOptimization runs its sub-driver once, without penalty."
    ),
}
"""The messages logged without variable to penalize, bound to the drivers."""


@pytest.mark.parametrize(
    "with_single_choice", [False, True], ids=["float_only", "single_choice_discrete"]
)
def test_no_variable_to_penalize(penalty_driver, with_single_choice, caplog) -> None:
    """Check the run without variable to penalize.

    A discrete variable with a single choice is not penalized.
    """
    design_space = DesignSpace()
    design_space.add_real_variable("x", lower_bound=-2.0, upper_bound=2.0, value=0.0)
    if with_single_choice:
        design_space.add_discrete_variable("d", choices=[3.0], value=3.0)

    problem = OptimizationProblem(design_space)
    problem.objective = ArrayFunction(
        lambda x: (x[:1] - 0.3) ** 2,
        name="f",
        jac=lambda x: array([[2 * (x[0] - 0.3)] + [0.0] * (x.size - 1)]),
    )
    result = penalty_driver.execute(problem)
    assert no_penalty_messages[penalty_driver.name] in caplog.messages
    assert result.message == "Every penalty strategy has converged."
    assert result.x_opt[0] == pytest.approx(0.3, abs=1e-6)


@pytest.mark.parametrize(
    ("named_variables", "shared_variables"),
    [((), ("n", "m", "d")), (("m",), ("n", "d")), (("d", "m", "n"), ())],
    ids=["no_variable", "some_variables", "all_variables"],
)
def test_variable_strategy_settings(
    penalty_driver, mixed_problem, named_variables, shared_variables
) -> None:
    """Check the strategies handling the penalties of the named variables.

    Each named variable has its own strategy, in the order of the names,
    and the shared strategy, first, handles the others, if any,
    in the order of the design space,
    with a penalty per component.
    """
    shared_settings = JoinesHouckAdditivePenalty_Settings(C=1.0)
    name_to_settings = {
        name: JoinesHouckAdditivePenalty_Settings(C=0.1 * (i + 1))
        for i, name in enumerate(named_variables)
    }
    strategies = penalty_driver.create_penalties(
        mixed_problem,
        strategy_settings=shared_settings,
        variable_strategy_settings=name_to_settings,
    )
    suffix = penalty_driver.penalty_suffix
    names = {
        "n": [f"n_{suffix}"],
        "m": [f"m[0]_{suffix}", f"m[1]_{suffix}"],
        "d": [f"d_{suffix}"],
    }
    expected = []
    if shared_variables:
        expected.append((
            shared_settings,
            [name for variable in shared_variables for name in names[variable]],
        ))

    expected.extend((name_to_settings[name], names[name]) for name in named_variables)
    assert [
        (settings, [penalty.name for penalty in penalties])
        for settings, penalties in strategies
    ] == expected


penalty_evaluation_points: Final[dict[str, RealArray]] = {
    "sine": array([2.3, 1.2, 6.6, 3.3, 0.0]),
}
"""The points at which the penalties are evaluated, bound to the drivers.

They are points of the space the driver iterates on,
which may be an encoded space.
"""


def test_penalties_are_picklable(penalty_driver, mixed_problem) -> None:
    """Check that the penalties can be sent to other processes."""
    ((_, penalties),) = penalty_driver.create_penalties(mixed_problem)
    x = penalty_evaluation_points[penalty_driver.name]
    assert_array_equal(
        [penalty.evaluate(x) for penalty in pickle.loads(pickle.dumps(penalties))],
        [penalty.evaluate(x) for penalty in penalties],
    )


@pytest.mark.parametrize(
    "with_penalties", [True, False], ids=["with_penalties", "without_penalty"]
)
def test_variable_strategy_settings_unknown_names(
    penalty_driver, mixed_problem, with_penalties, snapshot
) -> None:
    """Check that a run is refused when a named variable has no penalty.

    The names of a float variable, of a discrete variable with a single choice
    and of a missing variable are refused,
    even when no variable is penalized.
    The name of an integer variable with equal bounds
    is refused by the drivers that do not penalize it.
    """
    if with_penalties:
        problem = mixed_problem
        problem.design_space.add_integer_variable(
            "e", lower_bound=2, upper_bound=2, value=2
        )
        names = ("x", "n", "c", "e", "z")
    else:
        design_space = DesignSpace()
        design_space.add_real_variable(
            "x", lower_bound=-2.0, upper_bound=2.0, value=0.0
        )
        problem = OptimizationProblem(design_space)
        problem.objective = ArrayFunction(lambda x: x[:1] ** 2, name="f")
        names = ("x", "c", "z")

    problem.design_space.add_discrete_variable("c", choices=[3.0], value=3.0)
    with assert_exception(ValueError, snapshot):
        penalty_driver.execute(
            problem,
            variable_strategy_settings=dict.fromkeys(
                names, JoinesHouckAdditivePenalty_Settings()
            ),
        )

    assert not problem.database


def get_vector_and_scalar_penalty_names(suffix: str) -> set[str]:
    """Return the names of the penalties of `m` and `m_0`.

    Args:
        suffix: The suffix of the names of the penalties.

    Returns:
        The names of the penalties.
    """
    return {f"m[0]_{suffix}", f"m[1]_{suffix}", f"m_0_{suffix}"}


def test_penalty_names_of_vector_and_scalar_variables(
    penalty_driver, vector_and_scalar_problem
) -> None:
    """Check that a component of a vector variable and a scalar variable never clash.

    The component 0 of a vector variable `m` and a scalar variable `m_0`
    have their own penalties,
    so that the run is not refused.
    """
    result = penalty_driver.execute(vector_and_scalar_problem)
    assert result.message == "Every penalty strategy has converged."
    assert set(
        vector_and_scalar_problem.database.get_function_names()
    ) >= get_vector_and_scalar_penalty_names(penalty_driver.penalty_suffix)


def test_export_of_the_penalties_of_vector_and_scalar_variables(
    penalty_driver, vector_and_scalar_problem
) -> None:
    """Check the export of the penalties of a vector and a scalar variable.

    The dataset of the database has a variable per penalty,
    including the ones of `m[0]` and `m_0`,
    whose names differ only by the brackets of the index.
    """
    penalty_driver.execute(vector_and_scalar_problem)
    dataset = vector_and_scalar_problem.to_dataset(categorize=False)
    assert set(dataset.variable_names) >= get_vector_and_scalar_penalty_names(
        penalty_driver.penalty_suffix
    )


def test_factory(penalty_driver) -> None:
    """Check that the driver is available through the factory."""
    assert optimization_library_factory.is_available(
        penalty_driver.driver_class.__name__
    )
