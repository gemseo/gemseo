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
"""Tests of a penalty driver iterating on an encoding."""

from __future__ import annotations

import itertools
import operator
import pickle
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from numpy import array
from numpy import array_equal
from numpy import asarray
from numpy import nan
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal
from pydantic import Field
from scipy.sparse import csr_array

from gemseo.core.function.array_function import ArrayFunction
from gemseo.core.function.linear_function import LinearFunction
from gemseo.enum import VariableType
from gemseo.optimization import JoinesHouckAdditivePenalty_Settings
from gemseo.optimization import L_BFGS_B_Settings
from gemseo.optimization import OptimizationProblem
from gemseo.optimization import SLSQP_Settings
from gemseo.optimization.core.base_optimization_library import (
    OptimizationAlgorithmDescription,
)
from gemseo.optimization.factory import optimization_library_factory
from gemseo.optimization.penalty.base_penalty_optimization import (
    BasePenaltyOptimization,
)
from gemseo.optimization.penalty.base_penalty_optimization import _DecodedFunction
from gemseo.optimization.penalty.settings.base_penalty_optimization import (
    BasePenaltyOptimizationSettings,
)
from gemseo.optimization.penalty.strategy.settings.base_additive import (
    BaseAdditivePenaltySettings,
)
from gemseo.optimization.scipy_local.scipy_local import ScipyOpt
from gemseo.space import DesignSpace
from gemseo.space.encoding.base import BaseSpaceEncoding

from .helper import CountingFunction
from .helper import add_penalty
from .helper import assert_run_refused

if TYPE_CHECKING:
    from typing import ClassVar
    from typing import Final

    from gemseo.util.typing import NumberArray

    from .helper import Recorder

choices: Final[NumberArray] = array([1.0, 2.0, 4.0])
"""The choices of the discrete variable `d` encoded by the tests."""


decoding_matrix: Final[NumberArray] = array([[1.0, 2.0, 0.0], [0.0, 0.0, 1.0]])
"""The matrix mapping `(d_increments, y)` to the relaxed `(d, y)`."""


decoding_offset: Final[NumberArray] = array([1.0, 0.0])
"""The offset mapping `(d_increments, y)` to the relaxed `(d, y)`."""


class EncodingForTest(BaseSpaceEncoding):
    r"""An incremental encoding of the discrete variable `d` followed by a real `y`.

    The choices $1, 2, 4$ of `d` are encoded by two increments $\beta$,
    $d = 1 + \beta_1 + 2\beta_2$.
    """

    def _create_encoded_space(self) -> DesignSpace:
        space = DesignSpace()
        original_space = self.original_space
        space.add_integer_variable(
            "d_increments",
            size=2,
            lower_bound=0,
            upper_bound=1,
            value=(
                self.encode(original_space.get_current_value())[:2]
                if original_space.has_current_value
                else None
            ),
        )
        space.add_variables_from(self.original_space, "y")
        return space

    def encode(self, value: NumberArray) -> NumberArray:
        d = value[..., :1]
        return asarray([*(d > choices[:-1]).ravel(), *value[..., 1:]], dtype=float)

    def decode(self, value: NumberArray) -> NumberArray:
        relaxed_value = decoding_matrix @ value + decoding_offset
        relaxed_value[0] = choices[abs(choices - relaxed_value[0].real).argmin()]
        return relaxed_value

    def create_constraints(self) -> tuple[ArrayFunction, ...]:
        return (
            LinearFunction(
                array([[-1.0, 1.0, 0.0]]),
                "d_increments_ordering",
                f_type=ArrayFunction.FunctionType.INEQ,
            ),
        )


def compute_increment_penalty(value: NumberArray) -> NumberArray:
    """Compute the penalty of the increments, zero at binary increments.

    Args:
        value: A value of the encoded space.

    Returns:
        The penalty.
    """
    beta = value[:2]
    return (beta * (1 - beta)).sum()


def compute_increment_penalty_jacobian(value: NumberArray) -> NumberArray:
    """Compute the Jacobian of the penalty of the increments.

    Args:
        value: A value of the encoded space.

    Returns:
        The Jacobian.
    """
    jacobian = 1 - 2 * value
    jacobian[2] = 0.0
    return jacobian


class EncodedPenaltyOptimizationForTest_Settings(BasePenaltyOptimizationSettings):  # noqa: N801
    """The settings of the penalty driver of the tests iterating on an encoding."""

    strategy_settings: BaseAdditivePenaltySettings = Field(
        default_factory=lambda: JoinesHouckAdditivePenalty_Settings(tolerance=1e-6),
        description="The settings of the penalty strategy of the increments.",
    )


class EncodedPenaltyOptimizationForTest(
    BasePenaltyOptimization[EncodedPenaltyOptimizationForTest_Settings]
):
    """A penalty driver iterating on the encoding of the tests."""

    ALGORITHM_INFOS: ClassVar[dict[str, OptimizationAlgorithmDescription]] = {
        "EncodedPenaltyOptimizationForTest": OptimizationAlgorithmDescription(
            algorithm_name="EncodedPenaltyOptimizationForTest",
            internal_algorithm_name="EncodedPenaltyOptimizationForTest",
            handle_equality_constraints=True,
            handle_inequality_constraints=True,
            handle_integer_variables=True,
            handle_discrete_variables=True,
            settings_class=EncodedPenaltyOptimizationForTest_Settings,
        )
    }

    def __init__(self, algo_name: str = "EncodedPenaltyOptimizationForTest") -> None:  # noqa: D107
        super().__init__(algo_name)

    def _create_encoding(self, problem):
        return EncodingForTest(problem.design_space), LinearFunction(
            decoding_matrix, "decoding", value_at_zero=decoding_offset
        )

    def _create_variable_penalties(self, problem):
        return {
            "d": [
                ArrayFunction(
                    compute_increment_penalty,
                    "increment_penalty",
                    jac=compute_increment_penalty_jacobian,
                )
            ]
        }


def compute_encoded_objective(x: NumberArray) -> NumberArray:
    """Compute the objective of the problem with a discrete variable.

    Args:
        x: The value of `(d, y)`.

    Returns:
        The objective.
    """
    return (x[0] - 2.9) ** 2 + (x[1] - 1) ** 2


def compute_encoded_objective_jacobian(x: NumberArray) -> NumberArray:
    """Compute the Jacobian of the objective of the problem with a discrete variable.

    Args:
        x: The value of `(d, y)`.

    Returns:
        The Jacobian.
    """
    return 2 * (x - array([2.9, 1.0]))


def create_encoded_problem(
    with_starting_value: bool = True,
) -> OptimizationProblem:
    """Create a problem with a discrete variable `d` and a real one `y`.

    The objective $(d-2.9)^2 + (y-1)^2$, minimal at $d=2$ and $y=1$,
    counts its calls
    and is read back from the problem by the tests which need it.

    Args:
        with_starting_value: Whether `d` has a starting value, 4.

    Returns:
        The problem.
    """
    design_space = DesignSpace()
    design_space.add_discrete_variable(
        "d", choices, value=4.0 if with_starting_value else None
    )
    design_space.add_variable("y", lower_bound=-2.0, upper_bound=2.0, value=0.0)
    problem = OptimizationProblem(design_space)
    problem.objective = CountingFunction(
        compute_encoded_objective, "f", jac=compute_encoded_objective_jacobian
    )
    return problem


class DiscreteEncodedPenaltyOptimizationForTest(EncodedPenaltyOptimizationForTest):
    """A penalty driver iterating on an encoding and handling discrete variables only.

    The increments of the encoding are integer variables.
    """

    ALGORITHM_INFOS: ClassVar[dict[str, OptimizationAlgorithmDescription]] = {
        "EncodedPenaltyOptimizationForTest": replace(
            EncodedPenaltyOptimizationForTest.ALGORITHM_INFOS[
                "EncodedPenaltyOptimizationForTest"
            ],
            handle_integer_variables=False,
        )
    }


@pytest.fixture(
    params=[
        EncodedPenaltyOptimizationForTest,
        DiscreteEncodedPenaltyOptimizationForTest,
    ],
    ids=["integer_and_discrete", "discrete_only"],
)
def encoded_run(
    request, recorder
) -> tuple[OptimizationProblem, CountingFunction, Recorder]:
    """A run on an encoded space.

    The driver handles either the integer and discrete variables
    or the discrete ones only,
    while the encoded variables are integer ones.

    Returns:
        The problem, its objective and the recorder of the run.
    """
    problem = create_encoded_problem()
    objective = problem.objective
    request.param().execute(
        problem, settings=EncodedPenaltyOptimizationForTest_Settings(max_iter=10)
    )
    return problem, objective, recorder


def test_encoding_solution(encoded_run) -> None:
    """Check that a run on an encoded space finds the admissible solution."""
    problem, _, _ = encoded_run
    assert_allclose(problem.solution.x_opt, [2.0, 1.0], atol=1e-6)


def test_encoding_starting_point(encoded_run) -> None:
    """Check that the value at the starting point is read at its encoding.

    The problem evaluates the objective at the starting point,
    and the driver reads this value at its encoding
    instead of evaluating it again.
    """
    _, objective, _ = encoded_run
    assert objective.calls[4.0, 0.0] == 1


def test_encoding_sub_problems(encoded_run) -> None:
    """Check that the sub-problems are built on the relaxed encoded space.

    The encoded variables are relaxed
    whatever the kinds of variables the driver handles.
    The sub-problems have the constraints of the encoding.
    """
    _, _, recorder = encoded_run
    for sub_problem in recorder.sub_problems:
        variables = sub_problem.design_space.variables
        assert list(variables) == ["d_increments", "y"]
        assert variables["d_increments"].type == VariableType.REAL
        assert sub_problem.constraints.get_names() == ["d_increments_ordering"]


def test_encoding_databases(encoded_run) -> None:
    """Check the databases of a run on an encoded space.

    The database of the problem holds decoded points only, without Jacobian,
    whose encodings are evaluated in the database of the driver.
    """
    problem, _, recorder = encoded_run
    encoding = EncodingForTest(problem.design_space)
    driver_database = recorder.database
    assert any(
        "@f" in driver_database.get(x) for x in driver_database.get_x_vect_history()
    )
    for x in problem.database.get_x_vect_history():
        assert x[0] in choices
        values = recorder.database.get(encoding.encode(x))
        assert_allclose(values["f"], compute_encoded_objective(x))
        assert_allclose(values["increment_penalty"], 0.0)
        assert not any(name.startswith("@") for name in problem.database.get(x))


def test_encoding_continuation(encoded_run) -> None:
    """Check that the continuation is driven by the relaxed outer iterates."""
    _, _, recorder = encoded_run
    sub_problems = recorder.sub_problems
    # A relaxed outer iterate is not the encoding of its decoding.
    first_increments = sub_problems[0].solution.x_opt[:2]
    assert not array_equal(first_increments, first_increments.round())
    for previous, current in itertools.pairwise(sub_problems):
        assert_allclose(current.database.get_x_vect(1), previous.solution.x_opt)


def test_encoding_and_jacobian_at_the_starting_point(recorder) -> None:
    """Check that a Jacobian at the starting point is not read at its encoding.

    It is computed with respect to the variables of the problem,
    not to the encoded ones.
    """
    problem = create_encoded_problem()
    x_0 = problem.design_space.get_current_value()
    problem.database.store(
        x_0,
        {
            "f": compute_encoded_objective(x_0),
            "@f": compute_encoded_objective_jacobian(x_0),
        },
    )
    result = EncodedPenaltyOptimizationForTest().execute(
        problem, settings=EncodedPenaltyOptimizationForTest_Settings(max_iter=10)
    )
    assert_allclose(result.x_opt, [2.0, 1.0], atol=1e-6)
    encoding = EncodingForTest(problem.design_space)
    assert recorder.database.get(encoding.encode(x_0))["@f"].shape == (3,)


def test_encoding_constraint_name_taken(snapshot) -> None:
    """Check that a constraint of the encoding must have a name of its own."""
    problem = create_encoded_problem()
    problem.add_constraint(
        ArrayFunction(operator.itemgetter(slice(1)), "d_increments_ordering"),
        constraint_type=ArrayFunction.ConstraintType.INEQ,
    )
    assert_run_refused(
        EncodedPenaltyOptimizationForTest(),
        problem,
        EncodedPenaltyOptimizationForTest_Settings(),
        snapshot,
    )


def test_encoding_nan() -> None:
    """Check that a NaN met by a sub-driver is reported at the relaxed point.

    This point is the relaxed value of the problem
    that the encoded point stands for.
    """
    problem = create_encoded_problem()

    def compute_objective(x: NumberArray) -> NumberArray:
        return nan if x[1] > 0.5 else compute_encoded_objective(x)

    problem.objective = ArrayFunction(
        compute_objective, "f", jac=compute_encoded_objective_jacobian
    )
    result = EncodedPenaltyOptimizationForTest().execute(
        problem, settings=EncodedPenaltyOptimizationForTest_Settings(max_iter=10)
    )
    assert result.message.startswith(
        "Found a NaN in the output data of the function f "
    )
    # The NaN was met by a sub-driver, not at a projected outer iterate.
    assert len(problem.database) == 1
    nan_point = array(result.message.split("[")[-1].split("]")[0].split(), dtype=float)
    assert nan_point.shape == (2,)
    assert nan_point[1] > 0.5


class SquaredPenaltyOptimizationForTest(EncodedPenaltyOptimizationForTest):
    """A penalty driver iterating on an encoding with a squared penalty.

    The gradient of the penalty vanishes at binary increments,
    so that the increments of the outer iterates are not binary.
    """

    def _create_variable_penalties(self, problem):
        return {
            "d": [
                ArrayFunction(
                    lambda value: compute_increment_penalty(value) ** 2,
                    "increment_penalty",
                    jac=lambda value: (
                        2
                        * compute_increment_penalty(value)
                        * compute_increment_penalty_jacobian(value)
                    ),
                )
            ]
        }


def test_encoding_and_nan_in_reoptimization(monkeypatch) -> None:
    """Check that a NaN met by the re-optimization is reported at the relaxed point.

    The re-optimization of the real variable `y`
    starts from the projection of the last outer iterate,
    whose increments are not binary.
    The objective and its Jacobian are NaN from the re-optimization on,
    so that its sub-driver meets a NaN
    at a point of `y` only,
    inserted into the encoded point and decoded to the relaxed point.
    """
    problem = create_encoded_problem()
    is_nan = False

    def compute_objective(x: NumberArray) -> NumberArray:
        return nan if is_nan else compute_encoded_objective(x)

    def compute_objective_jacobian(x: NumberArray) -> NumberArray:
        return x * nan if is_nan else compute_encoded_objective_jacobian(x)

    problem.objective = ArrayFunction(
        compute_objective, "f", jac=compute_objective_jacobian
    )
    execute = optimization_library_factory.execute

    def execute_reoptimization_with_nan(problem, settings):
        nonlocal is_nan
        is_nan = problem.design_space.variables.keys() == {"y"}
        return execute(problem, settings)

    monkeypatch.setattr(
        optimization_library_factory, "execute", execute_reoptimization_with_nan
    )
    result = SquaredPenaltyOptimizationForTest().execute(
        problem,
        settings=EncodedPenaltyOptimizationForTest_Settings(
            max_iter=3, reoptimize_continuous_variables=True
        ),
    )
    assert result.message == (
        "Found a NaN in the output data of the function f "
        "evaluated at the input array [2. 1.].GEMSEO stopped the driver."
    )


class RenamingEncodingForTest(EncodingForTest):
    """An encoding renaming the real variable `y`."""

    def _create_encoded_space(self) -> DesignSpace:
        space = super()._create_encoded_space()
        space.rename_variable("y", "y_encoded")
        return space


class RenamingPenaltyOptimizationForTest(EncodedPenaltyOptimizationForTest):
    """A penalty driver iterating on an encoding not carrying `y` over."""

    def _create_encoding(self, problem):
        _, decoding = super()._create_encoding(problem)
        return RenamingEncodingForTest(problem.design_space), decoding


def test_encoding_without_the_real_variable_and_reoptimization(recorder) -> None:
    """Check that the re-optimization skips a real variable the encoding renames."""
    problem = create_encoded_problem()
    result = RenamingPenaltyOptimizationForTest().execute(
        problem,
        settings=EncodedPenaltyOptimizationForTest_Settings(
            max_iter=2, reoptimize_continuous_variables=True
        ),
    )
    assert result.x_opt is not None
    assert len(recorder.sub_problems) == 2


def test_encoding_and_sub_driver_without_inequality_constraints(snapshot) -> None:
    """Check that the sub-driver must handle the constraints of the encoding."""
    problem = create_encoded_problem()
    settings = EncodedPenaltyOptimizationForTest_Settings(
        sub_algorithm_settings=L_BFGS_B_Settings()
    )
    assert_run_refused(EncodedPenaltyOptimizationForTest(), problem, settings, snapshot)


@pytest.mark.parametrize(
    ("with_jacobian", "pickled"),
    [(False, False), (True, False), (False, True)],
    ids=["without_jacobian", "with_jacobian", "pickled"],
)
def test_decoded_function_value(with_jacobian, pickled) -> None:
    """Check the value of a function executed at the decoding of an encoded value.

    Such a function can be sent to other processes.
    """
    function = ArrayFunction(
        compute_encoded_objective,
        "f",
        jac=compute_encoded_objective_jacobian if with_jacobian else None,
    )
    decoding = LinearFunction(
        decoding_matrix, "decoding", value_at_zero=decoding_offset
    )
    decoded_function = _DecodedFunction(function, decoding)
    if pickled:
        decoded_function = pickle.loads(pickle.dumps(decoded_function))

    value = array([1.0, 0.5, 0.0])
    x = decoding_matrix @ value + decoding_offset
    assert decoded_function.name == "f"
    assert_allclose(decoded_function.evaluate(value), compute_encoded_objective(x))
    assert decoded_function.has_jac is with_jacobian


@pytest.mark.parametrize("sparse", [False, True])
def test_decoded_function_jacobian(sparse) -> None:
    """Check the Jacobian of a function executed at the decoding of an encoded value."""
    function = ArrayFunction(
        compute_encoded_objective, "f", jac=compute_encoded_objective_jacobian
    )
    matrix = csr_array(decoding_matrix) if sparse else decoding_matrix
    decoding = LinearFunction(matrix, "decoding", value_at_zero=decoding_offset)
    value = array([1.0, 0.5, 0.0])
    x = decoding_matrix @ value + decoding_offset
    assert_allclose(
        _DecodedFunction(function, decoding).jac(value),
        compute_encoded_objective_jacobian(x) @ decoding_matrix,
    )


def test_decoded_function_to_a_space_of_dimension_1() -> None:
    """Check a function of a space of dimension 1 executed at a decoding.

    The decoding of a linear function to a space of dimension 1 is a scalar
    and its Jacobian is 1-D.
    """
    function = ArrayFunction(
        lambda x: (x - 2.9) ** 2, "f", jac=lambda x: 2 * (x - 2.9)[None, :]
    )
    decoding = LinearFunction(array([[1.0, 2.0]]), "decoding", value_at_zero=1.0)
    decoded_function = _DecodedFunction(function, decoding)
    value = array([1.0, 0.25])
    assert_allclose(decoded_function.evaluate(value), [0.16])
    assert_allclose(decoded_function.jac(value), [[-0.8, -1.6]])


def test_encoding_and_missing_starting_value() -> None:
    """Check the starting point of a discrete variable without value.

    It is the center of the relaxed domain projected onto the declared domain,
    which is encoded,
    and whose values are reused at this encoding.
    """
    problem = create_encoded_problem(with_starting_value=False)
    objective = problem.objective
    result = EncodedPenaltyOptimizationForTest().execute(
        problem, settings=EncodedPenaltyOptimizationForTest_Settings(max_iter=10)
    )
    assert_allclose(result.x_opt, [2.0, 1.0], atol=1e-6)
    assert_array_equal(problem.database.get_x_vect(1), [2.0, 0.0])
    assert objective.calls[2.0, 0.0] == 1


class NoJacobianDecodingPenaltyOptimizationForTest(EncodedPenaltyOptimizationForTest):
    """A penalty driver iterating on an encoding whose decoding has no Jacobian."""

    def _create_encoding(self, problem):
        encoding, decoding = super()._create_encoding(problem)
        return encoding, ArrayFunction(decoding.func, "decoding")


def test_encoding_and_decoding_without_jacobian(snapshot) -> None:
    """Check that the decoding must have a Jacobian."""
    problem = create_encoded_problem()
    assert_run_refused(
        NoJacobianDecodingPenaltyOptimizationForTest(),
        problem,
        EncodedPenaltyOptimizationForTest_Settings(),
        snapshot,
    )


class ProblemPenaltyOptimizationForTest(EncodedPenaltyOptimizationForTest):
    """A penalty driver iterating on an encoding with a penalty of the problem."""

    def _create_variable_penalties(self, problem):
        return {"d": [problem.observables.get_from_name("g", get_original=True)]}


def test_encoding_and_penalty_of_the_problem(snapshot) -> None:
    """Check that a penalty cannot be a function of the problem with an encoding.

    Such a function takes a value of the problem, not of the encoded space.
    """
    problem = create_encoded_problem()
    add_penalty(problem, "g", lambda x: x[:1] ** 2, None)
    assert_run_refused(
        ProblemPenaltyOptimizationForTest(),
        problem,
        EncodedPenaltyOptimizationForTest_Settings(),
        snapshot,
    )


def test_sub_driver_checked_with_its_settings(monkeypatch, snapshot) -> None:
    """Check that the sub-driver is checked with the description its settings give.

    A sub-driver may handle fewer constraints according to its settings,
    e.g. to its local method.
    """
    description = ScipyOpt.ALGORITHM_INFOS["SLSQP"]
    # The sub-driver handles no inequality constraint with this maximum number of
    # iterations.
    monkeypatch.setattr(
        ScipyOpt,
        "_get_algorithm_description_to_check",
        lambda self: replace(
            description, handle_inequality_constraints=self._settings.max_iter != 7
        ),
    )
    problem = create_encoded_problem()
    assert_run_refused(
        EncodedPenaltyOptimizationForTest(),
        problem,
        EncodedPenaltyOptimizationForTest_Settings(
            sub_algorithm_settings=SLSQP_Settings(max_iter=7)
        ),
        snapshot,
    )
