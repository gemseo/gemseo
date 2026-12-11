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
# Copyright 2023 Capgemini Engineering
# Contributors:
#    INITIAL AUTHORS - initial API and implementation and/or initial
#                        documentation
#        :author: Francois Gallard, Charlie Vanaret
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
"""An array function.

In this module,
*array function* is shortened to *function* for readability.
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable
from collections.abc import Sized
from enum import StrEnum
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar
from typing import Final

from numpy import ndarray

from gemseo.core.function._operation import _AdditionFunctionMaker
from gemseo.core.function._operation import _MultiplicationFunctionMaker
from gemseo.core.function._operation import _OperationFunctionMaker
from gemseo.core.function.not_implementable_callable import NotImplementedCallable
from gemseo.core.function.set_pt_from_database import SetPtFromDatabase
from gemseo.util.derivative.approximation_mode import ApproximationMode
from gemseo.util.metaclass import GoogleDocstringInheritanceMeta
from gemseo.util.string import pretty_str
from gemseo.util.string import repr_variable
from gemseo.util.typing import NumberArray

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Sequence

    from gemseo.core.problem.database import Database
    from gemseo.space.design import DesignSpace

logger = logging.getLogger(__name__)

OutputType = NumberArray | complex
"""The type of value returned by an output function."""

WrappedFunctionType = Callable[[NumberArray], OutputType]
"""The type of output function that can be wrapped."""

WrappedJacobianType = Callable[[NumberArray], NumberArray]
"""The type of Jacobian function that can be wrapped."""


class ConstraintType(StrEnum):
    """The type of constraint."""

    EQ = "eq"
    """The type of function for equality constraints."""

    INEQ = "ineq"
    """The type of function for inequality constraints."""


class ArrayFunction(metaclass=GoogleDocstringInheritanceMeta):
    """An array function.

    This is the key class
    to define the objective function, the constraints and the observables of an
    [OptimizationProblem][gemseo.optimization.problem.OptimizationProblem].

    An `ArrayFunction` wraps an output function which takes an array as argument
    and returns an array,
    e.g. `func = ArrayFunction(lambda x: 2*x, name="my_function")`.

    The following information can also be provided at initialization:

    - the type of the function,
      e.g. `f_type="obj"` if the function will be used as an objective
      (see
      [FunctionType][gemseo.core.function.array_function.ArrayFunction.FunctionType]),
    - the function computing the Jacobian matrix,
      e.g. `jac=lambda x: array([2.])`,
    - the literal expression to be used for the string representation of the object,
      e.g. `expr="2*x"`,
    - the names of the inputs and outputs of the function,
      e.g. `input_names=["x"]` and `output_names=["y"]`.

    After the initialization,
    all of these arguments can be overloaded with setters,
    e.g.
    [input_names][gemseo.core.function.array_function.ArrayFunction.input_names].

    The wrapped output and Jacobian functions
    can be accessed with the properties
    [func][gemseo.core.function.array_function.ArrayFunction.func]
    and
    [jac][gemseo.core.function.array_function.ArrayFunction.jac].

    An `ArrayFunction` is callable:
    `output = func(array([3.])) # expected: array([6.])`.

    Elementary operations can be performed with `ArrayFunction` instances:
    addition (`func = func1 + func2` or `func = func1 + offset`),
    subtraction (`func = func1 - func2` or `func = func1 - offset`),
    multiplication (`func = func1 * func2` or `func = func1 * factor`)
    and opposite  (`func = -func1`).
    It is also possible to build an `ArrayFunction`
    as a concatenation of`ArrayFunction` objects:
    `func = ArrayFunction.concatenate([func1, func2, func3], "my_func_123"`).

    Moreover,
    an `ArrayFunction` can be approximated
    with either a first-order or second-order Taylor polynomial at a given input vector,
    using respectively the function
    [compute_linear_approximation()][gemseo.core.function.taylor_polynomial.compute_linear_approximation]
    and
    [compute_quadratic_approximation()][gemseo.core.function.taylor_polynomial.compute_quadratic_approximation];
    such an approximation is also an `ArrayFunction`.

    Lastly, the user can check the Jacobian function by means of approximation methods
    (see
    [FunctionJacobianChecker][gemseo.util.derivative.check.function.FunctionJacobianChecker]).

    Note:
       The callable can be set to `None` (default)
       when the user does not want to use a callable
       but a database to browse for the output vector corresponding to an input vector
       (see
       [set_pt_from_database()][gemseo.core.function.array_function.ArrayFunction.set_pt_from_database]).

    Warning:
       For the literal expression,
       do not use `"f(x) = 2*x"` nor `"f = 2*x"` but `"2*x"`.
       The other elements will be added automatically
       in the string representation of the function
       based on the name of the function and the names of its inputs.
    """

    class FunctionType(StrEnum):
        """All function types, merging objective/observable types and constraints.

        Each member aliases the corresponding sub-enum member so values stay in sync.
        """

        OBJ = "obj"
        """The type of function for objective."""

        OBS = "obs"
        """The type of function for observable."""

        NONE = ""
        """The type of function is not set."""

        EQ = ConstraintType.EQ
        """The type of function for equality constraints."""

        INEQ = ConstraintType.INEQ
        """The type of function for inequality constraints."""

    ConstraintType = ConstraintType
    """Enumeration of constraint types."""

    ApproximationMode = ApproximationMode
    """Enumeration of approximation derivation modes."""

    dict_repr_attr: ClassVar[list[str]] = [
        "name",
        "f_type",
        "expr",
        "input_names",
        "dim",
        "special_repr",
        "output_names",
    ]
    """The names of the attributes to be serialized."""

    default_base_input_name: ClassVar[str] = "x"
    """The default base name for the inputs."""

    coeff_format_1d: ClassVar[str] = "{:.2e}"
    """The format to be applied to a number when represented in a vector."""
    # ensure that coefficients strings have same length

    coeff_format_nd: ClassVar[str] = "{: .2e}"
    """The format to be applied to a number when represented in a matrix."""
    # ensure that coefficients strings have same length

    # N.B. the space character ensures same length whatever the sign of the coefficient

    expr: str
    """The expression of the function, e.g. `"2*x"`."""

    __f_type: FunctionType
    """The function type."""

    force_real: bool
    """Whether to cast the results to real value."""

    has_default_name: bool
    """Whether the name has been set with a default value."""

    name: str
    """The name of the function."""

    original: ArrayFunction
    """The function before preprocessing, through any depth of wrapping a problem
    installs on its own functions.

    This function itself when it has not been preprocessed.

    Algebraic operations,
    such as the offset and the negation applied to a constraint,
    are **not** traversed:
    they define what the function is,
    so the original of an offset constraint is that offset constraint.

    Nor is a wrapper installed by a *different* problem, e.g. a sub-problem
    built on the functions of another one: `original` stops there instead of
    reaching past it, so that a sub-algorithm rebuilding a problem from
    `original` keeps that wrapper, and the evaluations it makes still reach
    the database of the problem that installed it.
    """  # noqa: E501

    special_repr: str
    """The string representation of the function overloading its default string ones."""  # noqa: E501

    dim: int
    """The dimension of the output space of the function."""

    _func: WrappedFunctionType
    """The output function to be evaluated from a given input vector."""

    _operands: tuple[ArrayFunction, ...] | None = None
    """The functions this one is built from.

    `None` when the structure of the function is unknown:
    a walk through the functions cannot see inside it.
    An empty tuple for a leaf, i.e. a function that is not built from other functions.
    Otherwise,
    the functions an algebraic operation is applied to,
    e.g. `(f,)` for `-f` and `(f, g)` for `f + g`,
    a number operand not being a function.

    A function can also read the input vector itself,
    in addition to evaluating its operands.
    E.g. a
    [ConsistencyConstraint][gemseo.core.function.consistency_constraint.ConsistencyConstraint]
    reads its target couplings in the vector
    and is at the same time a node
    whose operand is its coupling function.
    A consumer that needs everything the functions read
    must therefore look at the nodes of the tree, not only at its leaves.

    Replacing the callable of a function once built,
    through the setter of `func`,
    sets `_operands` to `None`
    as the function no longer computes what its operands say.
    """

    _jac: WrappedJacobianType
    """The Jacobian function to be evaluated from a given input vector."""

    _input_names: list[str]
    """The names of the inputs of the function."""

    _output_names: list[str]
    """The names of the outputs of the function."""

    __original_name: str
    """The original name of the function.

    By default, it is the same as `name`.
    When the value of `name` changes,
    `original_name` stores its former value.
    """

    __input_name_pattern: Final[str] = "x"
    """The pattern to define a variable name, as `"x[1]"`."""

    def __init__(
        self,
        func: WrappedFunctionType | None,
        name: str = "",
        f_type: FunctionType = FunctionType.NONE,
        jac: WrappedJacobianType | None = None,
        expr: str = "",
        input_names: Iterable[str] = (),
        dim: int = 0,
        output_names: Iterable[str] = (),
        force_real: bool = False,
        special_repr: str = "",
        original_name: str = "",
        with_normalized_inputs: bool = False,
    ) -> None:
        """
        Args:
            func: The output function to be actually called, if any.
            name: The name of the function.
                If empty, use the name of the output function `func`.
                Specifying the `name` argument is recommended when using
                `lambda` functions. By definition they are anonymous and
                they have the same name, namely `"<lambda>"`.
            f_type: The type of the function.
            jac: The Jacobian function to be actually called, if any.
            expr: The expression of the function, e.g. `"2*x"`, if any.
            input_names: The names of the inputs of the function.
                If empty, the inputs of the function will have no names.
            dim: The dimension of the output space of the function.
                If 0, the dimension of the output space of the function
                will be deduced from the evaluation of the function.
            output_names: The names of the outputs of the function.
                If empty, the outputs of the function will have no names.
            force_real: Whether to cast the output values to real.
            special_repr: The string representation of the function.
                If empty, use
                [default_repr][gemseo.core.function.array_function.ArrayFunction.default_repr].
            original_name: The original name of the function.
                If empty, use the same name than the `name` input.
            with_normalized_inputs: Whether the function expects
                normalized inputs.
        """  # noqa: D205, D212, D415
        if not name:
            if (
                inspect.ismethod(func)
                or inspect.isfunction(func)
                or inspect.isbuiltin(func)
            ):
                name = func.__name__
            else:
                name = func.__class__.__name__

        self.__original_name = original_name or name
        self.name = name
        self.func = func
        self.jac = jac
        self.__f_type = self.FunctionType.NONE
        self.f_type = f_type
        self.expr = expr
        self.input_names = input_names
        self.dim = dim
        self._output_names = list(output_names)
        self.force_real = force_real
        self.special_repr = special_repr or ""
        self.has_default_name = bool(self.name)
        self.__expects_normalized_inputs = with_normalized_inputs
        self.original = self

    @property
    def original_name(self) -> str:
        """The original name of the function."""
        return self.__original_name

    @property
    def f_type(self) -> FunctionType:
        """The function type."""
        return self.__f_type

    @f_type.setter
    def f_type(self, f_type: FunctionType | str) -> None:
        self.__f_type = self.FunctionType(f_type)

    @property
    def func(self) -> WrappedFunctionType:
        """The wrapped output function."""
        return self._func

    @func.setter
    def func(self, f_pointer: WrappedFunctionType | None) -> None:
        if hasattr(self, "_func"):
            # The callable of a built function is replaced:
            # it no longer computes what its operands (if any) say.
            self._operands = None

        if f_pointer is None:
            self._func = NotImplementedCallable(self.name, "value")
        else:
            self._func = f_pointer

    def evaluate(self, x_vect: NumberArray) -> OutputType:
        """Evaluate the function.

        When the output dimension
        [dim][gemseo.core.function.array_function.ArrayFunction.dim] is not defined,
        it is inferred on the first evaluation.

        Args:
            x_vect: The input value of the function.

        Returns:
            Either the raw output value
            or its real part when
            [force_real][gemseo.core.function.array_function.ArrayFunction.force_real]
            is `True`.
        """
        output_value = self._func(x_vect)

        if self.force_real:
            output_value = output_value.real

        if not self.dim:
            self.dim = output_value.size if isinstance(output_value, ndarray) else 1

        return output_value

    @property
    def jac(self) -> WrappedJacobianType:
        """The wrapped Jacobian function."""
        return self._jac

    @jac.setter
    def jac(self, jac: WrappedJacobianType | None) -> None:
        if jac is None:
            self._jac = NotImplementedCallable(self.name, "Jacobian")
        else:
            self._jac = jac

    @property
    def input_names(self) -> list[str]:
        """The names of the inputs of the function.

        Use a copy of the original names.
        """
        return self._input_names

    @input_names.setter
    def input_names(self, input_names: Iterable[str]) -> None:
        self._input_names = list(input_names)

    @property
    def output_names(self) -> list[str]:
        """The names of the outputs of the function.

        Use a copy of the original names.
        """
        return self._output_names

    @output_names.setter
    def output_names(self, output_names: Iterable[str]) -> None:
        self._output_names = list(output_names)

    def is_constraint(self) -> bool:
        """Check if the function is a constraint.

        The constraint type is either `"eq"` or "`ineq"`.

        Returns:
            Whether the function is a constraint.
        """
        return self.f_type.name in self.ConstraintType.__members__

    def __repr__(self) -> str:
        return self.special_repr or self.default_repr

    @property
    def default_repr(self) -> str:
        """The default string representation of the function."""
        input_names = pretty_str(self.input_names, sort=False, use_and=False)
        if self.is_constraint():
            if self.expr:
                left = self.expr
            else:
                name = "#".join(self.output_names) or self.name
                left = f"{name}({input_names})" if self.input_names else f"{name}"

            sign = "=" if self.f_type == self.ConstraintType.EQ else "<="
            return f"{left} {sign} 0.0"

        strings = [f"{self.name}({input_names})"] if self.input_names else [self.name]

        if not self.expr or strings[-1] == self.expr:
            return "".join(strings)

        strings.append(" = ")
        prefix = ""
        for index, line in enumerate(self.expr.split("\n")):
            strings.append(f"{prefix}{line}\n")
            if index == 0:
                prefix = " " * (sum(len(string) for string in strings) + 3)

        strings[-1] = strings[-1][:-1]
        return "".join(strings)

    @property
    def has_jac(self) -> bool:
        """Whether the function has an implemented Jacobian function."""
        return self.jac is not None and not isinstance(
            self._jac, NotImplementedCallable
        )

    def __add__(self, other: ArrayFunction | complex) -> ArrayFunction:
        """Operator defining the sum of the function and another one.

        This operator supports automatic differentiation
        if both functions have an implemented Jacobian function.

        Args:
            other: The other function.

        Returns:
            The sum of the function and the other one.
        """
        return _AdditionFunctionMaker(ArrayFunction, self, other).function

    def __sub__(self, other: ArrayFunction | complex) -> ArrayFunction:
        """Operator defining the difference of the function and another one.

        This operator supports automatic differentiation
        if both functions have an implemented Jacobian function.

        Args:
            other: The other function.

        Returns:
            The difference of the function and the other one.
        """
        return _AdditionFunctionMaker(ArrayFunction, self, other, inverse=True).function

    def _min_pt(self, x_vect: NumberArray) -> NumberArray:
        """Evaluate the function and return its opposite value.

        Args:
            x_vect: The value of the inputs of the function.

        Returns:
            The opposite of the value of the outputs of the function.
        """
        return -self.evaluate(x_vect)

    def _min_jac(self, x_vect: NumberArray) -> NumberArray:
        """Evaluate the Jacobian function and return its opposite value.

        Args:
            x_vect: The value of the inputs of the Jacobian function.

        Returns:
            The opposite of the value of the Jacobian function.
        """
        return -self.jac(x_vect)

    def __neg__(self) -> ArrayFunction:
        """Operator defining the opposite of the function.

        This operator supports automatic differentiation
        if the function has an implemented Jacobian function.

        Returns:
            The opposite of the function.
        """
        jac = self._min_jac if self.has_jac else None

        name = f"-{self.name}"
        if self.expr:
            expr = f"-({self.expr})"
        elif self.input_names:
            input_names = pretty_str(self.input_names, sort=False, use_and=False)
            expr = f"{name}({input_names})"
        else:
            expr = name

        function = ArrayFunction(
            self._min_pt,
            name=name,
            jac=jac,
            input_names=self.input_names,
            f_type=self.f_type,
            dim=self.dim,
            output_names=self.output_names,
            expr=expr,
            original_name=self.original_name,
            special_repr=f"-({self.special_repr})" if self.special_repr else "",
        )
        function._operands = (self,)
        return function

    def __truediv__(self, other: ArrayFunction | OutputType) -> ArrayFunction:
        """Define the division operation for ArrayFunction.

        This operation supports automatic differentiation
        if the different functions have an implemented Jacobian function.

        Args:
            other: The function or number to divide by.

        Returns:
            An function dividing an function
            by another function or a number.
        """
        return _MultiplicationFunctionMaker(
            ArrayFunction, self, other, inverse=True
        ).function

    def __mul__(self, other: ArrayFunction | OutputType) -> ArrayFunction:
        """Define the multiplication operation for functions.

        This operation supports automatic differentiation
        if the different functions have an implemented Jacobian function.

        Args:
            other: The function or number to multiply by.

        Returns:
            A function multiplying an function
            by another function or a number.
        """
        return _MultiplicationFunctionMaker(ArrayFunction, self, other).function

    def offset(self, value: OutputType) -> ArrayFunction:
        """Add an offset value to the function.

        Args:
            value: The offset value.

        Returns:
            The offsetted function.
        """
        operator = "+"
        if isinstance(value, Sized):
            second_operand = "offset"
        elif value >= 0:
            second_operand = value
        else:
            operator = "-"
            second_operand = -value

        function = self + value
        input_names = pretty_str(self.input_names, sort=False, use_and=False)
        name = f"{self.name}({input_names})"
        function.name = _OperationFunctionMaker.get_string_representation(
            self.name, operator, second_operand, True
        )
        function.expr = _OperationFunctionMaker.get_string_representation(
            self.expr or name, operator, second_operand
        )
        function.special_repr = _OperationFunctionMaker.get_string_representation(
            self.special_repr or name, operator, second_operand
        )
        return function

    def to_dict(self) -> dict[str, str | int | list[str]]:
        """Create a dictionary representation of the function.

        This is used for serialization.
        The pointers to the output and Jacobian functions are removed.

        Returns:
            Some attributes of the function indexed by their names.
            See
            [dict_repr_attr][gemseo.core.function.array_function.ArrayFunction.dict_repr_attr].
        """
        repr_dict = {}
        for attr_name in self.dict_repr_attr:
            attr = getattr(self, attr_name)
            if attr is not None:
                repr_dict[attr_name] = attr
        return repr_dict

    @staticmethod
    def init_from_dict_repr(**attributes: Any) -> ArrayFunction:
        """Initialize an function.

        This is typically used for deserialization.

        Args:
            **attributes: The values of the serializable attributes
                listed in
                [dict_repr_attr][gemseo.core.function.array_function.ArrayFunction.dict_repr_attr].

        Returns:
            An function initialized from the provided data.

        Raises:
            ValueError: If the name of an argument is not in
                [dict_repr_attr][gemseo.core.function.array_function.ArrayFunction.dict_repr_attr].
        """
        serializable_attributes = ArrayFunction.dict_repr_attr
        args = attributes.pop("args", None)
        if args is not None:
            attributes["input_names"] = args
        for attribute in attributes:
            if attribute not in serializable_attributes:
                msg = (
                    f"Cannot initialize ArrayFunction attribute: {attribute}, "
                    f"allowed ones are: {pretty_str(serializable_attributes)}."
                )
                raise ValueError(msg)
        return ArrayFunction(func=None, **attributes)

    def set_pt_from_database(
        self,
        database: Database,
        design_space: DesignSpace,
        normalize: bool = False,
        jac: bool = True,
        x_tolerance: float = 1e-10,
    ) -> None:
        """Set the output and Jacobian functions from a database.

        For a given input vector,
        the method [func()][gemseo.core.function.array_function.ArrayFunction.func]
        will return either the output vector stored in the database
        if the input vector is present or `None`.
        The same for the method
        [jac][gemseo.core.function.array_function.ArrayFunction.jac].

        Args:
            database: The database to read.
            design_space: The design space used for normalization.
            normalize: If `True`,
                the values of the inputs are denormalized before call.
            jac: If `True`, a Jacobian pointer is also generated.
            x_tolerance: The tolerance on the distance between inputs.
        """
        SetPtFromDatabase(database, design_space, self, normalize, jac, x_tolerance)

    @classmethod
    def generate_input_names(
        cls, input_dim: int, input_names: Sequence[str] = ()
    ) -> Sequence[str]:
        """Generate the names of the inputs of the function.

        Args:
            input_dim: The dimension of the input space of the function.
            input_names: The initial names of the inputs of the function.
                If the number of names matches the dimension of the input space,
                use these names as is.
                Otherwise,
                if there is only one name,
                e.g. `["var"]`,
                and if the dimension of the input space is equal to 3,
                use this name as a base name
                and generate the names of the inputs,
                e.g. `["var[0]", "var[1]", "var[2]"]`.
                If empty,
                use `"x"` as a base name and generate the names of the inputs,
                i.e. `["x[0]", "x[1]", "x[2]"]`.

        Returns:
            The names of the inputs of the function.
        """
        n_input_names = len(input_names)
        if n_input_names == input_dim:
            return input_names

        name = input_names[0] if n_input_names == 1 else cls.__input_name_pattern
        return [repr_variable(name, i, input_dim) for i in range(input_dim)]

    @property
    def expects_normalized_inputs(self) -> bool:
        """Whether the function expects normalized inputs."""
        return self.__expects_normalized_inputs

    @expects_normalized_inputs.setter
    def expects_normalized_inputs(self, value: bool) -> None:
        self.__expects_normalized_inputs = value

    def get_indexed_name(self, index: int) -> str:
        """Return the name of function component.

        Args:
            index: The index of the function component.

        Returns:
            The name of the function component.
        """
        return repr_variable(self.name, index, self.dim)
