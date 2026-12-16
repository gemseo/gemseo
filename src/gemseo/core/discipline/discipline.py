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
"""The discipline class."""

from __future__ import annotations

from collections import defaultdict
from copy import copy
from enum import StrEnum
from typing import TYPE_CHECKING
from typing import ClassVar

from numpy import empty
from numpy import zeros
from scipy.sparse import csr_array

from gemseo.core.discipline.base_discipline import BaseDiscipline
from gemseo.core.discipline.data_processor import NameMapping
from gemseo.core.discipline.discipline_data import DisciplineData
from gemseo.core.discipline.execution_statistics import ExecutionStatistics
from gemseo.core.discipline.execution_status import ExecutionStatus
from gemseo.util.constant import epsilon
from gemseo.util.constant import read_only_empty_dict
from gemseo.util.derivative.approximation_mode import ApproximationMode
from gemseo.util.derivative.approximation_mode import HybridApproximationMode
from gemseo.util.derivative.derivatives_approx import DisciplineJacApprox

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Mapping

    from numpy import ndarray

    from gemseo.core.cache.cache_entry import CacheEntry
    from gemseo.core.grammar.base import BaseGrammar
    from gemseo.util.typing import JacobianData
    from gemseo.util.typing import StrKeyMapping


def _default_dict_factory() -> dict:
    """Instantiate a `defaultdict(None)` object.

    Returns:
        A `defaultdict(None)` object.
    """
    return defaultdict(None)


def _rename(names: Iterable[str], mapping: Mapping[str, str]) -> list[str]:
    """Rename names.

    Args:
        names: The names to be renamed.
        mapping: The mapping from the current names to the new ones;
            a name missing from it is unchanged.

    Returns:
        The new names.
    """
    get_name = mapping.get
    return [get_name(name, name) for name in names]


class Discipline(BaseDiscipline):
    """The base class for disciplines.

    The [execute()][gemseo.core.discipline.discipline.Discipline.execute]
    method is used to do compute output data from input data.
    The [linearize()][gemseo.core.discipline.discipline.Discipline.linearize]
    method can be used to compute the Jacobian of the differentiable outputs
    with respect to differentiated inputs.
    The [jac][gemseo.core.discipline.discipline.Discipline.jac] attribute
    stores this Jacobian.
    This method can evaluate the true derivatives (default)
    if the `_compute_jacobian()` method is implemented
    or approximated the derivatives,
    depending on the
    [linearization_mode][gemseo.core.discipline.discipline.Discipline.linearization_mode]
    (one of
    [LinearizationMode][gemseo.core.discipline.discipline.Discipline.LinearizationMode]).
    """

    class InitJacobianType(StrEnum):
        """The way to initialize the Jacobian matrices."""

        EMPTY = "empty"
        """Initialized as empty NumPy arrays."""

        DENSE = "dense"
        """Initialized as NumPy arrays filled with zeros."""

        SPARSE = "sparse"
        """Initialized as SciPy CSR arrays filled with zeros."""

    class LinearizationMode(StrEnum):
        """All linearization modes available for disciplines.

        Either compute the analytical Jacobian (`AUTO`) or approximate it; the
        approximation members alias the corresponding `ApproximationMode` and
        `HybridApproximationMode` members so values stay in sync.
        """

        AUTO = "auto"
        """Compute the analytical Jacobian of the discipline."""

        COMPLEX_STEP = ApproximationMode.COMPLEX_STEP
        """Complex-step method: perturb each variable with a small imaginary number."""

        FINITE_DIFFERENCES = ApproximationMode.FINITE_DIFFERENCES
        """Finite differences: perturb each variable with a small real number."""

        CENTERED_DIFFERENCES = ApproximationMode.CENTERED_DIFFERENCES
        """Centered finite differences: two-sided perturbation with a small step."""

        HYBRID_COMPLEX_STEP = HybridApproximationMode.HYBRID_COMPLEX_STEP
        """Complex-step applied only to Jacobian blocks unavailable analytically."""

        HYBRID_FINITE_DIFFERENCES = HybridApproximationMode.HYBRID_FINITE_DIFFERENCES
        """Finite differences applied only to unavailable analytical Jacobian blocks."""

        HYBRID_CENTERED_DIFFERENCES = (
            HybridApproximationMode.HYBRID_CENTERED_DIFFERENCES
        )
        """Centered differences applied only to unavailable analytical blocks."""

    ApproximationMode = ApproximationMode
    """Enumeration of approximation modes."""

    HybridApproximationMode = HybridApproximationMode
    """Enumeration of hybrid (semi-analytical) approximation modes."""

    _linearize_on_last_state: ClassVar[bool] = False
    """Whether to update the local data from the input data before linearizing."""

    jac: JacobianData
    """The Jacobian matrices of the outputs.

    The structure is `{output_name: {input_name: jacobian_matrix}}`.
    """

    _differentiated_input_names: list[str]
    """The names of the inputs to differentiate the outputs."""

    _differentiated_output_names: list[str]
    """The names of the outputs to differentiate."""

    _jac_approx: DisciplineJacApprox | None
    """The jacobian approximator."""

    _linearization_mode: LinearizationMode
    """The linearization mode."""

    __input_names: Iterable[str]
    """The input names used for handling execution status and statistics."""

    __output_names: Iterable[str]
    """The output names used for handling execution status and statistics."""

    __hybrid_to_base_approximation_mode: ClassVar[
        Mapping[HybridApproximationMode, ApproximationMode]
    ] = {
        hybrid_mode: ApproximationMode(hybrid_mode.removeprefix("hybrid_"))
        for hybrid_mode in HybridApproximationMode
    }
    """The base approximation mode underlying each hybrid approximation mode."""

    __approximation_modes: ClassVar[frozenset[str]] = frozenset(
        ApproximationMode
    ) | frozenset(HybridApproximationMode)
    """The linearization modes involving approximation methods."""

    def __init__(  # noqa: D107
        self,
        name: str = "",
    ) -> None:
        super().__init__(name)
        self._differentiated_input_names = []
        self._differentiated_output_names = []
        self._jac_approx = None
        self._linearization_mode = self.LinearizationMode.AUTO
        self.jac = {}
        self.__input_names = ()
        self.__output_names = ()

    @property
    def linearization_mode(self) -> LinearizationMode:
        """The differentiation mode."""
        return self._linearization_mode

    @linearization_mode.setter
    def linearization_mode(self, linearization_mode: LinearizationMode) -> None:
        self._linearization_mode = linearization_mode

        if (
            linearization_mode in self.__approximation_modes
            and self._jac_approx is None
        ):
            self.set_jacobian_approximation(
                HybridApproximationMode(linearization_mode)
                if linearization_mode in set(HybridApproximationMode)
                else ApproximationMode(linearization_mode)
            )

    def linearize(
        self,
        input_data: StrKeyMapping = read_only_empty_dict,
        compute_all_jacobians: bool = False,
        execute: bool = True,
    ) -> JacobianData:
        """Compute the Jacobians of some outputs with respect to some inputs.

        Args:
            input_data: The input data.
                If empty, use the
                [default_input_data][gemseo.core.discipline.discipline.Discipline.default_input_data].
            compute_all_jacobians: Whether to compute the Jacobians of
                all the outputs with respect to all the inputs.
                Otherwise,
                set the output variables to differentiate
                with
                [add_differentiated_outputs()][gemseo.core.discipline.discipline.Discipline.add_differentiated_outputs]
                and the input variables with respect to which to differentiate them
                with
                [add_differentiated_inputs()][gemseo.core.discipline.discipline.Discipline.add_differentiated_inputs].
            execute: Whether to start by executing the discipline
                to ensure that the discipline was executed
                with the right input data;
                it can be almost free if the corresponding output data
                have been stored in the
                [cache][gemseo.core.discipline.discipline.Discipline.cache].

        Returns:
            The Jacobian matrices
            in the dictionary form `{output_name: {input_name: jacobian_matrix}}`
            where `jacobian_matrix[i, j]` is
            the partial derivative of `output_name[i]` wrt `input_name[j]`.

        Raises:
            ValueError: When either the inputs
                for which to differentiate the outputs
                or the outputs to differentiate are missing.
        """
        input_data = self.io.prepare_input_data(input_data)

        input_names, output_names = self._get_differentiated_io(compute_all_jacobians)

        if self.cache is not None and not (input_names and output_names):
            self.jac = self.cache[input_data].jacobian
            return self.jac

        if execute:
            self.execute(input_data)

        if not self._linearize_on_last_state:
            # The data shall be reset to their original values
            # in case an input is also an output,
            # if we don't want to keep the computed state (as in MDAs).
            self.io.input_data.update(input_data)

        # TODO: that should be before the previous bloc,
        # but a test_parallel_chain_combinatorial_thread fails,
        # copy above bloc into ParallelDisciplineChain linearization?
        if self._has_jacobian and self.jac:
            # For cases when linearization is called twice with different I/O
            # while cache_was_loaded=True,
            # the check_jacobian_shape raises a KeyError.
            try:
                self._check_jacobian_shape(input_names, output_names)
            except KeyError:
                # In this case, another computation of Jacobian is triggered.
                pass
            else:
                return self.jac

        self.__input_names = input_names
        self.__output_names = output_names
        if ExecutionStatus.is_enabled or ExecutionStatistics.is_enabled:
            self._call_monitored(
                self.__compute_jacobian,
                self.execution_status.Status.LINEARIZING,
                self.execution_statistics.record_linearization,
            )
        else:
            self.__compute_jacobian()

        if not compute_all_jacobians:
            for output_name in tuple(self.jac.keys()):
                if output_name not in output_names:
                    del self.jac[output_name]
                else:
                    jac = self.jac[output_name]
                    for input_name in list(jac.keys()):
                        if input_name not in input_names:
                            del jac[input_name]

        # The check of the jacobian shape is required only when some of its
        # components are requested.
        if input_names and output_names:
            self._check_jacobian_shape(input_names, output_names)

        if self.cache is not None:
            self.cache.cache_jacobian(input_data, self.jac)

        return self.jac

    def __compute_jacobian(self):
        """Callable used for handling execution status and statistics."""
        if self._linearization_mode in self.__approximation_modes:
            if self._linearization_mode in set(HybridApproximationMode):
                self._compose_hybrid_jacobian(self.__output_names, self.__input_names)
            else:
                self.jac = self._jac_approx.compute_approx_jac(
                    self.__output_names, self.__input_names
                )
        else:
            self._compute_jacobian_with_namespaces(
                self.__input_names, self.__output_names
            )

    def set_jacobian_approximation(
        self,
        jac_approx_type: ApproximationMode | HybridApproximationMode = (
            ApproximationMode.FINITE_DIFFERENCES
        ),
        jax_approx_step: float = 1e-7,
        jac_approx_n_processes: int = 1,
        jac_approx_use_threading: bool = False,
        jac_approx_wait_time: float = 0,
    ) -> None:
        """Set the Jacobian approximation method.

        Sets the linearization mode to approx_method,
        sets the parameters of the approximation for further use
        when calling
        [linearize()][gemseo.core.discipline.discipline.Discipline.linearize].

        Args:
            jac_approx_type: The approximation method,
                either an
                [ApproximationMode][gemseo.util.derivative.approximation_mode.ApproximationMode]
                or a
                [HybridApproximationMode][gemseo.util.derivative.approximation_mode.HybridApproximationMode].
            jax_approx_step: The differentiation step.
            jac_approx_n_processes: The maximum simultaneous number of threads,
                if `jac_approx_use_threading` is True, or processes otherwise,
                used to parallelize the execution.
            jac_approx_use_threading: Whether to use threads instead of processes
                to parallelize the execution;
                multiprocessing will copy (serialize) all the disciplines,
                while threading will share all the memory
                This is important to note
                if you want to execute the same discipline multiple times,
                you shall use multiprocessing.
            jac_approx_wait_time: The time waited between two forks
                of the process / thread.
        """
        if jac_approx_type in set(HybridApproximationMode):
            approximation_method = self.__hybrid_to_base_approximation_mode[
                HybridApproximationMode(jac_approx_type)
            ]
        else:
            approximation_method = ApproximationMode(jac_approx_type)

        self._jac_approx = DisciplineJacApprox(
            # TODO: pass the bare minimum instead of self.
            self,
            approx_method=approximation_method,
            step=jax_approx_step,
            parallel=jac_approx_n_processes > 1,
            n_processes=jac_approx_n_processes,
            use_threading=jac_approx_use_threading,
            wait_time_between_fork=jac_approx_wait_time,
        )

        self._linearization_mode = self.LinearizationMode(jac_approx_type)

    def set_optimal_fd_step(
        self,
        output_names: Iterable[str] = (),
        input_names: Iterable[str] = (),
        compute_all_jacobians: bool = False,
        print_errors: bool = False,
        numerical_error: float = epsilon,
    ) -> tuple[ndarray, dict[str, ndarray]]:
        """Compute the optimal finite-difference step.

        Compute the optimal step
        for a forward first order finite differences gradient approximation.
        Requires a first evaluation of the perturbed functions values.
        The optimal step is reached when the truncation error
        (cut in the Taylor development),
        and the numerical cancellation errors
        (round-off when doing f(x+step)-f(x))
        are approximately equal.

        Warning:
           This calls the discipline execution twice per input variables.

        See Also:
           https://en.wikipedia.org/wiki/Numerical_differentiation
           and
           "Numerical Algorithms and Digital Representation", Knut Morken ,
           Chapter 11, "Numerical Differentiation"

        Args:
            input_names: The inputs with respect to which the outputs are linearized.
                If empty, use the differentiated inputs defined by
                [add_differentiated_inputs()][gemseo.core.discipline.discipline.Discipline.add_differentiated_inputs].
            output_names: The outputs to be linearized.
                If empty, use the outputs defined by
                [add_differentiated_outputs()][gemseo.core.discipline.discipline.Discipline.add_differentiated_outputs].
            compute_all_jacobians: Whether to compute the Jacobians of all the output
                with respect to all the inputs.
                Otherwise,
                set the input variables
                with respect to which to differentiate the output ones
                with
                [add_differentiated_inputs()][gemseo.core.discipline.discipline.Discipline.add_differentiated_inputs]
                and set these output variables to differentiate
                with
                [add_differentiated_outputs()][gemseo.core.discipline.discipline.Discipline.add_differentiated_outputs].
            print_errors: Whether to display the estimated errors.
            numerical_error: The numerical error associated to the calculation of f.
                By default, this is the machine epsilon (appx 1e-16),
                but can be higher
                when the calculation of f requires a numerical resolution.

        Returns:
            The estimated errors of truncation and cancellation error.

        Raises:
            ValueError: When the Jacobian approximation method has not been set.
        """
        if self._jac_approx is None:
            msg = (
                "set_jacobian_approximation must be called "
                "before setting an optimal step."
            )
            raise ValueError(msg)
        diff_inputs, diff_outputs = self._get_differentiated_io(
            compute_all_jacobians=compute_all_jacobians
        )
        if not output_names or compute_all_jacobians:
            output_names = diff_outputs
        if not input_names or compute_all_jacobians:
            input_names = diff_inputs
        return self._jac_approx.auto_set_step(
            output_names, input_names, print_errors, numerical_error=numerical_error
        )

    def _check_jacobian_shape(
        self,
        input_names: Iterable[str],
        output_names: Iterable[str],
    ) -> None:
        """Check that the Jacobian is a dictionary of dictionaries of 2D NumPy arrays.

        Args:
            input_names: The input names wrt the output names are linearized.
            output_names: The output names to be linearized.

        Raises:
            ValueError:
                When the discipline was not linearized.
                When the Jacobian is not of the right shape.
            KeyError:
                When output names are missing in the Jacobian of the discipline.
                When input names are missing for an output in the Jacobian of the
                discipline.
        """
        if not self.jac:
            msg = f"The discipline {self.name} was not linearized."
            raise ValueError(msg)

        unique_output_names = set(output_names)
        unique_input_names = set(input_names)
        jac_output_names = self.jac.keys()

        if not unique_output_names.issubset(jac_output_names):
            msg = (
                f"Missing output names in Jacobian of discipline {self.name}: "
                f"{unique_output_names.difference(jac_output_names)}."
            )
            raise KeyError(msg)

        get_input_size = self.io.input_grammar.data_converter.get_value_size
        get_output_size = self.io.output_grammar.data_converter.get_value_size

        for output_name in output_names:
            jac_output = self.jac[output_name]

            if not unique_input_names.issubset(jac_output.keys()):
                msg = (
                    f"Missing input names {unique_input_names.difference(jac_output)} "
                    f"in Jacobian of discipline {self.name}, "
                    f"for output: {output_name}."
                )
                raise KeyError(msg)

            output_value = self.io.output_data.get(output_name)
            if output_value is None:
                # Unknown dimension, don't check the shape.
                continue

            output_size = get_output_size(output_name, output_value)

            for input_name in input_names:
                input_value = self.io.input_data.get(input_name)
                if input_value is None:
                    # Unknown dimension, don't check the shape.
                    continue

                input_size = get_input_size(input_name, input_value)

                if jac_output[input_name].shape != (output_size, input_size):
                    msg = (
                        f"The shape {jac_output[input_name].shape} "
                        f"of the Jacobian matrix d{output_name}/d{input_name} "
                        f"of the discipline {self.name} "
                        "does not match "
                        f"(output_size, input_size)=({output_size}, {input_size})."
                    )
                    raise ValueError(msg)

        # Discard imaginary part of Jacobian
        for output_jacobian in self.jac.values():
            for input_name, input_output_jacobian in output_jacobian.items():
                output_jacobian[input_name] = input_output_jacobian.real

    def _init_jacobian(
        self,
        input_names: Iterable[str] = (),
        output_names: Iterable[str] = (),
        init_type: InitJacobianType = InitJacobianType.DENSE,
        fill_missing_keys: bool = False,
    ) -> tuple[list[str], list[str]]:
        """Initialize the Jacobian dictionary `jac`.

        The names, those passed to this method, those returned and those of `jac`,
        have no namespace prefix,
        as for `_compute_jacobian()`.

        Args:
            input_names: The names of the inputs, without namespace prefix,
                with respect to which to differentiate the outputs.
                If empty, use all the inputs.
            output_names: The names of the outputs, without namespace prefix,
                to be differentiated.
                If empty, use all the outputs.
            init_type: The type used to initialize the Jacobian matrices.
            fill_missing_keys: Whether to just fill the missing items with zeros/empty
                but do not override the existing data.

        Returns:
            The names of the input variables, without namespace prefix,
            with respect to which to differentiate the output ones,
            and the names of these output variables, without namespace prefix.
        """
        init_jacobian_type = self.InitJacobianType
        if init_type == init_jacobian_type.EMPTY:
            default_matrix = empty
        elif init_type == init_jacobian_type.DENSE:
            default_matrix = zeros
        elif init_type == init_jacobian_type.SPARSE:
            default_matrix = csr_array
        else:
            # Cast the argument so that the enum class raise an explicit error.
            init_jacobian_type(init_type)

        io = self.io
        input_names = input_names or self._remove_namespaces_from_names(
            self._differentiated_input_names, io.input_grammar
        )
        input_name_to_size = self.__compute_name_to_size(
            input_names, io.input_grammar, io.input_data
        )

        output_names = output_names or self._remove_namespaces_from_names(
            self._differentiated_output_names, io.output_grammar
        )
        output_name_to_size = self.__compute_name_to_size(
            output_names, io.output_grammar, io.output_data
        )

        if fill_missing_keys:
            jac = self.jac
            # Only fill the missing sub jacobians
            for output_name, output_size in output_name_to_size.items():
                jac_loc = jac.setdefault(output_name, defaultdict(None))
                for input_name, input_size in input_name_to_size.items():
                    sub_jac = jac_loc.get(input_name)
                    if sub_jac is None:
                        jac_loc[input_name] = default_matrix((output_size, input_size))
        else:
            # When a key is not in the default dict, ie a function is not in
            # the Jacobian; return an empty defaultdict(None)
            jac = defaultdict(_default_dict_factory)
            if input_names:
                for output_name, output_size in output_name_to_size.items():
                    jac_loc = jac[output_name]
                    for input_name, input_size in input_name_to_size.items():
                        jac_loc[input_name] = default_matrix((output_size, input_size))
            self.jac = jac

        return input_names, output_names

    @staticmethod
    def __compute_name_to_size(
        names: Iterable[str], grammar: BaseGrammar, data: StrKeyMapping
    ) -> dict[str, int]:
        """Compute the size of the data from names that may have no namespace prefix.

        Args:
            names: The names, with or without namespace prefix.
            grammar: The grammar of the data.
            data: The data, whose names have their namespace prefixes.

        Returns:
            The sizes of the data bound to the names, keyed by the names as given.
        """
        to_namespaced = grammar.to_namespaced
        names = tuple(names)
        if not to_namespaced:
            return grammar.data_converter.compute_name_to_size(names, data)

        # A name of the grammar is kept as is,
        # even if it is also the name without prefix of namespaced variables.
        namespaced_names = [
            name if name in grammar else to_namespaced.get(name, name) for name in names
        ]
        name_to_size = grammar.data_converter.compute_name_to_size(
            namespaced_names, data
        )
        return {
            name: name_to_size[namespaced_name]
            for name, namespaced_name in zip(names, namespaced_names, strict=True)
        }

    def _get_differentiated_io(
        self,
        compute_all_jacobians: bool = False,
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Return the inputs and outputs used in the differentiation of the discipline.

        Args:
            compute_all_jacobians: Whether to compute the Jacobians of all the output
                with respect to all the inputs.
                Otherwise,
                set the input variables
                with respect to which to differentiate the output ones
                with
                [add_differentiated_inputs()][gemseo.core.discipline.discipline.Discipline.add_differentiated_inputs]
                and set these output variables to differentiate
                with
                [add_differentiated_outputs()][gemseo.core.discipline.discipline.Discipline.add_differentiated_outputs].
        """
        if compute_all_jacobians:
            return (
                tuple(self.io.input_grammar),
                tuple(self.io.output_grammar),
            )

        return tuple(self._differentiated_input_names), tuple(
            self._differentiated_output_names
        )

    def add_differentiated_inputs(
        self,
        input_names: Iterable[str] = (),
    ) -> None:
        """Add the inputs with respect to which to differentiate the outputs.

        The inputs that do not represent continuous numbers are filtered out.

        Note:
            Filtering of non-numeric inputs is only supported when the discipline uses
            a [JSONGrammar][gemseo.core.grammar.json.JSONGrammar] or a
            [PydanticGrammar][gemseo.core.grammar.pydantic.PydanticGrammar].

        Args:
            input_names: The input variables
                with respect to which to differentiate the outputs.
                If empty, use all the inputs.

        Raises:
            ValueError: When an input name is not the name of a discipline input.
        """
        input_grammar = self.io.input_grammar

        if input_names and not self.io.input_grammar.has_names(input_names):
            msg = (
                f"Cannot differentiate the discipline {self.name} w.r.t. the inputs "
                "that are not among the discipline inputs: "
                f"{list(input_grammar)}."
            )
            raise ValueError(msg)

        if not input_names:
            input_names = input_grammar

        self._differentiated_input_names = list(
            set(self._differentiated_input_names).union(
                filter(input_grammar.data_converter.is_continuous, input_names)
            )
        )

    def add_differentiated_outputs(
        self,
        output_names: Iterable[str] = (),
    ) -> None:
        """Add the outputs to be differentiated.

        The outputs that do not represent continuous numbers are filtered out.

        Note:
            Filtering of non-numeric outputs is only supported when the discipline uses
            a [JSONGrammar][gemseo.core.grammar.json.JSONGrammar] or a
            [PydanticGrammar][gemseo.core.grammar.pydantic.PydanticGrammar].

        Args:
            output_names: The outputs to be differentiated.
                If empty, use all the outputs.

        Raises:
            ValueError: When an output name is not the name of a discipline output.
        """
        output_grammar = self.io.output_grammar

        if output_names and not self.io.output_grammar.has_names(output_names):
            msg = (
                f"Cannot differentiate the discipline {self.name} for variables "
                "that are not among the discipline outputs: "
                f"{list(output_grammar)}."
            )
            raise ValueError(msg)

        if not output_names:
            output_names = output_grammar

        self._differentiated_output_names = list(
            set(self._differentiated_output_names).union(
                filter(output_grammar.data_converter.is_continuous, output_names)
            )
        )

    def _execute(self) -> None:
        super()._execute()
        name_mapping = self.io.data_processor
        if self._has_jacobian and isinstance(name_mapping, NameMapping):
            # _run() computed the Jacobian with the local names.
            self.jac = name_mapping.globalize_jacobian(self.jac)

    def _store_cache(self, input_data: DisciplineData) -> None:
        super()._store_cache(input_data)
        if self._has_jacobian:
            self.cache.cache_jacobian(input_data, self.jac)

    def _set_data_from_cache(
        self, input_data: StrKeyMapping, cache_entry: CacheEntry
    ) -> None:
        super()._set_data_from_cache(input_data, cache_entry)
        self._has_jacobian = True
        if cache_entry.jacobian:
            self.jac = cache_entry.jacobian
        else:
            # TODO: This is required to pass all the tests instead of self.jac.clear(),
            #  there is an implicit side effect in how this attr is used,
            #  this should be made explicit.
            self.jac = {}

    def _compute_jacobian_with_namespaces(
        self,
        input_names: Iterable[str] = (),
        output_names: Iterable[str] = (),
    ) -> None:
        """Compute the Jacobian from the names without namespace prefix.

        This is to `_compute_jacobian()` what `_execute()` is to `_run()`:
        the discipline implementer never deals with namespaces.

        Args:
            input_names: The names of the inputs, with their namespace prefixes,
                with respect to which to differentiate the outputs.
            output_names: The names of the outputs, with their namespace prefixes,
                to be differentiated.
        """
        input_grammar = self.io.input_grammar
        output_grammar = self.io.output_grammar
        has_namespaces = bool(
            input_grammar.to_namespaced or output_grammar.to_namespaced
        )
        if has_namespaces:
            input_names = self._remove_namespaces_from_names(input_names, input_grammar)
            output_names = self._remove_namespaces_from_names(
                output_names, output_grammar
            )

        name_mapping = self.io.data_processor
        if isinstance(name_mapping, NameMapping) and not has_namespaces:
            self.__compute_jacobian_with_local_names(
                name_mapping, input_names, output_names
            )
        else:
            self._compute_jacobian(input_names, output_names)

        if has_namespaces:
            self.jac = self._add_namespaces_to_jacobian(self.jac)

    def __compute_jacobian_with_local_names(
        self,
        name_mapping: NameMapping,
        input_names: Iterable[str],
        output_names: Iterable[str],
    ) -> None:
        """Compute the Jacobian with the local names of a name mapping.

        See `_compute_jacobian()`.

        Args:
            name_mapping: The name mapping.
            input_names: The global names of the inputs
                with respect to which to differentiate the outputs.
            output_names: The global names of the outputs to be differentiated.
        """
        input_mapping = name_mapping.input_mapping
        output_mapping = name_mapping.output_mapping
        io = self.io
        input_grammar = io.input_grammar
        output_grammar = io.output_grammar
        input_data = io.input_data
        output_data = io.output_data
        differentiated_input_names = self._differentiated_input_names
        differentiated_output_names = self._differentiated_output_names
        io.input_grammar = self.__localize_grammar(input_grammar, input_mapping)
        io.output_grammar = self.__localize_grammar(output_grammar, output_mapping)
        io.input_data = DisciplineData(
            zip(_rename(input_data, input_mapping), input_data.values(), strict=True)
        )
        io.output_data = DisciplineData(
            zip(_rename(output_data, output_mapping), output_data.values(), strict=True)
        )
        self._differentiated_input_names = _rename(
            differentiated_input_names, input_mapping
        )
        self._differentiated_output_names = _rename(
            differentiated_output_names, output_mapping
        )
        try:
            self._compute_jacobian(
                _rename(input_names, input_mapping),
                _rename(output_names, output_mapping),
            )
        finally:
            io.input_grammar = input_grammar
            io.output_grammar = output_grammar
            io.input_data = input_data
            io.output_data = output_data
            self._differentiated_input_names = differentiated_input_names
            self._differentiated_output_names = differentiated_output_names

        self.jac = name_mapping.globalize_jacobian(self.jac)

    @staticmethod
    def __localize_grammar(
        grammar: BaseGrammar, global_to_local: Mapping[str, str]
    ) -> BaseGrammar:
        """Return a copy of a grammar whose element names are the local ones.

        Args:
            grammar: The grammar whose element names are the global ones.
            global_to_local: The mapping from the global names to the local ones.

        Returns:
            The copy of the grammar whose element names are the local ones.
        """
        local_grammar = copy(grammar)
        # A local name can be the global name of another variable,
        # so each element goes through a temporary name first.
        temporary_to_local = {}
        for global_name, local_name in global_to_local.items():
            temporary_name = f"{global_name} -> {local_name}"
            local_grammar.rename_element(global_name, temporary_name)
            temporary_to_local[temporary_name] = local_name

        for temporary_name, local_name in temporary_to_local.items():
            local_grammar.rename_element(temporary_name, local_name)

        return local_grammar

    def _remove_namespaces_from_names(
        self, names: Iterable[str], grammar: BaseGrammar
    ) -> list[str]:
        """Convert names of a grammar into the names used by `_compute_jacobian()`.

        A namespaced name is stripped of its prefix,
        unless the stripped name is itself a name of the grammar,
        in which case the stripped name would be ambiguous.

        Args:
            names: The names, with their namespace prefixes if any.
            grammar: The grammar of the names.

        Returns:
            The names without namespace prefix, except the ambiguous ones.
        """
        from_namespaced_get = grammar.from_namespaced.get
        result = []
        for name in names:
            stripped_name = from_namespaced_get(name, name)
            result.append(name if stripped_name in grammar else stripped_name)
        return result

    def _compute_jacobian(
        self,
        input_names: Iterable[str] = (),
        output_names: Iterable[str] = (),
    ) -> None:
        """Compute one Jacobian matrix per input-output pair.

        Store the result in
        [jac][gemseo.core.discipline.discipline.Discipline.jac]
        as a dictionary `{output_name: {input_name: jacobian_matrix}}`.

        The names, those passed to this method and those of `jac`,
        have no namespace prefix,
        as for `_run()`;
        the framework adds the prefixes afterwards.
        The process disciplines are the exception:
        they work with the names of their sub-disciplines, namespace prefixes included.

        When the data processor of the discipline is a
        [NameMapping][gemseo.core.discipline.data_processor.NameMapping]
        and the discipline has no namespace,
        the names are the local ones, as for `_run()`;
        so are the names of the input and output data and of the grammars
        during the call;
        the framework replaces the local names of `jac` by the global ones afterwards.

        Args:
            input_names: The names of the inputs, without namespace prefix,
                with respect to which to differentiate the outputs.
                If empty, use all the inputs.
            output_names: The names of the outputs, without namespace prefix,
                to be differentiated.
                If empty, use all the outputs.
        """

    def _add_namespaces_to_jacobian(self, jacobian: JacobianData) -> JacobianData:
        """Prefix the names of a Jacobian with their namespaces, if any.

        The framework calls this method after
        `_compute_jacobian()`,
        which sets [jac][gemseo.core.discipline.discipline.Discipline.jac]
        with names without namespace prefix.
        A name that already has its prefix is left unchanged.

        Args:
            jacobian: The Jacobian whose names have no namespace prefix.

        Returns:
            The Jacobian whose names have their namespace prefixes, if any.
        """
        input_to_namespaced = self.io.input_grammar.to_namespaced
        output_to_namespaced = self.io.output_grammar.to_namespaced
        if not (input_to_namespaced or output_to_namespaced):
            return jacobian

        input_grammar = self.io.input_grammar
        output_grammar = self.io.output_grammar
        return {
            # A name of the grammar is kept as is,
            # even if it is also the name without prefix of namespaced variables.
            (
                output_name
                if output_name in output_grammar
                else output_to_namespaced.get(output_name, output_name)
            ): {
                (
                    input_name
                    if input_name in input_grammar
                    else input_to_namespaced.get(input_name, input_name)
                ): value
                for input_name, value in input_name_to_value.items()
            }
            for output_name, input_name_to_value in jacobian.items()
        }

    def _compose_hybrid_jacobian(
        self,
        output_names: Iterable[str] = (),
        input_names: Iterable[str] = (),
    ) -> None:
        """Compose a hybrid Jacobian using analytical and approximated expressions.

        This method allows to complete a given Jacobian for which not all
        inputs-outputs have been defined by using approximation methods.

        Args:
            output_names: The names of the outputs to be linearized.
            input_names: The names of the input wrt the `output_names` are
                linearized.
        """
        self._compute_jacobian_with_namespaces(self.__input_names, self.__output_names)
        analytical_jacobian = self.jac

        approximated_jac = {}
        outputs_names_to_approximate = []
        input_names_to_approximate = []

        for output_name in output_names:
            if output_name not in analytical_jacobian:
                analytical_jacobian[output_name] = {}
            for input_name in input_names:
                if input_name not in analytical_jacobian[output_name]:
                    approximated_jac[output_name] = {}
                    # Map the outputs to be differentiated wrt the corresponding inputs.
                    outputs_names_to_approximate.append(output_name)
                    input_names_to_approximate.append(input_name)

        input_data = self.get_input_data().copy()
        # Compute approximated Jacobian elements.
        for output_name, input_name in zip(
            outputs_names_to_approximate, input_names_to_approximate, strict=False
        ):
            jac_input_output = self._jac_approx.compute_approx_jac(
                [output_name], [input_name]
            )
            self.io.input_data |= input_data
            approximated_jac[output_name][input_name] = jac_input_output[output_name][
                input_name
            ]

        # Fill in missing inputs of the Jacobian.
        for output_name in output_names:
            analytical_jacobian_out = analytical_jacobian[output_name]
            approximated_jac_out = approximated_jac.get(output_name, {})
            for input_name in input_names:
                if input_name not in analytical_jacobian_out:
                    analytical_jacobian_out[input_name] = approximated_jac_out[
                        input_name
                    ]

        # Recover analytical Jacobian data.
        self.jac = analytical_jacobian
