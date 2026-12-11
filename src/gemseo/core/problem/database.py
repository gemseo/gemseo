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
#        :author: Francois Gallard
#        :author: Damien Guenot
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
#        :author: Benoit Pauwels - Stacked data management
#               (e.g. iteration index)
"""A database of function calls and input values."""

from __future__ import annotations

import logging
import sys
from ast import literal_eval
from collections import defaultdict
from collections.abc import Callable
from collections.abc import Mapping
from contextlib import nullcontext
from copy import deepcopy
from itertools import chain
from itertools import islice
from typing import TYPE_CHECKING
from typing import ClassVar
from xml.etree.ElementTree import parse as parse_element

from numpy import array
from numpy import array_equal
from numpy import asarray
from numpy import atleast_1d
from numpy import atleast_2d
from numpy import dtype
from numpy import full
from numpy import hstack
from numpy import integer
from numpy import issubdtype
from numpy import nan
from numpy import ndarray
from numpy import printoptions
from numpy.linalg import norm
from pandas import MultiIndex

from gemseo.core.function._blocks import iter_blocks
from gemseo.core.problem._hdf_database import HDFDatabase
from gemseo.dataset.dataset import Dataset
from gemseo.dataset.optimization_dataset import OptimizationDataset
from gemseo.space.design import DesignSpace
from gemseo.space.variable._coordinate_type import variable_type_to_numpy_type
from gemseo.space.variable.base_categorical import BaseCategoricalVariable
from gemseo.util._compatibility.numpy import numpy_greater_than_2
from gemseo.util.constant import read_only_empty_dict
from gemseo.util.ggobi_export import save_data_arrays_to_xml
from gemseo.util.hashable_ndarray import HashableNdarray
from gemseo.util.hdf5 import open_hdf5_node
from gemseo.util.string import convert_strings_to_iterable
from gemseo.util.string import pretty_repr
from gemseo.util.string import repr_variable

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Sequence

    import h5py

    from gemseo.dataset.optimization_metadata import OptimizationMetadata
    from gemseo.space.base import BaseVariableSpace
    from gemseo.util.typing import NumberArray
    from gemseo.util.typing import RealArray
    from gemseo.util.typing import StrPath

DatabaseKeyType = ndarray | HashableNdarray
"""The type of a [Database][gemseo.core.problem.database.Database] key."""

FunctionOutputValueType = float | ndarray | list[int]
"""The type of a function output value stored in a [Database][gemseo.core.problem.database.Database]."""  # noqa: E501

DatabaseValueType = Mapping[str, FunctionOutputValueType]
"""The type of a [Database][gemseo.core.problem.database.Database] value."""

ListenerType = Callable[[DatabaseKeyType], None]
"""The type of a listener attached to an
[Database][gemseo.core.problem.database.Database].
"""

logger = logging.getLogger(__name__)


class Database(Mapping):
    """Storage of function evaluations.

    A [Database][gemseo.core.problem.database.Database] is typically attached
    o an [OptimizationProblem][gemseo.optimization.problem.OptimizationProblem]
    to store the evaluations of its objective, constraints and observables.

    Then,
    a [Database][gemseo.core.problem.database.Database] can be an optimization history
    or a collection of samples in the case of a DOE.

    It is useful when simulations are costly
    because it avoids re-evaluating functions
    at points where they have already been evaluated.

    It can also be post-processed by a [BasePost][gemseo.post.core.base_post.BasePost]
    to visualize its content,
    e.g. [OptHistoryView][gemseo.post.opt_history_view.OptHistoryView] generating
    a series of graphs
    to visualize the histories of the objective, constraints and design variables.

    A [Database][gemseo.core.problem.database.Database] can be saved to an HDF file
    for portability and cold post-processing
    with its method [to_hdf()][gemseo.core.problem.database.Database.to_hdf].
    A database can also be initialized from an HDF file
    as `database = Database.from_hdf(file_path)`.

    Note:
        Saving an
        [OptimizationProblem][gemseo.optimization.problem.OptimizationProblem]
        to an HDF file
        using its method
        [to_hdf][gemseo.optimization.problem.OptimizationProblem.to_hdf]
        also saves its [Database][gemseo.core.problem.database.Database].

    The database is based on a two-level dictionary-like mapping such as
    `{x: {output_name: output_value, ...}, ...}` with:

        * `x`: the input value
          as an [HashableNdarray][gemseo.util.hashable_ndarray.HashableNdarray]
          wrapping a NumPy array that can be accessed as `x.array`;
          if the types of the input variables are different,
          then they are promoted to the unique type that can represent all them,
          for instance integer would be promoted to float;
          if the user does not provide any input space at instantiation,
          after the first call to
          the [store()][gemseo.core.problem.database.Database.store] method,
          the [input_space][gemseo.core.problem.database.Database.input_space]
          will include a single variable called
          [default_input_name][gemseo.core.problem.database.Database.default_input_name],
          with the right dimension;
        * `output_name`: either the name of the function
          that has been evaluated at `x_vect`,
          the name of its gradient
          (the gradient of a function called `"f"` is typically denoted as `"@f"`)
          and any additional information related to the methods which use the database;
        * `outputs`: the output value,
          typically a float or a 1D-array for a function output,
          a 1D- or 2D-array for a gradient
          or a list for the iteration.
    """

    name: str
    """The name of the database."""

    default_input_name: ClassVar[str] = "input"
    """The default input name."""

    missing_value_tag: ClassVar[str] = "NA"
    """The tag for a missing value."""

    grad_tag: ClassVar[str] = "@"
    """The tag prefixing a function name to make it a gradient name.

    E.g. `"@f"` is the name of the gradient of `"f"` when `grad_tag == "@"`.
    """

    __data: dict[HashableNdarray, DatabaseValueType]
    """The input values bound to the output values."""

    __store_listeners: list[ListenerType]
    """The functions to be called when an item is stored to the database."""

    __new_iter_listeners: list[ListenerType]
    """The functions to be called when a new iteration is stored to the database."""

    __hdf_database: HDFDatabase
    """The handler to export the database to a HDF file."""

    __input_space: BaseVariableSpace
    """The input space."""

    __listener_output_names: list[str]
    """The names of the output variables whose values are stored by listeners."""

    relaxed_variable_names: set[str]
    """The names of the input variables the current run relaxed to float ones.

    Empty by default. A
    [BaseDriverLibrary][gemseo.core.algorithm.base_driver_library.BaseDriverLibrary]
    run building a
    [SpaceRelaxation][gemseo.space.transformation.relaxation.SpaceRelaxation]
    sets this to the names it relaxes,
    so that
    [to_dataset][gemseo.core.problem.database.Database.to_dataset]
    decides the dtype of an input column from this flag
    rather than from the values recorded,
    which may happen to be integral even for a relaxed run.
    It is *set*, not merged, at the start of each run:
    a database may outlive the run that built it,
    e.g. a second, non-relaxed, run on the same problem,
    which must not keep exporting the columns of the first run as float.
    Cleared by [clear][gemseo.core.problem.database.Database.clear],
    merged, not overwritten,
    when a file is read into a non-empty database,
    and merged from a sub-optimization's own database by
    [merge_function_histories][gemseo.core.problem.database.Database.merge_function_histories],
    since that carries evaluations of the same run into this database
    rather than starting a new one.
    """  # noqa: E501

    def __init__(
        self, name: str = "", input_space: BaseVariableSpace | None = None
    ) -> None:
        """
        Args:
            name: The name to be given to the database.
                If empty, use the class name.
            input_space: The input space associated with this database.
                If `None`,
                create a default `DesignSpace`.
        """  # noqa: D205, D212, D415
        self.name = name or self.__class__.__name__
        self.__data = {}
        self.__store_listeners = []
        self.__new_iter_listeners = []
        self.__hdf_database = HDFDatabase()
        self.__input_space = DesignSpace() if input_space is None else input_space
        self.__listener_output_names = []
        self.relaxed_variable_names = set()

    @property
    def listener_output_names(self) -> list[str]:
        """The names of the output variables whose values are stored by listeners."""
        return self.__listener_output_names

    @property
    def input_space(self) -> BaseVariableSpace:
        """The input space."""
        input_space = self.__input_space
        if self and not input_space:
            # The space decides whether it can describe the stored inputs
            # from their size alone; e.g. a RandomSpace cannot, as it also
            # requires a probability distribution, and leaves itself unchanged.
            input_space._add_default_variable(
                self.default_input_name, size=self.get_last_n_x_vect(1)[0].size
            )

        return input_space

    @property
    def last_item(self) -> DatabaseValueType:
        """The last item of the database."""
        items = self.__data.values()
        if not items:
            return {}

        return next(reversed(items))

    @staticmethod
    def get_hashable_ndarray(
        original_array: DatabaseKeyType,
        copy: bool = False,
    ) -> HashableNdarray:
        """Convert an array to a hashable array.

        This hashable array basically represents a key of the database.

        Args:
            original_array: An array.
            copy: Whether to copy the original array.

        Returns:
            A hashable array wrapping the original array.

        Raises:
            KeyError: If the original array is
                neither an array
                nor a [HashableNdarray][gemseo.util.hashable_ndarray.HashableNdarray].
        """
        if isinstance(original_array, ndarray):
            return HashableNdarray(original_array, copy=copy)

        if isinstance(original_array, HashableNdarray):
            if copy:
                original_array.copy_wrapped_array()
            return original_array

        msg = (
            "A database key must be either a NumPy array of a HashableNdarray; "
            f"got {type(original_array)} instead."
        )
        raise KeyError(msg)

    def __getitem__(self, x_vect: DatabaseKeyType) -> DatabaseValueType | None:
        return self.__data[self.get_hashable_ndarray(x_vect)]

    def __iter__(self) -> Iterator[HashableNdarray]:
        return iter(self.__data)

    def __len__(self) -> int:
        return len(self.__data)

    def __delitem__(self, x_vect: DatabaseKeyType) -> None:
        del self.__data[self.get_hashable_ndarray(x_vect)]

    @property
    def n_iterations(self) -> int:
        """The number of iterations.

        This is the number of entries in the database.
        """
        return len(self)

    def clear(self) -> None:
        """Clear the database."""
        self.__data.clear()
        self.relaxed_variable_names.clear()

    def clear_from_iteration(self, iteration: int) -> None:
        """Delete the items after a given iteration.

        Args:
            iteration: An iteration between 1 and the number of iterations;
                it can also be a negative integer if counting from the last iteration
                (e.g. -2 for the penultimate iteration).
        """
        iteration_index = self.__get_index(iteration)
        for index, x in enumerate(tuple(self.__data.keys())):
            if index > iteration_index:
                del self.__data[x]

    def remove_empty_entries(self) -> None:
        """Remove the entries that do not have output values."""
        for x, outputs in tuple(self.items()):
            if not outputs:
                del self.__data[x]

    def filter(self, output_names: Iterable[str]) -> None:  # noqa: A003
        """Keep only some outputs and remove the other ones.

        Args:
            output_names: The names of the outputs that must be kept.
        """
        output_names = set(output_names)
        for output_name_to_value in self.values():
            for function_name in output_name_to_value.keys() - output_names:
                del output_name_to_value[function_name]

    def get_last_n_x_vect(self, n: int) -> list[ndarray]:
        """Return the last `n` input values.

        Args:
            n: The number of last iterations to be considered.

        Returns:
            The last `n` input value.

        Raises:
            ValueError: If the number `n` is higher than the number of iterations.
        """
        n_iterations = len(self)
        if n > n_iterations:
            msg = (
                f"The number of last iterations ({n}) is greater "
                f"than the number of iterations ({n_iterations})."
            )
            raise ValueError(msg)
        last_x_vect = [x.wrapped_array for x in islice(reversed(self.__data), n)]
        last_x_vect.reverse()
        return last_x_vect

    def get_x_vect_history(self) -> list[ndarray]:
        """Return the history of the input vector.

        Returns:
            The history of the input vector.
        """
        return [x.wrapped_array for x in self.__data]

    def check_output_history_is_empty(self, output_name: str) -> bool:
        """Check if the history of an output is empty.

        Args:
            output_name: The name of the output.

        Returns:
            Whether the history of the output is empty.
        """
        return all(output_name not in outputs for outputs in self.values())

    def get_function_history(
        self,
        function_name: str,
        with_x_vect: bool = False,
    ) -> ndarray | tuple[ndarray, ndarray]:
        """Return the history of a function output.

        Args:
            function_name: The name of the function.
            with_x_vect: Whether to return also the input history.

        Returns:
            The history of the function output, and possibly the input history.

        Raises:
            KeyError: When the database contains no output value for this function.
        """
        output_history = []
        input_history = []
        for x, outputs in self.items():
            function_value = outputs.get(function_name)
            if function_value is not None:
                if isinstance(function_value, ndarray) and function_value.size == 1:
                    function_value = function_value[0]
                output_history.append(function_value)

                if with_x_vect:
                    input_history.append(x.wrapped_array)

        if not output_history:
            msg = f"The database {self.name!r} contains no value of {function_name!r}."
            raise KeyError(msg)

        try:
            output_history = array(output_history)
        except ValueError:
            # For Numpy > 1.24 that no longer automatically handle containers that
            # cannot produce an array with a consistent shape.
            output_history = array(output_history, dtype=object)

        if with_x_vect:
            return output_history, array(input_history)

        return output_history

    def merge_function_histories(
        self, database: Database, function_names: Iterable[str]
    ) -> None:
        """Store into this database what another one evaluated of some functions.

        A sub-optimization run on a problem of its own,
        e.g. one built by
        [MultiStart][gemseo.optimization.multi_start.multi_start.MultiStart]
        or [MNBI][gemseo.optimization.mnbi.mnbi.MNBI],
        keeps a database of its own;
        this copies the history of the functions of interest from it into this
        database, and carries over the names its run relaxed, restricted to
        the input variables this database has, so that
        [to_dataset][gemseo.core.problem.database.Database.to_dataset] still
        decides the dtype of a shared input column from a single flag.

        Args:
            database: The database of the sub-optimization.
            function_names: The names of the functions whose history is copied.
        """
        for function_name in function_names:
            try:
                f_hist, x_hist = database.get_function_history(
                    function_name, with_x_vect=True
                )
            except KeyError:
                # The sub-optimization evaluates its own functions,
                # not necessarily every one of interest here,
                # e.g. an observable outside the new-iteration ones.
                continue

            for x_value, f_value in zip(x_hist, f_hist, strict=False):
                self.store(x_value, {function_name: f_value})

        input_names = set(self.input_space)
        self.relaxed_variable_names.update(
            database.relaxed_variable_names & input_names
        )

    def get_gradient_history(
        self,
        function_name: str,
        with_x_vect: bool = False,
    ) -> ndarray | tuple[ndarray, ndarray]:
        """Return the history of the gradient of a function.

        Args:
            function_name: The name of the function
                for which we want the gradient history.
            with_x_vect: Whether the input history should be returned as well.

        Returns:
            The history of the gradient of the function output,
            and possibly the input history.
        """
        return self.get_function_history(
            function_name=self.get_gradient_name(function_name),
            with_x_vect=with_x_vect,
        )

    def get_iteration(self, x_vect: ndarray) -> int:
        """Return the iteration of an input value in the database.

        Args:
            x_vect: The input value.

        Returns:
            The iteration of the input values in the database.

        Raises:
            KeyError: If the required input value is not found.
        """
        hashed_input_value = HashableNdarray(x_vect)
        for index, key in enumerate(self.__data.keys()):
            if key == hashed_input_value:
                return index + 1

        raise KeyError(x_vect)

    def _get_indices(self, input_values: Sequence[HashableNdarray]) -> list[int]:
        """Return the indices of input values in the database.

        The keys of the database are scanned once, from the last one,
        and the scan stops as soon as all the input values are found,
        so the cost is proportional to the number of entries
        between the last one and the earliest input value,
        e.g. the number of input values when they are the latest entries.

        Args:
            input_values: The input values.

        Returns:
            The indices of the input values in the database,
            in the order of the input values.

        Raises:
            KeyError: If an input value is not in the database;
                the message mentions the first missing one.
        """
        missing = set(input_values)
        value_to_index = {}
        last_index = len(self.__data) - 1
        for offset, key in enumerate(reversed(self.__data)):
            if key in missing:
                value_to_index[key] = last_index - offset
                missing.remove(key)
                if not missing:
                    break

        if missing:
            value = next(value for value in input_values if value in missing)
            msg = f"The input value {value.wrapped_array} is not in the database."
            raise KeyError(msg)

        return [value_to_index[input_value] for input_value in input_values]

    def get_x_vect(self, iteration: int) -> ndarray:
        """Return the input value at a specified iteration.

        Args:
            iteration: An iteration between 1 and the number of iterations;
                it can also be a negative integer if counting from the last iteration
                (e.g. -2 for the penultimate iteration).

        Returns:
            The input value at this iteration.
        """
        iteration_index = self.__get_index(iteration)
        # The database dictionary uses the input values as keys for the
        # function values. Here we convert it to an iterator that returns the
        # key located at the required iteration using the islice method from
        # itertools, walking from the nearest end of the dictionary.
        index_from_end = len(self) - 1 - iteration_index
        if index_from_end < iteration_index:
            x = next(islice(reversed(self.__data), index_from_end, index_from_end + 1))
        else:
            x = next(islice(iter(self.__data), iteration_index, iteration_index + 1))
        return x.wrapped_array

    def __get_output(
        self,
        x_vect_or_iteration: DatabaseKeyType | int,
        tolerance: float = 0.0,
    ) -> DatabaseValueType | None:
        r"""Return the output value corresponding to a given input value.

        Args:
            x_vect_or_iteration: An input value
                or an iteration between 1 and the number of iterations;
                it can also be a negative integer if counting from the last iteration
                (e.g. -2 for the penultimate iteration).
            tolerance: The relative tolerance $\epsilon$
                such that the input value $x$ is considered as equal
                to the input value $x_{\text{database}}$ stored in the database
                if
                $\|x-x_{\text{database}}\|/\|x_{\text{database}}\|\leq\epsilon$.

        Returns:
            The output value at the given input value if any, otherwise `None`.
        """
        if isinstance(x_vect_or_iteration, int):
            return self.__get_output(self.get_x_vect(x_vect_or_iteration))

        x = x_vect_or_iteration

        if abs(tolerance) < sys.float_info.epsilon:
            return self.get(x)

        if isinstance(x, HashableNdarray):
            x = x.wrapped_array

        for db_input_value, db_output_name_to_value in self.items():
            db_in_value = db_input_value.wrapped_array
            if norm(db_in_value - x) <= tolerance * norm(db_in_value):
                return db_output_name_to_value

        return None

    def get_function_value(
        self,
        function_name: str,
        x_vect_or_iteration: DatabaseKeyType | int,
        tolerance: float = 0.0,
    ) -> FunctionOutputValueType | None:
        r"""Return the output value of a function corresponding to a given input value.

        Args:
            function_name: The name of the required output function.
            x_vect_or_iteration: An input value
                or an iteration between 1 and the number of iterations;
                it can also be a negative integer if counting from the last iteration
                (e.g. -2 for the penultimate iteration).
            tolerance: The relative tolerance $\epsilon$
                such that the input value $x$ is considered as equal
                to the input value $x_{\text{database}}$ stored in the database
                if
                $\|x-x_{\text{database}}\|/\|x_{\text{database}}\|\leq\epsilon$.

        Returns:
            The output value of the function at the given input value if any,
            otherwise `None`.
        """
        outputs = self.__get_output(x_vect_or_iteration, tolerance)
        if outputs:
            return outputs.get(function_name)
        return None

    def store(
        self,
        x_vect: DatabaseKeyType,
        outputs: DatabaseValueType,
    ) -> None:
        """Store the output values associated to the input values.

        Args:
            x_vect: The input value.
            outputs: The output value corresponding to the input value.
        """
        hashed_input_value = self.get_hashable_ndarray(x_vect)
        stored_outputs = self.__data.get(hashed_input_value)
        current_outputs_is_empty = not stored_outputs

        if stored_outputs is None:
            # Only copy the input value when it becomes a key of the database;
            # for an existing key, the copy stored at insertion is kept.
            hashed_input_value.copy_wrapped_array()
            self.__data[hashed_input_value] = outputs
        else:
            # No new keys = already computed = new iteration
            # otherwise just calls to other functions
            stored_outputs.update(outputs)

        self.__hdf_database.add_pending_array(hashed_input_value)

        if self.__store_listeners:
            self.notify_store_listeners(x_vect)

        # Notify the new iteration after storing x
        # because listeners may need an updated x
        if self.__new_iter_listeners and outputs and current_outputs_is_empty:
            self.notify_new_iter_listeners(x_vect)

    def store_batch(
        self,
        input_values: NumberArray,
        output_values: NumberArray,
        name: str,
        is_jacobian: bool = False,
    ) -> None:
        """Store the values of a matrix of samples, one entry per sample.

        Args:
            input_values: The samples, of shape `(n_samples, input_dimension)`.
            output_values: The values to store, one entry per sample.
                Either the stacked output values of the samples,
                reshaped to `(n_samples, -1)`,
                or, when `is_jacobian` is set,
                the block diagonal Jacobian matrix of the samples,
                of shape
                `(n_samples * output_dimension, n_samples * input_dimension)`,
                whose diagonal blocks are cut one block per sample,
                whatever format carries the matrix.
            name: The name under which to store each value.
            is_jacobian: Whether `output_values` is the block diagonal Jacobian
                matrix of the samples rather than their stacked output values.
        """
        n_samples = len(input_values)
        if is_jacobian:
            output_dimension = output_values.shape[0] // n_samples
            input_dimension = input_values.shape[1]
            values = iter_blocks(
                output_values, n_samples, output_dimension, input_dimension
            )
        else:
            values = output_values.reshape((n_samples, -1))

        for input_value, value in zip(input_values, values, strict=False):
            self.store(self.get_hashable_ndarray(input_value), {name: value})

    def add_store_listener(
        self, function: ListenerType, output_names: Iterable[str] = ()
    ) -> bool:
        """Add a function to be called when an item is stored to the database.

        Args:
            function: The function to be called.
            output_names: The names of the output variables
                whose values are to be stored in the database by this listener.

        Returns:
            Whether the function has been added;
            otherwise, it was already attached to the database.
        """
        return self.__add_listener(function, self.__store_listeners, output_names)

    def add_new_iter_listener(
        self, function: ListenerType, output_names: Iterable[str] = ()
    ) -> bool:
        """Add a function to be called when a new iteration is stored to the database.

        Args:
            function: The function to be called, it must have one argument that is
                the current input value.
            output_names: The names of the output variables
                whose values are to be stored in the database by this listener.

        Returns:
            Whether the function has been added;
            otherwise, it was already attached to the database.
        """
        return self.__add_listener(function, self.__new_iter_listeners, output_names)

    def __add_listener(
        self,
        function: ListenerType,
        listeners: list[ListenerType],
        output_names: Iterable[str] = (),
    ) -> bool:
        """Add a function as listener.

        Args:
            function: The function.
            listeners: The listeners to which to add the function.
            output_names: The names of the output variables
                whose values are to be stored in the database by this listener.

        Returns:
            Whether the function has been added;
            otherwise, it was already attached to the database.
        """
        self.__listener_output_names.extend(output_names)
        if function in listeners:
            return False

        listeners.append(function)
        return True

    def clear_listeners(
        self,
        new_iter_listeners: Iterable[ListenerType] | None = (),
        store_listeners: Iterable[ListenerType] | None = (),
    ) -> tuple[Iterable[ListenerType], Iterable[ListenerType]]:
        """Clear all the listeners.

        Args:
            new_iter_listeners: The functions to be removed
                that were notified of a new iteration.
                If empty, remove all such functions.
                If `None`, keep all these functions.
            store_listeners: The functions to be removed
                that were notified of a new entry in the database.
                If empty, remove all such functions.
                If `None`, keep all these functions.

        Returns:
            The listeners that were notified of a new iteration
            and the listeners that were notified of a new entry in the database.
        """
        if store_listeners is None:
            store_listeners = set()
        elif store_listeners:
            for listener in store_listeners:
                self.__store_listeners.remove(listener)
        else:
            store_listeners = self.__store_listeners
            self.__store_listeners = []

        if new_iter_listeners is None:
            return set(), set(store_listeners)

        if new_iter_listeners:
            for listener in new_iter_listeners:
                self.__new_iter_listeners.remove(listener)
        else:
            new_iter_listeners = self.__new_iter_listeners
            self.__new_iter_listeners = []

        return set(new_iter_listeners), set(store_listeners)

    def notify_store_listeners(self, x_vect: DatabaseKeyType | None = None) -> None:
        """Notify the listeners that a new entry was stored in the database.

        Args:
            x_vect: The input value.
                If `None`, use the input value of the last iteration.
        """
        self.__notify_listeners(self.__store_listeners, x_vect)

    def notify_new_iter_listeners(self, x_vect: DatabaseKeyType | None = None) -> None:
        """Notify the listeners that a new iteration is ongoing.

        Args:
            x_vect: The input value.
                If `None`, use the input value of the last iteration.
        """
        self.__notify_listeners(self.__new_iter_listeners, x_vect)

    def __notify_listeners(
        self,
        listeners: set[ListenerType],
        x_vect: DatabaseKeyType | None,
    ) -> None:
        """Notify the listeners.

        Args:
            listeners: The listeners.
            x_vect: The input value.
                If `None`, use the input value of the last iteration.
        """
        if not listeners:
            return

        if isinstance(x_vect, HashableNdarray):
            x_vect = x_vect.wrapped_array
        elif x_vect is None:
            x_vect = self.get_x_vect(-1)

        for function in listeners:
            function(x_vect)

    def get_function_names(self, skip_grad: bool = True) -> list[str]:
        """Return the names of the outputs contained in the database.

        Args:
            skip_grad: Whether to skip the names of gradient functions.

        Returns:
            The names of the outputs in alphabetical order.
        """
        output_names = set()
        for output_name_to_value in self.__data.values():
            for outputs in output_name_to_value:
                if skip_grad and outputs.startswith(self.grad_tag):
                    continue
                output_names.add(outputs)

        return sorted(output_names)

    def get_history(
        self,
        function_names: Iterable[str] = (),
        add_missing_tag: bool = False,
        missing_tag: str | float = missing_value_tag,
    ) -> tuple[list[list[float | ndarray]], list[ndarray]]:
        """Return the history of the inputs and outputs.

        This includes the inputs, functions and gradients.

        Args:
            function_names: The names of functions.
            add_missing_tag: Whether to add the tag `missing_tag`
                to the iterations where data are missing.
            missing_tag: The tag to represent missing data.

        Returns:
            The history of the output values,
            then the history of the input values.

        Raises:
            ValueError: When a function has no values in the database.
        """
        if not function_names:
            function_names = self.get_function_names()
        else:
            all_function_names = set(self.get_function_names(skip_grad=False))
            not_function_names = set(function_names) - all_function_names
            if not_function_names:
                suffix = (
                    "is not an output name"
                    if len(not_function_names) == 1
                    else "are not output names"
                )
                msg = (
                    f"{pretty_repr(not_function_names)} {suffix}; "
                    f"available ones are "
                    f"{pretty_repr(all_function_names)}."
                )
                raise ValueError(msg)

        output_history = []
        input_history = []
        for x, output_name_to_value in self.items():
            output_values = []
            for function_name in function_names:
                if function_name in output_name_to_value:
                    output_values.append(output_name_to_value[function_name])
                elif add_missing_tag:
                    output_values.append(missing_tag)

            if output_values:
                output_history.append(output_values)
                input_history.append(x.wrapped_array)

        return output_history, input_history

    def to_hdf(
        self,
        file_path: StrPath = "optimization_history.h5",
        append: bool = False,
        hdf_node_path: str = "",
    ) -> None:
        """Export the optimization database to an HDF file.

        When exporting to an HDF file, the order of the values for each entry is not
        guaranteed to be preserved.

        Args:
            file_path: The path of the HDF file.
            append: Whether to append the data to the file.
            hdf_node_path: The path of the HDF node in which
                the database should be exported.
                If empty, the root node is considered.
        """
        self._check_is_hdf_exportable(file_path, append, hdf_node_path)
        with open_hdf5_node(file_path, append, hdf_node_path) as group:
            self._to_hdf_group(group, append)

    def _check_is_hdf_exportable(
        self, file_path: StrPath, append: bool, hdf_node_path: str
    ) -> None:
        """Check that the database can be exported to an HDF file node.

        The file is left untouched if the check fails,
        provided that this method is called before opening the file.

        Args:
            file_path: The path of the HDF file.
            append: Whether the data will be appended to the file.
            hdf_node_path: The path of the HDF node
                in which the database will be exported.
                If empty, the root node is considered.

        Raises:
            ValueError: If a catalog of the input space cannot be exported
                or differs from the stored one,
                see `HDFDatabase.check_is_exportable()`.
        """
        self.__hdf_database.check_is_exportable(self, file_path, append, hdf_node_path)

    def _to_hdf_group(self, group: h5py.Group, append: bool) -> None:
        """Export the optimization database to an open HDF group.

        Args:
            group: The open HDF group in which the database should be exported.
            append: Whether to append the data to the group.
        """
        self.__hdf_database.to_group(self, group, append)

    @classmethod
    def from_hdf(
        cls,
        file_path: StrPath = "optimization_history.h5",
        name: str = "",
        hdf_node_path: str = "",
        log: bool = True,
    ) -> Database:
        """Create a database from an HDF file.

        The order of the values for each key is not guaranteed to be
        preserved.

        Args:
            file_path: The path of the HDF file.
            name: The name of the database.
            hdf_node_path: The path of the HDF node from which
                the database should be exported.
                If empty, the root node is considered.
            log: Whether to log the import of the database.

        Returns:
            The database defined in the file.
        """
        if log:
            logger.info(
                "Importing the database from the file %s at node %s",
                file_path,
                hdf_node_path,
            )
        try:
            input_space = DesignSpace.from_file(file_path, hdf_node_path=hdf_node_path)
        except KeyError:
            input_space = None
        database = cls(name, input_space=input_space)
        database.update_from_hdf(file_path, hdf_node_path=hdf_node_path)
        return database

    def update_from_hdf(
        self,
        file_path: StrPath = "optimization_history.h5",
        hdf_node_path: str = "",
    ) -> None:
        """Update the current database from an HDF file.

        Args:
            file_path: The path of the HDF file.
            hdf_node_path: The path of the HDF node from which
                the database should be imported.
                If empty, the root node is considered.
        """
        self.__hdf_database.update_from_file(
            self, file_path, hdf_node_path=hdf_node_path
        )

    def get_history_array(
        self,
        function_names: Iterable[str] = (),
        add_missing_tag: bool = False,
        missing_tag: str | float = missing_value_tag,
        input_names: str | Iterable[str] = (),
        with_x_vect: bool = True,
    ) -> tuple[NumberArray, list[str], Iterable[str]]:
        """Return the database as a 2D array shaped as `(n_iterations, n_features)`.

        The features are the outputs of interest and possibly the input variables.

        Args:
            function_names: The names of the functions
                whose output values must be returned.
                If empty, use all the functions.
            input_names: The names of the input variables to name the columns of the
                `x_vect` when `with_x_vect` is `True`. These names must match the
                dimension of the input value.
                If empty, the i-th column is named `"x_i"`.
            add_missing_tag: If `True`,
                add the tag specified in `missing_tag`
                for data that are not available.
            missing_tag: The tag that is added for data that are not available.
            with_x_vect: If `True`,
                the input variables are returned in the history
                as `np.hstack((get_output_history, x_vect_history))`.

        Returns:
            The history as an 2D array
            whose rows are observations and columns are the variables,
            the names of these columns
            and the names of the functions.

        Raises:
            ValueError: If the number of names does not match the dimension of the
                input value.
        """
        f_names = function_names
        if not f_names:
            f_names = self.get_function_names()

        f_history, x_history = self.get_history(f_names, add_missing_tag, missing_tag)
        f_flat_names, f_flat_values = self.__split_history(f_history, f_names)
        variables_flat_names = f_flat_names
        try:
            f_history = array(f_flat_values).real
        except ValueError:
            # For Numpy > 1.24 that no longer automatically handle containers that
            # cannot produce an array with a consistent shape.
            f_history = array(f_flat_values, dtype=object).real
        if with_x_vect:
            if not input_names:
                x_names = [f"x_{i}" for i in range(1, self.input_space.dimension + 1)]
            else:
                x_names = convert_strings_to_iterable(input_names)
                if (n := len(list(x_names))) != (
                    expected_n := self.input_space.dimension
                ):
                    msg = f"Expected {expected_n} names, got {n}."
                    raise ValueError(msg)

            x_flat_names, x_flat_values = self.__split_history(x_history, x_names)
            variables_flat_names = f_flat_names + x_flat_names
            x_history = array(x_flat_values).real
            variables_history = hstack((f_history, x_history))
        else:
            variables_history = f_history

        return atleast_2d(variables_history), variables_flat_names, f_names

    @staticmethod
    def __split_history(
        history: list[list[float | ndarray]] | list[ndarray],
        names: Iterable[str],
    ) -> tuple[list[str], list[list[float]]]:
        """Split a history.

        Args:
            history: A history of values.
            names: The names of the variables.

        Returns:
            The history as an array whose lines are observations,
            the names of the columns of the array.
        """
        flat_values = []
        name_to_flat_names = {}
        name_to_size = {}
        for values in history:
            flat_value = []
            for value, name in zip(values, names, strict=False):
                value = atleast_1d(value)
                size = value.size
                flat_value.extend(value)
                if name_to_size.get(name) != size:
                    name_to_size[name] = size
                    name_to_flat_names[name] = [
                        repr_variable(name, i, size) for i in range(size)
                    ]

            flat_values.append(flat_value)

        return list(chain(*name_to_flat_names.values())), flat_values

    def to_ggobi(
        self,
        function_names: Iterable[str] = (),
        file_path: StrPath = "opt_hist.xml",
        input_names: str | Iterable[str] = (),
    ) -> None:
        """Export the database to an XML file for ggobi tool.

        Args:
            function_names: The names of functions.
                If empty, use all the functions.
            file_path: The path to the XML file.
            input_names: The names of the input variables.
                If empty, use `"x_1"`, `"x_2"`, ...
        """
        values_array, variable_names, function_names = self.get_history_array(
            function_names=function_names, add_missing_tag=True, input_names=input_names
        )
        save_data_arrays_to_xml(
            variable_names=variable_names,
            values_array=values_array,
            file_path=file_path,
        )

    def update_from_opendace(self, database_file: StrPath) -> None:
        """Update the current database from an opendace XML database.

        Args:
            database_file: The path to an opendace database.
        """
        # The opendace file is given by the user.
        tree = parse_element(database_file)  # noqa: S314
        for link in tree.getroot().iter("link"):
            data = {}
            for information in link:
                for x_ydyddy in information:
                    data[x_ydyddy.tag] = literal_eval(x_ydyddy.text)

            data_reformat = data["y"]
            for key, value in data["dy"].items():
                data_reformat[self.get_gradient_name(key[1:])] = array(value)

            self.store(array(data.pop("x")), data_reformat)

    @classmethod
    def get_gradient_name(cls, name: str) -> str:
        """Return the name of the gradient related to a function.

        This name is the concatenation of a grad_tag, e.g. '@',
        and the name of the function, e.g. 'f'.
        With this example, the name of the gradient is '@f'.

        Args:
            name: The name of a function.

        Returns:
            The name of the gradient based on the name of the function.
        """
        return f"{cls.grad_tag}{name}"

    def __str__(self) -> str:
        # The legacy printing option restores the representation of the NumPy scalars
        # used before NumPy 2, it neither exists nor is needed before NumPy 2.
        context = printoptions(legacy="1.25") if numpy_greater_than_2 else nullcontext()
        with context:
            return str(self.__data)

    def __get_index(self, iteration: int) -> int:
        """Return the index from an iteration.

        Args:
            iteration: The iteration.

        Returns:
            The index.

        Raises:
            ValueError: If the iteration is out of the possible range of iterations.
        """
        len_self = len(self)

        if iteration == 0 or not (-len_self <= iteration <= len_self):
            msg = (
                "The iteration must be within {-N, ..., -1, 1, ..., N} "
                f"where N={len_self} is the number of iterations."
            )
            raise ValueError(msg)

        if iteration > 0:
            return iteration - 1

        return len_self + iteration

    def to_dataset(
        self,
        name: str = "",
        export_gradients: bool = False,
        input_values: Iterable[RealArray] = (),
        dataset_class: type[Dataset] = Dataset,
        input_group: str = Dataset.default_group,
        output_group: str = Dataset.default_group,
        gradient_group: str = Dataset.gradient_group,
        optimization_metadata: OptimizationMetadata | None = None,
        group_to_variables: Mapping[str, Iterable[str]] = read_only_empty_dict,
    ) -> Dataset:
        """Export the database to a [Dataset][gemseo.dataset.dataset.Dataset].

        Args:
            name: The name to be given to the dataset.
                If empty,
                use the name of the database.
            export_gradients: Whether to export the gradients of the functions
                if the latter are available in the database of the problem.
            input_values: The input values to be considered.
                If empty, consider all the input values of the database.
            dataset_class: The dataset class.
            input_group: The name of the group to store the input values.
            output_group: The name of the group to store the output values.
                This argument is ignored when `group_to_variables` is defined.
            gradient_group: The name of the group to store the gradient values.
            group_to_variables: The variable names
                mapped to their corresponding group to be stored in.

        Returns:
            A dataset built from the database.
        """
        dataset_name = name or self.name
        # Add database inputs
        input_history = array(self.get_x_vect_history())
        input_space = self.input_space
        input_variables = input_space.variables
        name_to_size = {
            name: variable.size for name, variable in input_variables.items()
        }
        # A variable a run relaxed is exported as a float column,
        # decided from `relaxed_variable_names`, the relaxation the driver
        # recorded, rather than from the values themselves,
        # which may happen to be integral even for a relaxed run.
        name_to_type = {}
        for name, variable in input_variables.items():
            if isinstance(variable, BaseCategoricalVariable):
                # The labels replace the positions once the dataset is built.
                continue

            type_ = (
                dtype(float)
                if name in self.relaxed_variable_names
                else dtype(variable_type_to_numpy_type[variable.type])
            )
            for component in range(variable.size):
                name_to_type[input_group, name, component] = type_

        positions = []
        offset = 1 if issubclass(dataset_class, OptimizationDataset) else 0
        input_values = list(input_values)
        if input_values:
            # Adding 0.0 normalizes -0.0 to +0.0
            # so that byte-level keys match value equality.
            key_to_positions = defaultdict(list)
            for position, input_value in enumerate(input_history + 0.0):
                key_to_positions[input_value.tobytes()].append(position + offset)

            for input_value in input_values:
                key = (asarray(input_value, dtype=input_history.dtype) + 0.0).tobytes()
                positions.extend(key_to_positions[key])

        data = [input_history.real]
        columns = [
            (input_group, name, index)
            for name in input_space
            for index in range(name_to_size[name])
        ]
        # Add database outputs
        output_names = self.get_function_names()
        if not group_to_variables:
            group_to_variables = {output_group: output_names}

        for group_name, variable_names in group_to_variables.items():
            self.__update_data_and_columns_for_dataset(
                data,
                columns,
                name_to_type,
                variable_names,
                input_history,
                group_name,
                False,
            )

        # Add database output gradients
        if export_gradients:
            self.__update_data_and_columns_for_dataset(
                data,
                columns,
                name_to_type,
                output_names,
                input_history,
                gradient_group,
                True,
            )

        dataset = dataset_class(
            hstack(data),
            dataset_name=dataset_name,
            columns=MultiIndex.from_tuples(
                columns,
                names=dataset_class.column_level_names,
            ),
        ).get_view(indices=positions)
        # In case of any future modification of self.input_space,
        # we use a copy of its current value.
        dataset.misc["optimization_metadata"] = optimization_metadata
        dataset.misc["input_space"] = deepcopy(self.input_space)

        name_to_type_without_int = {
            k: v for k, v in name_to_type.items() if not issubdtype(v, integer)
        }
        name_to_type_without_int.update({
            k: float for k, v in name_to_type.items() if issubdtype(v, integer)
        })

        # The type for integers must be "pandas.Int64Dtype()"
        # to manage NaN with integers.
        # It's a Pandas experimental feature.
        # See https://pandas.pydata.org/pandas-docs/stable/user_guide/integer_na.html
        name_to_type.update({
            k: "Int64" for k, v in name_to_type.items() if issubdtype(v, integer)
        })

        # "0.0" cannot be cast to int directly (try int("0.0")).
        # So
        # 1) we cast the str-like int to float
        # 2) these float-like int to int.
        dataset = dataset.astype(name_to_type_without_int).astype(name_to_type)

        # Decode the values of the categorical variables
        # stored in the database as position values.
        # A stored coordinate is expected to be an exact position,
        # so a non-integer one is an error here;
        # only the discipline adapter rounds, as it may receive perturbed points.
        for name, variable in input_variables.items():
            if isinstance(variable, BaseCategoricalVariable):
                column = (input_group, name, 0)
                dataset[column] = variable.decode(dataset[column].to_numpy()).astype(
                    object
                )

        return dataset

    def __update_data_and_columns_for_dataset(
        self,
        data: list[RealArray],
        columns: list[tuple[str, str, int]],
        name_to_type: dict[tuple[str, str, int], dtype],
        output_names: Iterable[str],
        x_vect_history: RealArray,
        group: str,
        store_gradient: bool,
    ) -> None:
        """Update the data and the columns used to create the dataset.

        Args:
            data: The sequence of data arrays to be augmented with the output data.
            columns: The multi-index columns to be augmented with the output names.
            name_to_type: The types of the variables
                to be augmented with the output names.
            output_names: The names of the outputs in the database.
            x_vect_history: The complete input data history,
                including possible points where the evaluation failed.
            group: The dataset group where the variables will be added.
            store_gradient: Whether the variable of interest
                is the gradient of the output.
        """
        n_samples = len(x_vect_history)
        for output_name in output_names:
            if store_gradient:
                function_name = Database.get_gradient_name(output_name)
            else:
                function_name = output_name

            try:
                history, input_history = self.get_function_history(
                    function_name=function_name, with_x_vect=True
                )
            except KeyError:
                if store_gradient:
                    # The gradient of this output is not in the database.
                    continue
                raise
            # The history data type may change if data is incomplete.
            # In that case, we insert NaNs and convert `history` into float.
            # Thus, the initial data type is kept for future data type conversion.
            history_dtype = atleast_1d(history).real.dtype
            history = (
                self
                .__replace_missing_values(
                    history,
                    input_history,
                    x_vect_history,
                )
                .reshape((n_samples, -1))
                .real
            )
            data.append(history)
            columns_ = [(group, function_name, i) for i in range(history.shape[1])]
            columns.extend(columns_)
            name_to_type.update(dict.fromkeys(columns_, history_dtype))

    @staticmethod
    def __replace_missing_values(
        output_history: RealArray,
        input_history: RealArray,
        full_input_history: RealArray,
    ) -> RealArray:
        """Replace the missing output values with NaN.

        Args:
            output_history: The output data history with possibly missing values.
            input_history: The input data history with possibly missing values.
            full_input_history: The complete input data history, with no missing values.

        Returns:
            The output data history where missing values have been replaced with NaN.
        """
        database_size = full_input_history.shape[0]

        if len(input_history) != database_size:
            # There are fewer entries than in the full input history.
            # Set NaN values at the missing input data.
            # N.B. the input data are assumed to be in the same order.
            output_history = output_history.astype(float)
            full_output_history = full((database_size, *output_history.shape[1:]), nan)
            index = 0
            for position, input_data in enumerate(input_history):
                while not array_equal(input_data, full_input_history[index]):
                    index += 1

                full_output_history[index] = output_history[position]
                index += 1

            return full_output_history

        return output_history
