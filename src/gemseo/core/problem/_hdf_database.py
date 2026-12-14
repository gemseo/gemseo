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
"""A database of function calls and design variables."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field
from enum import StrEnum
from enum import auto
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from typing import Final

import h5py
from numpy import array
from numpy import array_equal
from numpy import asarray
from numpy import bytes_
from numpy import float64
from numpy import ndarray
from numpy import str_

from gemseo.space._design.constants import design_space_group
from gemseo.space._design.io import check_catalogs_are_hdf_writable
from gemseo.space._design.io import check_catalogs_are_unchanged
from gemseo.space._design.io import check_stored_catalogs_are_unchanged
from gemseo.util.hashable_ndarray import HashableNdarray
from gemseo.util.hdf5 import get_hdf5_group

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import MutableMapping

    from numpy.typing import ArrayLike

    from gemseo.core.problem.database import Database
    from gemseo.core.problem.database import DatabaseValueType
    from gemseo.util.typing import StringArray
    from gemseo.util.typing import StrKeyMapping
    from gemseo.util.typing import StrPath

ReturnedHdfMissingOutputType = tuple[
    Mapping[str, float | ndarray | list[int]], Mapping[str, int]
]


def _cast(x: Any) -> Any:
    """Auxiliar function used to cast data."""
    return x


logger = logging.getLogger(__name__)

_relaxed_variable_names_attr: Final[str] = "relaxed_variable_names"
"""The name of the HDF attribute holding `Database.relaxed_variable_names`."""


def _read_input_values(
    design_vars_grp: h5py.Group,
    indices: Iterable[int],
    input_to_index: MutableMapping[HashableNdarray, int],
) -> list[HashableNdarray]:
    """Read the input values of HDF entries and record their index.

    The first occurrence of an input value wins, as when reading the file.

    Args:
        design_vars_grp: The HDF group of the input values.
        indices: The indices of the entries to read.
        input_to_index: The map from the input values to their index in the group,
            updated in place.

    Returns:
        The input values of the entries, in the order of `indices`.
    """
    input_values = []
    for index in indices:
        input_value = HashableNdarray(array(design_vars_grp[str(index)]))
        input_to_index.setdefault(input_value, index)
        input_values.append(input_value)

    return input_values


@dataclass
class _GroupIndex:
    """The cached index of an HDF group."""

    group_id: tuple[str, str]
    """The resolved absolute path of the file and the name of the group."""

    input_to_index: dict[HashableNdarray, int] = field(default_factory=dict)
    """The index in the HDF group of each input value."""

    n_entries: int = 0
    """The number of HDF entries of the group already read or written."""

    next_index: int = 0
    """The index at which the next new entry of the group is written.

    This is `n_entries`, except for a group whose entry names have gaps.
    """

    pending_arrays: dict[int, HashableNdarray] = field(default_factory=dict)
    """The input values stored since the last export to the group.

    The keys are the hashes of the arrays.
    They are used to check quickly whether an array is already stored.
    """


class HDFDatabase:
    """Capabilities to export a database to an HDF file.

    In the HDF file, three groups are created:

        - design space group: with the name `"design_space"`, it stores the names,
          bounds, sizes, types, etc. of the design space of the problem.
        - design variables group: with the name `"x"`, it stores the values of the
          design vector.
        - keys group = with the name `"k"`, it stores the names of the keys used to
          identify each output stored in the database.
        - values group = with the name `"v"`, it stores all the outputs of the
          functions stored in the database.

    As a reminder, the values group `"v"` includes all the outputs of the
    functions stored in the database. String outputs are treated in a special way
    because we need to store them as bytes, and we need to know if they were
    originally an `array(str)` or just a single string in order to be able to
    reconstruct the database from a file.

    Whenever a new string variable is added, the index of the dataset is used to
    create a subgroup named `"str_{index_dataset}"`. In which the value will be
    stored as a dataset. The subgroup includes an attribute `"str_type"` that
    indicates if the original data was a single string or an array of strings.

    Numerical vectors are stored in a similar way, with a subgroupo named
    `"arr_{index_dataset}"`. Scalars are appended directly in the values group with no
    subgroup.

    The example below shows the structure of the data for a case with two entries
    in the database. Each entry containing one scalar, one array, and two strings.

    my_file.hdf5
    │
    ├── design_space
    │   └── input
    │       └── names
    │
    ├── k
    │   ├── 0
    │   └── 1
    │
    ├── v
    │   ├── 0
    │   ├── 1
    │   ├── arr_0
    │   ├── arr_1
    │   ├── str_0
    │   └── str_1
    │
    └── x
        ├── 0
        └── 1
    """

    class _StringDataType(StrEnum):
        """The scaling method applied to MDA residuals for convergence monitoring."""

        STR = auto()
        """A string type value."""

        ARRAY = auto()
        """A NumPy array of strings."""

    class _ValueDataType(StrEnum):
        """The scaling method applied to MDA residuals for convergence monitoring."""

        STR = auto()
        """A string type value."""

        ARR = auto()
        """A NumPy array."""

    __non_design_space_warned: bool
    """Whether the warning about a non-design space input space has been emitted.

    This is used to emit this warning only once, as the HDF file never gets a
    design space group for a non-design space input space, which would otherwise
    make the warning fire on every call to `to_group()`.
    """

    __group_index: _GroupIndex | None
    """The index of the last HDF group appended to, if any.

    Only the index of a group of a file on disk is cached,
    and a new one evicts the previous one,
    to bound the memory and the cost of `add_pending_array()`.
    A full export to this group rebuilds it.
    """

    def __init__(self) -> None:  # noqa:D107
        self.__non_design_space_warned = False
        self.__group_index = None

    def __getstate__(self) -> dict[str, Any]:
        # The cached index is bound to the file of this instance,
        # a copy of the database must not use it.
        state = self.__dict__.copy()
        state["_HDFDatabase__group_index"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        # The previous layout had no cached index
        # but a dictionary of pending arrays bound to no file.
        # Dropping it is safe:
        # with no cached index, the next append reads the whole group.
        state = state.copy()
        state.pop("_HDFDatabase__pending_arrays", None)
        state.setdefault("_HDFDatabase__group_index", None)
        self.__dict__.update(state)

    @staticmethod
    def __get_group_id(group: h5py.Group) -> tuple[str, str]:
        """Return the identifier of an HDF group.

        Args:
            group: The open HDF group.

        Returns:
            The resolved absolute path of the file and the name of the group.
        """
        return str(Path(group.file.filename).resolve()), group.name

    def __index_group(
        self,
        database: Database,
        group: h5py.Group,
        design_vars_grp: h5py.Group,
        keys_group: h5py.Group,
    ) -> tuple[_GroupIndex, list[HashableNdarray]]:
        """Index the input values of an HDF group and return those to export.

        When the cached index is the one of the group
        and the group holds at least as many entries as already read or written,
        only the entries added to the group since the last call are read
        and the input values to export are those stored since the last export
        to the group.
        If the names of these new entries are not the consecutive ones
        following the last indexed one,
        e.g. because another writer added entries,
        all the entries of the group are read.

        Otherwise,
        e.g. when the cached index is not the one of the group
        or when the group shrank because another database was exported to the file,
        all the entries of the group are read
        and the input values to export are those of the database,
        in the order of the database,
        that are not in the group,
        or whose entry in the group lacks outputs of the database,
        or that were stored since the last export to the group.

        The new index is cached if the file is on disk,
        otherwise it is only used for this call.
        The cache is only updated once the entries are read.

        Args:
            database: The database to export.
            group: The open HDF group.
            design_vars_grp: The design variables group of `group`.
            keys_group: The group of the output names of `group`.

        Returns:
            The index of the group and the input values to export.
        """
        group_id = self.__get_group_id(group)
        n_entries = len(design_vars_grp)
        group_index = self.__group_index
        pending_arrays = {}
        if group_index is not None and group_index.group_id == group_id:
            # A pending array may outlive `Database.clear()`.
            pending_arrays = group_index.pending_arrays
            pending_input_values = [
                array_ for array_ in pending_arrays.values() if array_ in database
            ]
            if n_entries >= group_index.n_entries:
                # The entries added since the last call follow the last indexed one,
                # so only their expected names are looked up,
                # rather than scanning all the names of the group.
                n_new = n_entries - group_index.n_entries
                new_indices = range(
                    group_index.next_index, group_index.next_index + n_new
                )
                if all(str(index) in design_vars_grp for index in new_indices):
                    _read_input_values(
                        design_vars_grp, new_indices, group_index.input_to_index
                    )
                    group_index.n_entries = n_entries
                    group_index.next_index += n_new
                    return group_index, pending_input_values
        else:
            pending_input_values = []

        # Older versions of GEMSEO could leave gaps in the entry names.
        indices = sorted(int(name) for name in design_vars_grp if name.isdecimal())
        input_to_index = {}
        _read_input_values(design_vars_grp, indices, input_to_index)
        group_index = _GroupIndex(
            group_id,
            input_to_index,
            n_entries,
            indices[-1] + 1 if indices else 0,
            pending_arrays,
        )
        if group.file.driver not in ("fileobj", "core"):
            # The name of such a file is not an identifier of the file.
            self.__group_index = group_index

        # An entry of the file can lack outputs of the database
        # that are no longer pending, e.g. after an export to another file.
        pending_input_value_set = set(pending_input_values)
        return group_index, [
            input_value
            for input_value, output_values in database.items()
            if input_value in pending_input_value_set
            or input_value not in input_to_index
            or self.__lacks_outputs(
                keys_group, input_to_index[input_value], output_values
            )
        ]

    @staticmethod
    def __lacks_outputs(
        keys_group: h5py.Group, index: int, output_values: DatabaseValueType
    ) -> bool:
        """Check whether an HDF entry lacks some outputs.

        Args:
            keys_group: The HDF group of the output names.
            index: The index of the HDF entry.
            output_values: The output values expected in the HDF entry.

        Returns:
            Whether the HDF entry lacks some of the outputs.
        """
        output_names = keys_group.get(str(index))
        if output_names is None:
            return False

        return not output_values.keys() <= {name.decode() for name in output_names}

    @staticmethod
    def __to_real(data: ArrayLike) -> ndarray:
        """Convert complex to real NumPy array.

        Args:
            data: The original data.

        Returns:
            The real data.
        """
        return array(asarray(data).real, dtype=float64)

    @staticmethod
    def __add_hdf_input_dataset(
        index_dataset: int,
        design_vars_group: h5py.Group,
        design_vars_values: HashableNdarray,
    ) -> None:
        """Add a new input to the HDF group of input values.

        Args:
            index_dataset: The index of the new HDF entry.
            design_vars_group: The HDF group of the design variable values.
            design_vars_values: The values of the design variables.

        Raises:
            ValueError: If the dataset name `index_dataset` already exists
                in the group of design variables.
        """
        str_index_dataset = str(index_dataset)
        if str_index_dataset in design_vars_group:
            msg = (
                f"Dataset name '{str_index_dataset}' already exists "
                "in the group of design variables."
            )
            raise ValueError(msg)
        design_vars_group.create_dataset(
            str_index_dataset, data=design_vars_values.wrapped_array
        )

    def __add_hdf_output_dataset(
        self,
        index_dataset: int,
        keys_group: h5py.Group,
        values_group: h5py.Group,
        output_values: Mapping[str, float | ndarray | list],
        output_name_to_idx: Mapping[str, int] | None = None,
    ) -> None:
        """Add new outputs to the hdf group of output values.

        Args:
            index_dataset: The index of the new HDF entry.
            keys_group: The HDF group of the output names.
            values_group: The HDF group of the output values.
            output_values: The output values.
            output_name_to_idx: The indices of the output names in `output_values`.
                If `None`, these indices are automatically built using the
                order of the names in `output_values`.
                These indices are used to build the dataset of output vectors.
        """
        output_keys_sorted = sorted(output_values.keys())
        self.__add_hdf_name_output(index_dataset, keys_group, output_keys_sorted)

        if not output_name_to_idx:
            output_name_to_idx = dict(
                zip(output_keys_sorted, range(len(output_values)), strict=False)
            )

        # We separate scalar data from vector data in the hdf file.
        # Scalar data are first stored into a list (`values`),
        # then added to the hdf file.
        # Vector data are directly added to the hdf file.
        values = []
        for name in output_keys_sorted:
            value = output_values[name]
            idx_value = output_name_to_idx[name]
            if isinstance(value, str):
                self.__add_hdf_string_output(
                    index_dataset, idx_value, values_group, value
                )
            elif isinstance(value, (ndarray, list)):
                if isinstance(value[0], str):
                    self.__add_hdf_string_output(
                        index_dataset, idx_value, values_group, value
                    )
                else:
                    self.__add_hdf_vector_output(
                        index_dataset, idx_value, values_group, value
                    )
            else:
                values.append(value)

        if values:
            self.__add_hdf_scalar_output(index_dataset, values_group, values)

    @staticmethod
    def __get_missing_hdf_output_dataset(
        index_dataset: int,
        keys_group: h5py.Group,
        output_values: DatabaseValueType,
    ) -> ReturnedHdfMissingOutputType:
        """Return the missing values in the HDF group of the output names.

        Compare the keys of `output_values` with the existing names
        in the group of the output names `keys_group` in order to know which
        outputs are missing.

        Args:
            index_dataset: The index of the new HDF entry.
            keys_group: The HDF group of the output names.
            output_values: The output values to be compared with.

        Returns:
            The missing values.
            The indices of the missing outputs.

        Raises:
            ValueError: If the index of the dataset does not correspond to
                an existing dataset.
        """
        name = str(index_dataset)

        if name not in keys_group:
            msg = f"The dataset named '{name}' does not exist."
            raise ValueError(msg)

        existing_output_names = [out.decode() for out in keys_group[name]]

        missing_name_values = {
            name: value
            for name, value in output_values.items()
            if name not in existing_output_names
        }

        if not missing_name_values:
            return {}, {}

        missing_ids = list(range(len(existing_output_names), len(output_values)))
        missing_names_idx_mapping = dict(
            zip(sorted(missing_name_values.keys()), missing_ids, strict=False)
        )

        return missing_name_values, missing_names_idx_mapping

    @staticmethod
    def __add_hdf_name_output(
        index_dataset: int, keys_group: h5py.Group, keys: list[str]
    ) -> None:
        """Add new output names to the HDF group of output names.

        Create a dataset in the group of output names
        if the dataset index is not found in the group.
        If the dataset already exists, the new names are appended
        to the existing dataset.

        Args:
            index_dataset: The index of the new HDF entry.
            keys_group: The HDF group of the output names.
            keys: The names that must be added.
        """
        name = str(index_dataset)
        keys = array(keys, dtype=bytes_)
        if name not in keys_group:
            keys_group.create_dataset(
                name, data=keys, maxshape=(None,), dtype=h5py.string_dtype()
            )
        else:
            offset = len(keys_group[name])
            keys_group[name].resize((offset + len(keys),))
            keys_group[name][offset:] = keys

    def __add_hdf_scalar_output(
        self, index_dataset: int, values_group: h5py.Group, values: list[float]
    ) -> int:
        """Add new scalar values to the HDF group of output values.

        Create a dataset in the group of output values
        if the dataset index is not found in the group.
        If the dataset already exists, the new values are appended to
        the existing dataset.

        Args:
            index_dataset: The index of the new HDF entry.
            values_group: The HDF group of the output values.
            values: The scalar values that must be added.

        Returns:
            The previous scalar values number
        """
        name = str(index_dataset)
        offset = 0
        if name not in values_group:
            values_group.create_dataset(
                name, data=self.__to_real(values), maxshape=(None,), dtype=float64
            )
        else:
            offset = len(values_group[name])
            values_group[name].resize((offset + len(values),))
            values_group[name][offset:] = self.__to_real(values)
        return offset

    def __add_hdf_string_output(
        self,
        index_dataset: int,
        idx_sub_group: int,
        values_group: h5py.Group,
        value: str | StringArray,
    ) -> None:
        """Add a new string to the HDF group of output values.

        Create a subgroup dedicated to strings in the group of output
        values.
        Inside this subgroup, a new dataset is created for each string.
        If the subgroup already exists, it is just appended.
        Otherwise, the subgroup is created.

        Args:
            index_dataset: The index of the HDF entry.
            idx_sub_group: The index of the dataset in the subgroup of strings.
            values_group: The HDF group of the output values.
            value: The string which is added to the group.

        Raises:
            ValueError: If the index of the dataset in the subgroup of vectors
                already exist.
        """
        subgroup_name = f"str_{index_dataset}"

        if subgroup_name not in values_group:
            sub_group = values_group.require_group(subgroup_name)
        else:
            sub_group = values_group[subgroup_name]
        if str(idx_sub_group) in sub_group:
            msg = (
                f"Dataset name '{idx_sub_group}' already exists "
                f"in the sub-group of string output '{subgroup_name}'."
            )
            raise ValueError(msg)

        sub_group.attrs["str_type"] = (
            HDFDatabase._StringDataType.STR.value
            if isinstance(value, str)
            else HDFDatabase._StringDataType.ARRAY.value
        )
        sub_group[str(idx_sub_group)] = array(value, dtype=bytes_)

    def __add_hdf_vector_output(
        self,
        index_dataset: int,
        idx_sub_group: int,
        values_group: h5py.Group,
        value: ArrayLike,
    ) -> None:
        """Add a new vector of values to the HDF group of output values.

        Create a subgroup dedicated to vectors in the group of output
        values.
        Inside this subgroup, a new dataset is created for each vector.
        If the subgroup already exists, it is just appended.
        Otherwise, the subgroup is created.

        Args:
            index_dataset: The index of the HDF entry.
            idx_sub_group: The index of the dataset in the subgroup of vectors.
            values_group: The HDF group of the output values.
            value: The vector which is added to the group.

        Raises:
            ValueError: If the index of the dataset in the subgroup of vectors
                already exist.
        """
        sub_group_name = f"arr_{index_dataset}"

        if sub_group_name not in values_group:
            sub_group = values_group.require_group(sub_group_name)
        else:
            sub_group = values_group[sub_group_name]
        if str(idx_sub_group) in sub_group:
            msg = (
                f"Dataset name '{idx_sub_group}' already exists "
                f"in the sub-group of array output '{sub_group_name}'."
            )
            raise ValueError(msg)
        sub_group.create_dataset(
            str(idx_sub_group), data=self.__to_real(value), dtype=float64
        )

    def __append_hdf_output(
        self,
        index_dataset: int,
        keys_group: h5py.Group,
        values_group: h5py.Group,
        output_values: DatabaseValueType,
    ) -> None:
        """Append the existing HDF datasets of the outputs with new values.

        Find the values among `output_values` that do not
        exist in the HDF datasets and append them to the datasets.

        Args:
            index_dataset: The index of the existing hdf5 entry.
            keys_group: The HDF group of the output names.
            values_group: The HDF group of the output values.
            output_values: The output values. Only the values that
                do not exist in the dataset will be appended.
        """
        added_values, mapping_to_idx = self.__get_missing_hdf_output_dataset(
            index_dataset, keys_group, output_values
        )
        if added_values:
            self.__add_hdf_output_dataset(
                index_dataset,
                keys_group,
                values_group,
                added_values,
                output_name_to_idx=mapping_to_idx,
            )

    def __create_hdf_input_output(
        self,
        index_dataset: int,
        design_vars_group: h5py.Group,
        keys_group: h5py.Group,
        values_group: h5py.Group,
        input_values: HashableNdarray,
        output_values: DatabaseValueType,
    ) -> None:
        """Create the new HDF datasets for the given inputs and outputs.

        Useful when exporting the database to an HDF file.

        Args:
            index_dataset: The index of the new HDF entry.
            design_vars_group: The HDF group of the design variable values.
            keys_group: The HDF group of the output names.
            values_group: The HDF group of the output values.
            input_values: The input values.
            output_values: The output values.
        """
        self.__add_hdf_input_dataset(index_dataset, design_vars_group, input_values)
        self.__add_hdf_output_dataset(
            index_dataset, keys_group, values_group, output_values
        )

    @staticmethod
    def check_is_exportable(
        database: Database,
        file_path: StrPath,
        append: bool,
        hdf_node_path: str = "",
    ) -> None:
        """Check that the database can be exported to an HDF file node.

        This check is to be run before opening the file,
        so that the file is left untouched
        instead of holding a database without its design space.

        Args:
            database: The database to export.
            file_path: The path of the HDF file.
            append: Whether the data will be appended to the file.
            hdf_node_path: The path of the HDF node
                in which the database will be exported.
                If empty, the root node is considered.

        Raises:
            ValueError: If the catalog of a catalog variable of the input space
                cannot be written to HDF, see
                [Catalog.check_hdf_writable][gemseo.space.catalog.catalog.Catalog.check_hdf_writable],
                or, when appending, if it differs from the catalog stored in
                the file, see
                `gemseo.space._design.io.check_catalogs_are_unchanged`.
        """
        input_space = database.input_space
        if not input_space:
            return

        check_catalogs_are_hdf_writable(input_space)
        if append:
            # The design space stored in the file is never rewritten
            # when appending, so input values appended with another catalog
            # would be positions in a catalog the file does not hold.
            check_stored_catalogs_are_unchanged(input_space, file_path, hdf_node_path)

    def to_group(self, database: Database, group: h5py.Group, append: bool) -> None:
        """Export the optimization database to an open HDF group.

        The design space is written into the group
        if the input space of the database is a design space.

        Args:
            database: The database to export.
            group: The open HDF group in which the database should be exported.
            append: Whether to append the data to the group.

        Raises:
            ValueError: If the group already stores a design space
                with a different structure or different catalogs
                than the input space of the database,
                see `gemseo.space._design.io.to_hdf_group`.
        """
        design_vars_grp = group.require_group("x")
        keys_group = group.require_group("k")
        values_group = group.require_group("v")
        group_id = self.__get_group_id(group)

        # A failed export leaves the group in an unknown state,
        # so the next append must read the whole group again
        # instead of trusting an index that counts entries never written.
        try:
            # The append mode loops over the input values returned by `__index_group()`:
            # the entries stored since the last export to the group,
            # or the entries of the database that the group lacks.
            # Each one is matched by input value with the entries of the file:
            # a known input value gets its missing outputs added,
            # any other one is written after the last entry of the file.
            # However, if the hdf file has been re-written by a previous function
            # (such as OptimizationProblem.to_file),
            # there is no existing database inside the hdf file.
            # In such case, we have to check whether the design
            # variables group exists because otherwise the function tries to
            # append something empty.
            if append and len(design_vars_grp) != 0:
                group_index, input_values_to_export = self.__index_group(
                    database, group, design_vars_grp, keys_group
                )
                for input_values in input_values_to_export:
                    output_values = database[input_values]
                    index_dataset = group_index.input_to_index.get(input_values)
                    if index_dataset is None:
                        index_dataset = group_index.next_index
                        self.__create_hdf_input_output(
                            index_dataset,
                            design_vars_grp,
                            keys_group,
                            values_group,
                            input_values,
                            output_values,
                        )
                        group_index.input_to_index[input_values] = index_dataset
                        group_index.n_entries += 1
                        group_index.next_index += 1
                    else:
                        self.__append_hdf_output(
                            index_dataset, keys_group, values_group, output_values
                        )
            else:
                # A full export only rebuilds the cached index of this group.
                input_to_index = {}
                for index_dataset, (input_values, output_values) in enumerate(
                    database.items()
                ):
                    self.__create_hdf_input_output(
                        index_dataset,
                        design_vars_grp,
                        keys_group,
                        values_group,
                        input_values,
                        output_values,
                    )
                    input_to_index.setdefault(input_values, index_dataset)

                group_index = self.__group_index
                if group_index is not None and group_index.group_id == group_id:
                    group_index.input_to_index = input_to_index
                    group_index.n_entries = group_index.next_index = len(database)

            input_space = database.input_space
            if input_space and (not append or design_space_group not in group):
                try:
                    input_space._to_hdf_group(group)
                except NotImplementedError:
                    if not self.__non_design_space_warned:
                        # The design space group is never created in this case,
                        # so this warning is emitted once and not on every append.
                        logger.warning(
                            "The %s cannot be written to the HDF file %s "
                            "because it is not a design space; "
                            "the database is written without it.",
                            type(input_space).__name__,
                            group.file.filename,
                        )
                        self.__non_design_space_warned = True

            # Merged with whatever the file already holds,
            # rather than overwritten, when appending,
            # so that appending twice does not drop the names a first export
            # wrote and this database does not carry in memory.
            relaxed_variable_names = set(database.relaxed_variable_names)
            if append:
                relaxed_variable_names.update(
                    name.decode() if isinstance(name, bytes) else name
                    for name in group.attrs.get(_relaxed_variable_names_attr, ())
                )

            if relaxed_variable_names:
                group.attrs[_relaxed_variable_names_attr] = array(
                    sorted(relaxed_variable_names), dtype=bytes_
                )

            group_index = self.__group_index
            if group_index is not None and group_index.group_id == group_id:
                group_index.pending_arrays.clear()
        except BaseException:
            self.__group_index = None
            raise

    @staticmethod
    def update_from_file(
        database: Database,
        file_path: StrPath = "optimization_history.h5",
        hdf_node_path: str = "",
    ) -> None:
        """Update the current database from an HDF file.

        Args:
            database: The database to update.
            file_path: The path of the HDF file.
            hdf_node_path: The path of the HDF node from which
                the database should be exported.
                If empty, the root node is considered.

        Raises:
            ValueError: If the catalog of a catalog variable of the input space
                of the database differs from the catalog stored in the file, see
                `gemseo.space._design.io.check_catalogs_are_unchanged`.
        """
        with h5py.File(file_path) as h5file:
            h5file = get_hdf5_group(h5file, hdf_node_path)

            # The stored input values are positions in the stored catalogs,
            # so they are checked before any of them is read into the database.
            space_group = h5file.get(design_space_group)
            if space_group is not None:
                check_catalogs_are_unchanged(
                    database.input_space, space_group, file_path
                )

            design_vars_grp = h5file["x"]
            keys_group = h5file["k"]
            values_group = h5file["v"]

            for raw_index in range(len(design_vars_grp)):
                str_index = str(raw_index)
                keys = [k.decode() for k in get_hdf5_group(keys_group, str_index)]

                name_to_array = HDFDatabase.__read_values_from_group(
                    str_index,
                    keys,
                    values_group,
                    HDFDatabase._ValueDataType.ARR,
                )

                name_to_string = HDFDatabase.__read_values_from_group(
                    str_index,
                    keys,
                    values_group,
                    HDFDatabase._ValueDataType.STR,
                )

                if str_index in values_group:
                    scalar_dict = dict(
                        zip(
                            (
                                k
                                for k in keys
                                if k not in name_to_array and k not in name_to_string
                            ),
                            get_hdf5_group(values_group, str_index),
                            strict=False,
                        )
                    )
                else:
                    scalar_dict = {}
                scalar_dict.update(name_to_array)
                scalar_dict.update(name_to_string)
                database.store(array(design_vars_grp[str_index]), scalar_dict)

            # Merged into the database rather than overwriting it,
            # so that reading several files into the same database keeps the
            # names every one of them relaxed;
            # an older file without the attribute reads as empty.
            database.relaxed_variable_names.update(
                name.decode() if isinstance(name, bytes) else name
                for name in h5file.attrs.get(_relaxed_variable_names_attr, ())
            )

    @staticmethod
    def __read_values_from_group(
        index: str,
        keys: list[str],
        values_group: h5py.Group,
        value_data_type: _ValueDataType,
    ) -> StrKeyMapping:
        """Read the numerical or string values from the HDF group.

        The HDF groups in the database use a naming convention when they are stored,
        array groups have the name `"arr_{index}"`, and string groups have the name
        `"str_{index}"`.

        Args:
            index: The index in which the values are stored.
            keys: The names of the variables to read.
            values_group: The HDF group containing the values.
            value_data_type: Whether the values are arrays or strings.

        Returns:
            A dictionary of variable names and their corresponding values if they exist.
            Otherwise, return an empty dictionary.
        """
        group_name = f"{value_data_type}_{index}"
        if group_name in values_group:
            kwargs = {"dtype": str_}
            cast = _cast
            if value_data_type == HDFDatabase._ValueDataType.ARR:
                kwargs = {}
            elif (
                values_group[group_name].attrs["str_type"]
                == HDFDatabase._StringDataType.STR
            ):
                cast = str
            return {
                keys[int(k)]: cast(array(v, **kwargs))
                for k, v in values_group[group_name].items()
            }

        return {}

    def clear_pending_arrays(self) -> None:
        """Forget the arrays recorded for later exporting to disk."""
        group_index = self.__group_index
        if group_index is not None:
            group_index.pending_arrays.clear()

    def add_pending_array(self, data: HashableNdarray) -> None:
        """Record an array for later exporting to disk.

        Args:
            data: The data to be exported.
        """
        group_index = self.__group_index
        if group_index is None:
            return

        data_hash = hash(data)
        existing_array = group_index.pending_arrays.get(data_hash)
        if existing_array is None or not array_equal(
            data.wrapped_array, existing_array.wrapped_array
        ):
            # A pending array may outlive the store() call that created it
            # (until the next to_group()), so it must not alias a caller-owned,
            # potentially mutable array.
            data.copy_wrapped_array()
            group_index.pending_arrays[data_hash] = data
