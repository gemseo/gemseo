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
#    INITIAL AUTHORS - initial API and implementation and/or initial
#                         documentation
#        :author: Francois Gallard
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
"""The data conversion processors."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING

from numpy import array
from numpy import complex128

from gemseo.util.metaclass import ABCGoogleDocstringInheritanceMeta

if TYPE_CHECKING:
    from collections.abc import Mapping

    from gemseo.core.derivative.jacobian_operator import JacobianOperator
    from gemseo.util.typing import JacobianData
    from gemseo.util.typing import MutableStrKeyMapping
    from gemseo.util.typing import SparseOrDenseRealArray
    from gemseo.util.typing import StrKeyMapping


class DataProcessor(metaclass=ABCGoogleDocstringInheritanceMeta):
    """Base class for pre- and post-processing data.

    This is useful to cast the data types, since the GEMSEO kernel only handles numpy
    arrays, and interfaces to disciplinary tools, workflow engines or environment can
    require different types.
    """

    @abstractmethod
    def pre_process_data(self, data: StrKeyMapping) -> MutableStrKeyMapping:
        """Pre-process data.

        Args:
            data: The data to process.

        Returns:
            The processed data.
        """

    # TODO: post_process shall only take care of the output data, the input data
    # shall be restored from the original data passed to pre_process.
    @abstractmethod
    def post_process_data(self, data: StrKeyMapping) -> MutableStrKeyMapping:
        """Execute a post-processing of the output data.

        Args:
            data: The data to process.

        Returns:
            The processed data.
        """


class FloatDataProcessor(DataProcessor):
    """A data preprocessor that converts all scalar input data to floats.

    It converts all discipline output data to numpy arrays
    """

    def pre_process_data(self, data: StrKeyMapping) -> MutableStrKeyMapping:  # noqa: D102
        processed_data = dict(data)
        for key, val in data.items():
            if len(val) == 1:
                processed_data[key] = float(val[0])
            else:
                processed_data[key] = [float(val_i) for val_i in val]
        return processed_data

    def post_process_data(self, data: StrKeyMapping) -> MutableStrKeyMapping:  # noqa: D102
        processed_data = dict(data)
        for key, val in data.items():
            if not hasattr(val, "__len__"):
                processed_data[key] = array([val])
            else:
                processed_data[key] = array(val)
        return processed_data


class ComplexDataProcessor(DataProcessor):
    """Data preprocessor to convert complex arrays to float arrays back and forth."""

    def pre_process_data(self, data: StrKeyMapping) -> MutableStrKeyMapping:  # noqa: D102
        processed_data = dict(data)
        for key, val in data.items():
            processed_data[key] = array(val.real)
        return processed_data

    def post_process_data(self, data: StrKeyMapping) -> MutableStrKeyMapping:  # noqa: D102
        processed_data = dict(data)
        for key, val in data.items():
            processed_data[key] = array(val, dtype=complex128)
        return processed_data


class NameMapping(DataProcessor):
    """A data preprocessor to map process level names to local discipline names."""

    __input_mapping: Mapping[str, str]
    """The input mapping structure as `{global_input_name: local_input_name}`."""

    __output_mapping: Mapping[str, str]
    """The output mapping structure as `{global_output_name: local_output_name}`."""

    __reverse_input_mapping: Mapping[str, str]
    """The reverse input mapping structure
    as `{local_input_name: global_input_name}`."""

    __reverse_output_mapping: Mapping[str, str]
    """The reverse output mapping structure
    as `{local_output_name: global_output_name}`."""

    __data_processor: DataProcessor | None
    """The data processor applied to the data with the local names, if any."""

    def __init__(
        self,
        input_mapping: Mapping[str, str],
        output_mapping: Mapping[str, str],
        data_processor: DataProcessor | None = None,
    ) -> None:
        """
        Args:
            input_mapping: The mapping from a global input name to a local input name.
                A local input name is the name of a data provided to
                `gemseo.core.discipline.discipline.Discipline._run()`.
                By default, the global input name is the local input name.
            output_mapping: The mapping from a global output name
                to a local output name.
                A local output name is the name of a data returned by
                `gemseo.core.discipline.discipline.Discipline._run()`.
                By default, the global output name is the local output name.
            data_processor: The data processor
                applied to the input data after their renaming
                and to the output data before their renaming,
                i.e. to the data with the local names.
                If `None`, the data are only renamed.
        """  # noqa: D205, D212, D415
        super().__init__()
        self.__input_mapping = input_mapping
        self.__output_mapping = output_mapping
        self.__data_processor = data_processor
        self.__reverse_input_mapping = {
            local_key: global_key for global_key, local_key in input_mapping.items()
        }
        self.__reverse_output_mapping = {
            local_key: global_key for global_key, local_key in output_mapping.items()
        }

    @property
    def input_mapping(self) -> Mapping[str, str]:
        """The mapping from a global input name to a local input name."""
        return self.__input_mapping

    @property
    def output_mapping(self) -> Mapping[str, str]:
        """The mapping from a global output name to a local output name."""
        return self.__output_mapping

    @property
    def data_processor(self) -> DataProcessor | None:
        """The data processor applied to the data with the local names, if any."""
        return self.__data_processor

    def pre_process_data(self, data: StrKeyMapping) -> MutableStrKeyMapping:  # noqa: D102
        get_local_name = self.__input_mapping.get
        local_data = {
            get_local_name(global_key, global_key): value
            for global_key, value in data.items()
        }
        if self.__data_processor is None:
            return local_data

        return self.__data_processor.pre_process_data(local_data)

    def post_process_data(self, data: StrKeyMapping) -> MutableStrKeyMapping:  # noqa: D102
        if self.__data_processor is not None:
            data = self.__data_processor.post_process_data(data)

        get_global_name = self.__reverse_output_mapping.get
        return {
            get_global_name(local_key, local_key): value
            for local_key, value in data.items()
        }

    def globalize_jacobian(
        self, jacobian: JacobianData
    ) -> dict[str, dict[str, SparseOrDenseRealArray | JacobianOperator]]:
        """Replace the local names of a Jacobian by the global ones.

        Args:
            jacobian: The Jacobian whose names are the local ones.

        Returns:
            The Jacobian whose names are the global ones.
        """
        get_global_input_name = self.__reverse_input_mapping.get
        get_global_output_name = self.__reverse_output_mapping.get
        return {
            get_global_output_name(output_name, output_name): {
                get_global_input_name(input_name, input_name): value
                for input_name, value in input_name_to_value.items()
            }
            for output_name, input_name_to_value in jacobian.items()
        }
