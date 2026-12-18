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
"""Backup settings."""

from __future__ import annotations

from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from typing import Final
from typing import Self

from pydantic import BaseModel
from pydantic import Field
from pydantic import field_validator
from pydantic import model_validator

if TYPE_CHECKING:
    from gemseo.util.typing import StrPath


class BackupSettings(BaseModel, extra="forbid", validate_default=True):
    """The settings of the backup file to store the evaluations.

    When the file exists, either `erase` or `load` must be `True`.
    """

    file_path: Path = Field(
        default="backup.h5",
        description="The path of the backup file, an HDF5 file. "
        "When the file exists, either `erase` or `load` must be `True`.",
    )

    at_each_iteration: bool = Field(
        default=False,
        description="Whether the backup file is updated at every"
        " iteration of the optimization.",
    )

    at_each_function_call: bool = Field(
        default=True,
        description="Whether the backup is updated at every function call.",
    )

    erase: bool = Field(
        default=False,
        description="Whether the backup file is erased before the first evaluation. "
        "When the file exists, either `erase` or `load` must be `True`.",
    )

    load: bool = Field(
        default=False,
        description="Whether the backup file is loaded before the first evaluation, "
        "useful after a crash. "
        "When the file exists, either `erase` or `load` must be `True`.",
    )

    @field_validator("file_path", mode="before")
    @classmethod
    def __check_file_path(cls, value: Any) -> Any:
        # Checked before the coercion,
        # which turns an empty string into the current directory.
        if isinstance(value, (str, PathLike)):
            _check_backup_file_path(value)
        return value

    @model_validator(mode="after")
    def __check_erase_and_load(self) -> Self:
        # Whether the file exists is not checked,
        # so that the settings are valid or not whatever the file system.
        if self.erase and self.load:
            raise ValueError(_erase_and_load_message)

        return self

    def _check_existing_file(self) -> None:
        """Check that the backup file can be set.

        Appending the evaluations of a run to an existing backup file
        would mix them with the ones of the file.
        Hence, an existing file must be either erased or loaded.

        This check is not a validator
        because a settings object can be reused after a first run
        has created the file;
        hence, it must run when the backup is set.

        Raises:
            ValueError: When the backup file exists
                and `erase` and `load` are both `False`.
        """
        if self.file_path.exists() and not self.erase and not self.load:
            msg = (
                f"The backup file '{self.file_path}' already exists; "
                "set 'erase' to True to overwrite it "
                "or 'load' to True to reuse its evaluations."
            )
            raise ValueError(msg)


_erase_and_load_message: Final[str] = (
    "The backup file cannot be both erased and loaded; set 'erase' or 'load' to False."
)
"""The message of the error raised when erasing and loading a backup file."""


def _check_backup_file_path(file_path: StrPath) -> None:
    """Check that a backup file path designates a file.

    Args:
        file_path: The backup file path.

    Raises:
        ValueError: When the backup file path is empty or is a directory.
    """
    # An empty string is checked before its conversion to a path,
    # which turns it into the current directory.
    if file_path == "":
        msg = "The backup file path is empty; expected the path of a file."
        raise ValueError(msg)

    if Path(file_path).is_dir():
        msg = (
            f"The backup file path '{file_path}' is a directory; "
            "expected the path of a file."
        )
        raise ValueError(msg)
