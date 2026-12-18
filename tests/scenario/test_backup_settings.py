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
"""Tests for the backup settings."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from gemseo.scenario import BackupSettings
from gemseo.util.testing.helper import assert_exception


@pytest.mark.parametrize(
    "kwargs", [{"at_each_iterations": True}, {"plot": True}], ids=["typo", "plot"]
)
def test_unknown_setting(kwargs, snapshot):
    """Verify that an unknown setting name raises instead of being ignored."""
    with assert_exception(ValidationError, snapshot):
        BackupSettings(file_path="backup.h5", **kwargs)


def test_erase_and_load(tmp_wd, snapshot):
    """Verify that erasing and loading are exclusive, even without a backup file."""
    assert not (tmp_wd / "backup.h5").exists()
    with assert_exception(ValidationError, snapshot):
        BackupSettings(file_path="backup.h5", erase=True, load=True)


@pytest.mark.parametrize(
    "file_path",
    ["", ".", "foo", 1],
    ids=["empty", "current_directory", "directory", "not_a_path"],
)
def test_file_path_not_a_file(file_path, tmp_wd, snapshot):
    """Verify that a file path designating no file is rejected."""
    (tmp_wd / "foo").mkdir()
    with assert_exception(ValidationError, snapshot):
        BackupSettings(file_path=file_path)


@pytest.mark.parametrize(
    ("exists", "erase", "load"),
    [(False, False, False), (True, True, False), (True, False, True)],
    ids=["absent", "erase", "load"],
)
def test_check_existing_file(exists, erase, load, tmp_wd):
    """Verify that a backup file can be set when absent, erased or loaded."""
    file_path = tmp_wd / "backup.h5"
    if exists:
        file_path.touch()

    settings = BackupSettings(file_path=file_path.name, erase=erase, load=load)
    settings._check_existing_file()


def test_check_existing_file_error(tmp_wd, snapshot):
    """Verify that an existing file must be erased or loaded."""
    (tmp_wd / "backup.h5").touch()
    settings = BackupSettings(file_path="backup.h5")
    with assert_exception(ValueError, snapshot):
        settings._check_existing_file()
