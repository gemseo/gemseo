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
"""Tests for the helper functions for HDF5 data."""

from __future__ import annotations

import h5py
import pytest

from gemseo.util.hdf5 import open_hdf5_node


@pytest.mark.parametrize(
    ("node_path", "expected_name"),
    [("", "/"), ("a/b", "/a/b")],
    ids=["root", "node"],
)
def test_open_hdf5_node_yields_group(tmp_wd, node_path, expected_name) -> None:
    """Check that the root is yielded without node path and the node otherwise."""
    with open_hdf5_node("file.h5", False, node_path) as group:
        assert group.name == expected_name
        group.create_dataset("data", data=[1.0])

    with h5py.File("file.h5") as h5file:
        assert "data" in h5file[expected_name]


def test_open_hdf5_node_closes_file(tmp_wd) -> None:
    """Check that the file is closed when leaving the context."""
    with open_hdf5_node("file.h5") as group:
        file_id = group.file.id

    assert not file_id.valid


@pytest.mark.parametrize("append", [False, True], ids=["truncate", "append"])
def test_open_hdf5_node_existing_file(tmp_wd, append) -> None:
    """Check that an existing file is truncated unless it is appended."""
    with h5py.File("file.h5", "w") as h5file:
        h5file.create_dataset("old", data=[1.0])

    with open_hdf5_node("file.h5", append):
        pass

    with h5py.File("file.h5") as h5file:
        assert ("old" in h5file) is append
