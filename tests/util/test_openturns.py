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
"""Tests for the OpenTURNS utilities."""

from __future__ import annotations

import pytest
from openturns import Log
from openturns import ResourceMap

from gemseo.util._openturns import hide_log
from gemseo.util._openturns import set_resource_map

_string_key = "GaussianProcessFitter-LinearAlgebra"
_scalar_key = "HMatrix-AssemblyEpsilon"
_unsigned_integer_key = "LowDiscrepancySequence-ScramblingSeed"
_bool_key = "ChristoffelDistribution-ExactKn"


class _InterruptedError(Exception):
    """An error raised inside a context."""


@pytest.mark.parametrize(
    ("key", "getter", "value"),
    [
        (_string_key, ResourceMap.GetAsString, "HMAT"),
        (_scalar_key, ResourceMap.GetAsScalar, 0.5),
        (_unsigned_integer_key, ResourceMap.GetAsUnsignedInteger, 12345),
        (_bool_key, ResourceMap.GetAsBool, False),
    ],
    ids=["string", "scalar", "unsigned_integer", "bool"],
)
def test_set_resource_map_sets_and_restores(key, getter, value):
    """Check that the entries are set in the context and restored after."""
    previous_value = getter(key)
    assert previous_value != value

    with set_resource_map({key: value}):
        assert getter(key) == value

    assert getter(key) == previous_value


def test_set_resource_map_restores_on_exception():
    """Check that the entries are restored when an exception is raised."""
    previous_value = ResourceMap.GetAsScalar(_scalar_key)

    with pytest.raises(_InterruptedError), set_resource_map({_scalar_key: 0.5}):
        raise _InterruptedError

    assert ResourceMap.GetAsScalar(_scalar_key) == previous_value


def test_set_resource_map_unknown_key():
    """Check that an unknown key raises an error."""
    with (
        pytest.raises(RuntimeError, match="Key 'unknown' is missing"),
        set_resource_map({"unknown": 1.0}),
    ):
        pass


def test_hide_log_hides_and_restores():
    """Check that the log is hidden in the context and restored after."""
    initial_flags = Log.Flags()
    Log.Show(Log.ALL)
    try:
        flags = Log.Flags()
        with hide_log():
            assert Log.Flags() == Log.NONE

        assert Log.Flags() == flags
    finally:
        Log.Show(initial_flags)


def test_hide_log_restores_on_exception():
    """Check that the log is restored when an exception is raised."""
    initial_flags = Log.Flags()
    Log.Show(Log.ALL)
    try:
        flags = Log.Flags()
        with pytest.raises(_InterruptedError), hide_log():
            raise _InterruptedError

        assert Log.Flags() == flags
    finally:
        Log.Show(initial_flags)
