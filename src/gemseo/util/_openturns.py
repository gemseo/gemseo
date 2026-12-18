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
"""Utilities for OpenTURNS."""

from __future__ import annotations

from contextlib import contextmanager
from types import MappingProxyType
from typing import TYPE_CHECKING
from typing import Final
from typing import TypeAlias

from openturns import Log
from openturns import ResourceMap

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Generator
    from collections.abc import Mapping

ResourceMapValue: TypeAlias = str | float | bool
"""The type of a value of the `ResourceMap` of OpenTURNS."""

_type_to_getter: Final[Mapping[str, Callable[[str], ResourceMapValue]]] = (
    MappingProxyType({
        "str": ResourceMap.GetAsString,
        "float": ResourceMap.GetAsScalar,
        "int": ResourceMap.GetAsUnsignedInteger,
        "bool": ResourceMap.GetAsBool,
    })
)
"""The map from the type of a `ResourceMap` key to the getter of its value."""

_type_to_setter: Final[Mapping[str, Callable[[str, ResourceMapValue], None]]] = (
    MappingProxyType({
        "str": ResourceMap.SetAsString,
        "float": ResourceMap.SetAsScalar,
        "int": ResourceMap.SetAsUnsignedInteger,
        "bool": ResourceMap.SetAsBool,
    })
)
"""The map from the type of a `ResourceMap` key to the setter of its value."""


@contextmanager
def set_resource_map(
    settings: Mapping[str, ResourceMapValue],
) -> Generator[None, None, None]:
    """Set OpenTURNS `ResourceMap` entries temporarily.

    The getter and the setter of each key are chosen
    from the type that OpenTURNS stores for this key,
    not from the Python type of its value.
    The previous values are restored on exit,
    even if an exception is raised.

    Args:
        settings: The values of the `ResourceMap` keys.

    Yields:
        Nothing;
        the entries are set while the context is active.

    Raises:
        RuntimeError: If a key is missing in the `ResourceMap`.
    """
    key_to_type = {key: ResourceMap.GetType(key) for key in settings}
    previous_settings = {
        key: _type_to_getter[key_type](key) for key, key_type in key_to_type.items()
    }
    try:
        _update_resource_map(settings, key_to_type)
        yield
    finally:
        _update_resource_map(previous_settings, key_to_type)


def _update_resource_map(
    settings: Mapping[str, ResourceMapValue], key_to_type: Mapping[str, str]
) -> None:
    """Update OpenTURNS `ResourceMap` entries.

    Args:
        settings: The values of the `ResourceMap` keys.
        key_to_type: The map from the keys to their `ResourceMap` types.
    """
    for key, value in settings.items():
        _type_to_setter[key_to_type[key]](key, value)


@contextmanager
def hide_log() -> Generator[None, None, None]:
    """Hide the OpenTURNS log temporarily.

    The previous log flags are restored on exit,
    even if an exception is raised.

    Yields:
        Nothing;
        the log is hidden while the context is active.
    """
    log_flags = Log.Flags()
    Log.Show(Log.NONE)
    try:
        yield
    finally:
        Log.Show(log_flags)
