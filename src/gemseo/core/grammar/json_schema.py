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
"""JSON schema handler."""

from __future__ import annotations

from abc import ABCMeta
from collections.abc import Generator
from collections.abc import MutableMapping
from contextlib import contextmanager
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar
from typing import TypedDict
from typing import cast

from genson import SchemaBuilder
from genson import SchemaNode
from genson.schema.builder import _MetaSchemaBuilder
from genson.schema.strategies import Number
from genson.schema.strategies import Object
from numpy import float64
from numpy import int64

from gemseo.core.grammar._util import not_in_the_grammar_message
from gemseo.util.typing import StrKeyMapping

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import NotRequired

    Property = TypedDict(  # noqa: UP013
        "Property",
        {"type": str, "items": NotRequired["Property"]},
        total=False,
    )

    Properties = dict[str, Property]

    Schema = TypedDict(  # noqa: UP013
        "Schema",
        {
            "properties": Properties,
            "type": str,
            "id": NotRequired[str],
            "required": NotRequired[list[str]],
            "$schema": str,
        },
        total=False,
    )

    Obj = StrKeyMapping

SchemaBuilderProperties = MutableMapping[str, SchemaNode]


class _MergeStrategy(Object):  # type: ignore[misc]
    """A genson strategy to either merge or update a schema.

    By default, genson merges nodes, the update is triggered via a class attribute.
    """

    # Do not merge the name and id properties.
    # The name of the class attribute is imposed by genson.
    KEYWORDS = (*Object.KEYWORDS, "name", "id")  # constant-name: imposed

    # TODO: this `update` flag is a class-level switch toggled by the context
    # manager `__handle_update` to drive the merge-vs-update behavior of every
    # `_MergeStrategy` and every `_SchemaNode` instance at once. Two grammars
    # being updated concurrently from different threads will corrupt each
    # other's state. Move the flag to instance state (or guard it with a lock)
    # before exposing grammar mutations to multithreaded callers.
    update: ClassVar[bool] = False
    """Whether to update or merge the schema."""

    @contextmanager
    def __handle_update(self) -> Generator[None, None, None]:
        """A context manager to handle the update vs merge."""
        # Pass the update switch to _SchemaNode.
        self.node_class.update = self.update
        yield  # noqa: RUF075
        # Reset to the merge behavior because _SchemaNode may be used by other instances
        # that should merge.
        self.node_class.update = False

    def add_schema(self, schema: StrKeyMapping) -> None:
        with self.__handle_update():
            super().add_schema(schema)

    def add_object(self, obj: StrKeyMapping) -> None:
        with self.__handle_update():
            super().add_object(obj)


class _SchemaNode(SchemaNode):  # type: ignore[misc]
    """Overload `add_schema()` and `add_object()` to allow updating.

    By default, genson merges nodes, the update is triggered via a class attribute.
    """

    # TODO: same thread-safety caveat as `_MergeStrategy.update` above.
    update: ClassVar[bool] = False
    """Whether to update or merge the schema."""

    def add_schema(self, schema: StrKeyMapping) -> None:
        self.__handle_update()
        super().add_schema(schema)

    def add_object(self, obj: Obj) -> None:
        self.__handle_update()
        super().add_object(obj)

    def __handle_update(self) -> None:
        """Handle the update or merge behavior.

        When updating, the already existing active strategies are removed such that only
        the last one added remains.
        """
        if self.update and self._active_strategies:
            self._active_strategies.clear()


class _MultipleMeta(ABCMeta, _MetaSchemaBuilder):  # type: ignore[misc]
    """Required metaclass for inheriting from multiple classes with metaclasses.

    Also fix the `NODE_CLASS` overloading because it does not use the `NODE_CLASS`
    passed to a class derived from `SchemaBuilder`.
    """

    def __init__(cls, name: str, bases: tuple[type], attrs: dict[str, Any]) -> None:
        super().__init__(name, bases, attrs)
        cls.NODE_CLASS = type(
            f"{name}SchemaNode", (_SchemaNode,), {"STRATEGIES": cls.STRATEGIES}
        )


class _Number(Number):  # type: ignore[misc]
    """A number strategy that handles numpy data."""

    # The name of the class attribute is imposed by genson.
    PYTHON_TYPES = (*Number.PYTHON_TYPES, float64, int64)  # constant-name: imposed


class MutableMappingSchemaBuilder(
    StrKeyMapping,
    SchemaBuilder,  # type: ignore[misc]
    metaclass=_MultipleMeta,
):
    """A mutable genson SchemaBuilder with a dictionary-like interface.

    The `SchemaBuilder` does not provide a way to mutate directly the properties
    of a schema (these are stored deeply). For ease of usage, this class brings the
    properties closer to the surface, and the mutability is only provided by the ability
    to delete a property.
    """

    # The names of these class attributes are imposed by genson.
    EXTRA_STRATEGIES = (_MergeStrategy, _Number)  # constant-name: imposed
    NODE_CLASS = _SchemaNode  # constant-name: imposed

    def __getitem__(self, key: str) -> SchemaNode:
        self.check_property_names(key)
        return self.properties[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.properties)

    def __len__(self) -> int:
        return len(self.properties)

    def __delitem__(self, key: str) -> None:
        del self.properties[key]

    @property
    def properties(self) -> SchemaBuilderProperties:
        """The properties."""
        try:
            return cast(
                "SchemaBuilderProperties",
                self._root_node._active_strategies[0]._properties,
            )
        except (AttributeError, IndexError):
            return {}

    @property
    def required(self) -> set[str]:
        """The required properties."""
        try:
            required = self._root_node._active_strategies[0]._required
        except (AttributeError, IndexError):
            return set()
        if required is None:
            return set()
        return cast("set[str]", required)

    def check_property_names(self, *names: str) -> None:
        """Check that the names are existing properties.

        Args:
            *names: The names to be checked.

        Raises:
            KeyError: If a name is not an existing property.
        """
        for name in names:
            if name not in self.properties:
                msg = not_in_the_grammar_message.format(name)
                raise KeyError(msg)

    def add_schema(self, schema: Schema, update: bool) -> None:
        """
        Args:
            update: Whether to update or merge the schema.
        """  # noqa: D205 D212 D415
        _MergeStrategy.update = update
        super().add_schema(schema)

    def add_object(self, obj: Obj, update: bool) -> None:
        """
        Args:
            update: Whether to update or merge the schema.
        """  # noqa: D205 D212 D415
        _MergeStrategy.update = update
        super().add_object(obj)
