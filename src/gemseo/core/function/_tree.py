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
"""Walk through the functions a function is built from."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from gemseo.core.function.array_function import ArrayFunction


def _get_nodes(function: ArrayFunction) -> tuple[ArrayFunction, ...] | None:
    """Return the functions a function is built from, itself included.

    The walk follows the attribute
    `gemseo.core.function.array_function.ArrayFunction._operands`
    of the functions, depth first,
    the operands of a function being walked in their order.
    The order of the functions is the one of their first visit.
    With an operand shared by several functions,
    a function can therefore come after one of its operands.

    Args:
        function: The function to walk through.

    Returns:
        The functions of the tree, each once (by identity),
        in the order of their first visit,
        or `None` as soon as a function has an unknown structure,
        i.e. its
        `gemseo.core.function.array_function.ArrayFunction._operands`
        is `None`.
    """
    nodes = []
    stack = [function]
    visited = set()
    while stack:
        node = stack.pop()
        if id(node) in visited:
            continue

        visited.add(id(node))
        operands = node._operands
        if operands is None:
            return None

        nodes.append(node)
        stack.extend(reversed(operands))

    return tuple(nodes)


def _get_leaves(function: ArrayFunction) -> tuple[ArrayFunction, ...] | None:
    """Return the leaves of the tree of functions a function is built from.

    A leaf is a function that is not built from other functions,
    i.e. its `gemseo.core.function.array_function.ArrayFunction._operands`
    is an empty tuple.

    Args:
        function: The function to walk through.

    Returns:
        The leaves, each once (by identity), in the order of the walk,
        or `None` as soon as a function has an unknown structure.
    """
    nodes = _get_nodes(function)
    if nodes is None:
        return None

    return tuple(node for node in nodes if not node._operands)
