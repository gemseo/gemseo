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
"""Normalization of an event before building its OpenTURNS event.

`ot.SystemFORM` computes the probability of a union of intersections
with the inclusion-exclusion principle.
When two elementary events bound the same variable in the same direction
with different thresholds,
some terms of this principle intersect perfectly correlated limit states,
whose probability OpenTURNS computes wrongly,
so the probability of the event is wrong too (#2021).
The normalization removes these redundant elementary events
when the event remains equivalent,
and the check rejects the events where it cannot.
A variable of interest is identified by the function evaluating it,
as the OpenTURNS threshold events are,
or by its name when no function is bound,
so two elementary events with different names bound to one function
bound the same variable.
"""

from __future__ import annotations

from itertools import combinations
from typing import TYPE_CHECKING
from typing import Final

from gemseo.uncertainty.reliability.threshold_comparator import ThresholdComparator

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Iterable

    from gemseo.core.function.array_function import ArrayFunction
    from gemseo.uncertainty.reliability.elementary_event import ElementaryEvent

greater_comparators: Final[frozenset[ThresholdComparator]] = frozenset({
    ThresholdComparator.GREATER,
    ThresholdComparator.GREATER_EQUAL,
})
"""The comparators bounding the variable of interest from below."""

_strict_comparators: Final[frozenset[ThresholdComparator]] = frozenset({
    ThresholdComparator.GREATER,
    ThresholdComparator.LESS,
})
"""The strict comparators."""


def _get_bound_key(
    elementary_event: ElementaryEvent,
) -> tuple[ArrayFunction | str, bool]:
    """Return the variable and the direction bounded by an elementary event.

    Args:
        elementary_event: The elementary event.

    Returns:
        The function evaluating the variable of interest,
        or its name when no function is bound,
        and whether the elementary event bounds it from below.
    """
    function = elementary_event.function
    return (
        function if function is not None else elementary_event.name,
        elementary_event.comparator in greater_comparators,
    )


def _get_strictness(elementary_event: ElementaryEvent) -> tuple[float, bool]:
    """Return the strictness of an elementary event in its direction.

    Of two elementary events bounding the same variable in the same direction,
    the stricter one has the greater strictness,
    i.e. the larger threshold when bounding from below,
    the smaller one when bounding from above,
    and the strict comparator on equal thresholds.

    Args:
        elementary_event: The elementary event.

    Returns:
        The strictness of the elementary event.
    """
    threshold = elementary_event.threshold
    return (
        threshold if elementary_event.comparator in greater_comparators else -threshold,
        elementary_event.comparator in _strict_comparators,
    )


def _implies(event: ElementaryEvent, other_event: ElementaryEvent) -> bool:
    """Check whether an elementary event implies another one.

    The comparators are ignored,
    as a strict and a non-strict elementary event with the same threshold
    differ only by an event of probability zero.

    Args:
        event: The elementary event.
        other_event: The other elementary event.

    Returns:
        Whether the elementary event implies the other one
        up to an event of probability zero.
    """
    return _get_bound_key(event) == _get_bound_key(other_event) and (
        _get_strictness(event)[0] >= _get_strictness(other_event)[0]
    )


def _contains(
    intersection: Iterable[ElementaryEvent],
    other_intersection: Collection[ElementaryEvent],
) -> bool:
    """Check whether an intersection contains another one.

    Args:
        intersection: The elementary events of the intersection.
        other_intersection: The elementary events of the other intersection.

    Returns:
        Whether every elementary event of the intersection
        is implied by an elementary event of the other intersection.
    """
    return all(
        any(_implies(other_event, event) for other_event in other_intersection)
        for event in intersection
    )


def _tighten(intersection: Iterable[ElementaryEvent]) -> tuple[ElementaryEvent, ...]:
    """Keep the strictest elementary event per variable and direction.

    Args:
        intersection: The elementary events of an intersection.

    Returns:
        The strictest elementary event per variable and direction,
        in the order of the first elementary event of each variable and direction.
    """
    key_to_event: dict[tuple[ArrayFunction | str, bool], ElementaryEvent] = {}
    for event in intersection:
        key = _get_bound_key(event)
        if _get_strictness(event) > _get_strictness(
            key_to_event.setdefault(key, event)
        ):
            key_to_event[key] = event

    return tuple(key_to_event.values())


def normalize_intersections(
    intersections: Iterable[Iterable[ElementaryEvent]],
) -> tuple[tuple[ElementaryEvent, ...], ...]:
    """Normalize the intersections of an event.

    Within an intersection,
    only the strictest elementary event per variable and direction is kept,
    and elementary events of opposite directions on a variable are both kept.
    Across intersections,
    an intersection contained in another one is dropped,
    and of two equal intersections, the first one is kept.

    Args:
        intersections: The intersections of elementary events.

    Returns:
        The normalized intersections, equivalent to the original ones,
        in their original order.
    """
    tightened = tuple(_tighten(intersection) for intersection in intersections)
    return tuple(
        intersection
        for index, intersection in enumerate(tightened)
        if not any(
            other_index != index
            and _contains(other_intersection, intersection)
            and (other_index < index or not _contains(intersection, other_intersection))
            for other_index, other_intersection in enumerate(tightened)
        )
    )


def check_thresholds(
    event_name: str,
    intersections: Iterable[Collection[ElementaryEvent]],
) -> None:
    """Check that `ot.SystemFORM` can compute the probability of an event.

    Its inclusion-exclusion principle intersects every pair of intersections,
    so two intersections must not bound a variable in the same direction
    with different thresholds.
    Equal thresholds with a strict and a non-strict comparator are not a problem,
    as their elementary events share one OpenTURNS threshold event.

    Args:
        event_name: The name of the event.
        intersections: The normalized intersections of the event.

    Raises:
        ValueError: When two intersections
            bound a variable in the same direction
            with different thresholds,
            which makes the correlation matrix of their limit states singular.
    """
    for intersection, other_intersection in combinations(intersections, 2):
        for event in intersection:
            for other_event in other_intersection:
                if (
                    _get_bound_key(event) == _get_bound_key(other_event)
                    and event.threshold != other_event.threshold
                ):
                    msg = (
                        "OpenTURNS cannot compute the probability "
                        f"of the event '{event_name}' with 'OT_SystemFORM': "
                        f"the elementary events '{event}' and '{other_event}' "
                        "bound the same variable in the same direction "
                        "in different intersections, "
                        "which makes the correlation matrix "
                        "of their linearized limit states singular; "
                        "use a sampling algorithm instead."
                    )
                    raise ValueError(msg)
