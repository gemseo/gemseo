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
from __future__ import annotations

from typing import Final

import pytest

from gemseo.uncertainty.reliability.elementary_event import ElementaryEvent
from gemseo.uncertainty.reliability.openturns._event_normalization import (
    check_thresholds,
)
from gemseo.uncertainty.reliability.openturns._event_normalization import (
    normalize_intersections,
)
from gemseo.uncertainty.reliability.threshold_comparator import ThresholdComparator
from gemseo.util.testing.helper import assert_exception

_h_gt_05: Final[ElementaryEvent] = ElementaryEvent(
    name="h", comparator=ThresholdComparator.GREATER, threshold=0.5
)
"""The elementary event h > 0.5."""

_h_ge_05: Final[ElementaryEvent] = ElementaryEvent(
    name="h", comparator=ThresholdComparator.GREATER_EQUAL, threshold=0.5
)
"""The elementary event h >= 0.5."""

_h_gt_07: Final[ElementaryEvent] = ElementaryEvent(
    name="h", comparator=ThresholdComparator.GREATER, threshold=0.7
)
"""The elementary event h > 0.7."""

_h_lt_02: Final[ElementaryEvent] = ElementaryEvent(
    name="h", comparator=ThresholdComparator.LESS, threshold=0.2
)
"""The elementary event h < 0.2."""

_h_lt_05: Final[ElementaryEvent] = ElementaryEvent(
    name="h", comparator=ThresholdComparator.LESS, threshold=0.5
)
"""The elementary event h < 0.5."""

_h_le_05: Final[ElementaryEvent] = ElementaryEvent(
    name="h", comparator=ThresholdComparator.LESS_EQUAL, threshold=0.5
)
"""The elementary event h <= 0.5."""

_g_gt_01: Final[ElementaryEvent] = ElementaryEvent(
    name="g", comparator=ThresholdComparator.GREATER, threshold=0.1
)
"""The elementary event g > 0.1."""

_g_gt_03: Final[ElementaryEvent] = ElementaryEvent(
    name="g", comparator=ThresholdComparator.GREATER, threshold=0.3
)
"""The elementary event g > 0.3."""


@pytest.mark.parametrize(
    ("intersections", "expected"),
    [
        (((_h_gt_05, _h_gt_07),), ((_h_gt_07,),)),
        (((_h_lt_05, _h_lt_02),), ((_h_lt_02,),)),
        (((_h_ge_05, _h_gt_05),), ((_h_gt_05,),)),
        (((_h_le_05, _h_lt_05),), ((_h_lt_05,),)),
        (((_h_gt_05, _h_lt_05),), ((_h_gt_05, _h_lt_05),)),
        (((_h_gt_05, _g_gt_03),), ((_h_gt_05, _g_gt_03),)),
        (
            ((_h_gt_07, _g_gt_03), (_h_gt_05, _g_gt_01)),
            ((_h_gt_05, _g_gt_01),),
        ),
        (
            ((_h_gt_05, _g_gt_01), (_h_gt_07, _g_gt_03)),
            ((_h_gt_05, _g_gt_01),),
        ),
        (
            ((_h_gt_05, _g_gt_01), (_g_gt_01, _h_gt_05)),
            ((_h_gt_05, _g_gt_01),),
        ),
        (
            ((_h_gt_05, _g_gt_03), (_h_gt_07, _g_gt_01)),
            ((_h_gt_05, _g_gt_03), (_h_gt_07, _g_gt_01)),
        ),
    ],
    ids=[
        "largest_greater_threshold_kept",
        "smallest_less_threshold_kept",
        "strict_greater_kept_on_tie",
        "strict_less_kept_on_tie",
        "interval_kept",
        "different_variables_kept",
        "intersection_absorbed_by_next_dropped",
        "intersection_absorbed_by_previous_dropped",
        "equal_intersection_deduplicated",
        "overlapping_intersections_kept",
    ],
)
def test_normalize_intersections(intersections, expected):
    """Check the normalization of the intersections of an event."""
    assert normalize_intersections(intersections) == expected


@pytest.mark.parametrize(
    "intersections",
    [
        [[_h_gt_05, _g_gt_01]],
        [[_h_gt_05], [_g_gt_01]],
        [[_h_gt_05], [_h_lt_02]],
        [[_h_gt_05], [_h_ge_05]],
    ],
    ids=[
        "single_intersection",
        "different_variables",
        "opposite_directions",
        "same_threshold_strict_and_non_strict",
    ],
)
def test_check_thresholds_accepts(intersections):
    """Check that intersections SystemFORM can handle are accepted."""
    check_thresholds("a", intersections)


@pytest.mark.parametrize(
    "intersections",
    [
        [[_h_gt_05, _g_gt_03], [_h_gt_07, _g_gt_01]],
        [[_h_gt_05, _g_gt_03], [_h_lt_02, _g_gt_01]],
        [[_h_ge_05, _g_gt_03], [_h_le_05, _g_gt_01]],
    ],
    ids=["overlapping", "disjoint", "disjoint_at_closed_tie"],
)
def test_check_thresholds_raises(intersections, snapshot):
    """Check the error raised when intersections bound a variable differently."""
    with assert_exception(ValueError, snapshot):
        check_thresholds("a", intersections)
