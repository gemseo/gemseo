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

"""Tests for the masks of vectors made of named variables."""

from __future__ import annotations

from operator import methodcaller
from typing import Final

import pytest
from numpy import arange
from numpy import array
from numpy import asarray
from numpy import zeros
from numpy.testing import assert_array_equal
from scipy.sparse import csr_array
from scipy.sparse import issparse

from gemseo.core.function._mask import get_mask
from gemseo.core.function._mask import get_name_to_indices
from gemseo.core.function._mask import unmask
from gemseo.util.testing.helper import assert_exception

_name_to_size: Final[dict[str, int]] = {"a": 2, "b": 1, "c": 3}
"""The sizes of the variables."""

_all_names: Final[tuple[str, ...]] = ("a", "b", "c")
"""The names of the variables, in the order of the vector."""


def test_get_name_to_indices() -> None:
    """Check the indices of the variables in the vector."""
    assert get_name_to_indices(("c", "a"), _name_to_size) == {
        "c": (0, 3, 3),
        "a": (3, 5, 2),
    }


@pytest.mark.parametrize(
    ("names", "all_names", "expected"),
    [
        pytest.param(_all_names, _all_names, [0, 1, 2, 3, 4, 5], id="all"),
        pytest.param(("b",), _all_names, [2], id="subset"),
        pytest.param(("c", "a"), _all_names, [3, 4, 5, 0, 1], id="reordered"),
        pytest.param(("a", "c"), ("c", "a"), [3, 4, 0, 1, 2], id="other-layout"),
        pytest.param((), _all_names, [], id="no-name"),
    ],
)
def test_get_mask(names, all_names, expected) -> None:
    """Check the indices of the components of some variables in a vector."""
    mask = get_mask(names, all_names, _name_to_size)
    assert mask.dtype.kind == "i"
    assert_array_equal(mask, expected)


def test_get_mask_generator() -> None:
    """Check the indices of the components of variables given by a generator."""
    mask = get_mask((name for name in ("c", "a")), _all_names, _name_to_size)
    assert_array_equal(mask, [3, 4, 5, 0, 1])


def test_get_mask_unknown_name(snapshot) -> None:
    """Check the error raised for a name that is not in the vector."""
    with assert_exception(ValueError, snapshot):
        get_mask(("a", "c"), ("a", "b"), _name_to_size)


@pytest.mark.parametrize(
    ("names", "x_masked", "expected"),
    [
        pytest.param(
            ("a", "c"),
            array([1.0, 2.0, 3.0, 4.0, 5.0]),
            [1.0, 2.0, 0.0, 3.0, 4.0, 5.0],
            id="vector",
        ),
        pytest.param(
            ("c", "a"),
            array([3.0, 4.0, 5.0, 1.0, 2.0]),
            [1.0, 2.0, 0.0, 3.0, 4.0, 5.0],
            id="swapped-vector",
        ),
        pytest.param(
            ("b",),
            array([[1.0], [2.0]]),
            [[0.0, 0.0, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0, 0.0, 0.0]],
            id="matrix",
        ),
    ],
)
def test_unmask_one_sample(names, x_masked, expected) -> None:
    """Check the unmasking of a vector and of a matrix with one sample."""
    unmasked = unmask(names, x_masked, _all_names, _name_to_size)
    assert unmasked.dtype == x_masked.dtype
    assert_array_equal(unmasked, expected)


def test_unmask_several_samples() -> None:
    """Check the unmasking of a matrix concatenating several samples."""
    x_masked = arange(12.0)
    unmasked = unmask(_all_names, x_masked, _all_names, _name_to_size)
    assert issparse(unmasked)
    assert_array_equal(unmasked.toarray(), [x_masked])


@pytest.mark.parametrize(
    ("x_masked", "to_dense", "expected"),
    [
        pytest.param(arange(6.0), asarray, arange(6.0), id="one-sample"),
        pytest.param(
            arange(12.0), methodcaller("toarray"), [arange(12.0)], id="several-samples"
        ),
    ],
)
def test_unmask_iterator(x_masked, to_dense, expected) -> None:
    """Check the unmasking with respect to an iterator of names."""
    unmasked = unmask(iter(_all_names), x_masked, iter(_all_names), _name_to_size)
    assert_array_equal(to_dense(unmasked), expected)


def test_unmask_nothing_one_sample() -> None:
    """Check the unmasking of one sample when no variable is masking."""
    unmasked = unmask((), zeros((2, 0)), _all_names, _name_to_size)
    assert_array_equal(unmasked, zeros((2, 6)), strict=True)


def test_unmask_nothing_several_samples() -> None:
    """Check the unmasking of several samples when no variable is masking."""
    unmasked = unmask((), zeros((2, 0)), _all_names, _name_to_size, 3)
    assert isinstance(unmasked, csr_array)
    assert_array_equal(unmasked.toarray(), zeros((2, 18)))
