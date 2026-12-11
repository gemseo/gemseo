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
"""Masks of a vector made of named variables, for any set of names and sizes."""

from __future__ import annotations

from typing import TYPE_CHECKING

from numpy import arange
from numpy import empty
from numpy import zeros
from scipy.sparse import block_array
from scipy.sparse import csr_array

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Mapping
    from collections.abc import Sequence

    from numpy import ndarray
    from scipy.sparse import coo_array


def get_name_to_indices(
    names: Iterable[str], name_to_size: Mapping[str, int]
) -> dict[str, tuple[int, int, int]]:
    """Return the indices of the components of the variables in a vector.

    Args:
        names: The names of the variables, in the order of the vector.
        name_to_size: The sizes of the variables.

    Returns:
        For each variable,
        a 3-length tuple
        whose first dimensions are its first and last indices in the vector
        and last dimension is its size.
    """
    start = end = 0
    name_to_indices = {}
    for name in names:
        size = name_to_size[name]
        end += size
        name_to_indices[name] = (start, end, size)
        start = end

    return name_to_indices


def get_mask(
    names: Iterable[str],
    all_names: Iterable[str],
    name_to_size: Mapping[str, int],
) -> ndarray:
    """Return the indices of the components of some variables in a vector.

    The order of `names` can differ from the one of `all_names`:
    the indices follow the order of `names`.

    Args:
        names: The names of the kept variables.
        all_names: The names of the variables of the vector, in the order of the vector.
        name_to_size: The sizes of the variables.

    Returns:
        The indices of the components of the kept variables.

    Raises:
        ValueError: When a name of `names` is not in `all_names`.
    """
    names = tuple(names)
    all_names = tuple(all_names)
    total_size = sum(name_to_size[name] for name in names)
    indices = get_name_to_indices(all_names, name_to_size)
    mask = empty(total_size, dtype="int")
    i_masked_min = i_masked_max = 0
    try:
        for key in names:
            i_min, i_max, loc_size = indices[key]
            i_masked_max += loc_size
            mask[i_masked_min:i_masked_max] = arange(i_min, i_max)
            i_masked_min = i_masked_max
    except KeyError as err:
        msg = (
            f"The name {err} of the kept variables {names} "
            f"is not in the names of the vector {all_names}."
        )
        raise ValueError(msg) from err

    return mask


def unmask(
    names: Iterable[str],
    x_masked: ndarray,
    all_names: Iterable[str],
    name_to_size: Mapping[str, int],
    n_samples: int = 1,
) -> ndarray | coo_array | csr_array:
    """Unmask a vector or matrix from names, with respect to other names.

    The order of `names` can differ from the one of `all_names`:
    the components are put back in the order of `all_names`.

    Args:
        names: The names of the variables
            whose values come from `x_masked` (the other are zeros).
        x_masked: The vector or matrix to unmask.
        all_names: The names of the variables
            whose values the full array will concatenate.
        name_to_size: The sizes of the variables.
        n_samples: The number of samples.
            It is only used when no variable is masking,
            as `x_masked` then has no column to tell it.

    Returns:
        The unmasked vector or matrix.
        A sparse array when `x_masked` concatenates several samples:
        a `coo_array`,
        or a `csr_array` when no variable is masking.
        Otherwise, a NumPy array.
    """
    names = tuple(names)
    all_names = tuple(all_names)
    mask_size = sum(name_to_size[name] for name in names)
    if not mask_size:
        # Nothing to unmask: the full array is made of zeros,
        # with the layout of the other cases, one block of columns per sample.
        full_size = sum(name_to_size[name] for name in all_names)
        if n_samples > 1:
            return csr_array((x_masked.shape[0], n_samples * full_size))

        return zeros((*x_masked.shape[:-1], full_size), dtype=x_masked.dtype)

    if (n_samples := x_masked.shape[-1] // mask_size) == 1:
        return _unmask_one_sample(x_masked, names, all_names, name_to_size)

    return _unmask_several_samples(
        x_masked, names, all_names, name_to_size, mask_size, n_samples
    )


def _unmask_one_sample(
    x_masked: ndarray,
    names: Sequence[str],
    all_names: Sequence[str],
    name_to_size: Mapping[str, int],
) -> ndarray:
    """Unmask a vector or matrix when there is only one sample.

    Args:
        x_masked: The array to unmask.
        names: The names of the variables to unmask.
        all_names: All the variable names.
        name_to_size: The sizes of the variables.

    Returns:
        The unmasked array.
    """
    x_unmasked = zeros(
        (
            *x_masked.shape[:-1],
            sum(name_to_size[name] for name in all_names),
        ),
        dtype=x_masked.dtype,
    )
    indices = get_name_to_indices(all_names, name_to_size)
    masked_position = 0
    for name in names:
        unmasked_position, _, size = indices[name]
        x_unmasked[..., unmasked_position : unmasked_position + size] = x_masked[
            ..., masked_position : masked_position + size
        ]
        masked_position += size

    return x_unmasked


def _unmask_several_samples(
    x_masked: ndarray,
    names: Sequence[str],
    all_names: Sequence[str],
    name_to_size: Mapping[str, int],
    mask_size: int,
    n_samples: int,
) -> coo_array:
    """Unmask a matrix when there are several samples.

    Args:
        x_masked: The array to unmask.
        names: The names of the variables to unmask.
        all_names: All the variable names.
        name_to_size: The sizes of the variables.
        mask_size: The size of the mask.
        n_samples: The number of samples.

    Returns:
        The unmasked array.
    """
    masked_position = 0
    name_to_index = {
        name: index for index, name in enumerate(all_names) if name in names
    }
    n_variables = len(all_names)
    arrays = [None] * n_samples * n_variables
    for name, variable_index in name_to_index.items():
        size = name_to_size[name]
        a = variable_index - n_variables
        b = masked_position - mask_size
        for _ in range(n_samples):
            a += n_variables
            b += mask_size
            arrays[a] = x_masked[..., b : b + size]

        masked_position += size

    return block_array([arrays])
