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

import pytest
from numpy.testing import assert_array_equal
from openturns import RandomGenerator
from openturns import ResourceMap

from gemseo.uncertainty._ot_random_generator import _is_initialized
from gemseo.uncertainty._ot_random_generator import preserve_random_generator_state

from .util import draw_uniform_samples


@pytest.mark.usefixtures("restore_random_generator")
def test_initialized_state() -> None:
    """Check that the state of a seeded generator is initialized."""
    RandomGenerator.SetSeed(1)
    assert _is_initialized(RandomGenerator.GetState())


def test_no_draw(used_random_generator) -> None:
    """Check that a context drawing no random number leaves the state unchanged."""
    state, expected = used_random_generator
    with preserve_random_generator_state():
        pass

    assert RandomGenerator.GetState() == state
    assert_array_equal(draw_uniform_samples(), expected)


def test_restore_state_on_exception(used_random_generator) -> None:
    """Check that the state is restored when an exception is raised in the context.

    The draws following the context are the ones following the state before it,
    as if the draws of the context had not happened.
    """
    _, expected = used_random_generator

    def draw_then_raise() -> None:
        """Draw random numbers inside the context, then raise an exception."""
        with preserve_random_generator_state():
            draw_uniform_samples()
            raise RuntimeError

    with pytest.raises(RuntimeError):
        draw_then_raise()

    assert_array_equal(draw_uniform_samples(), expected)


@pytest.mark.usefixtures("restore_random_generator")
def test_unused_generator_is_seeded_with_initial_seed(monkeypatch) -> None:
    """Check that an unused generator is seeded with the initial seed on exit.

    The generator of the current process is already used,
    so `_is_initialized` is patched to report its state as not initialized.
    The initial seed of the `ResourceMap` is set to a non-default value.
    """
    monkeypatch.setattr(
        "gemseo.uncertainty._ot_random_generator._is_initialized", lambda state: False
    )
    key = "RandomGenerator-InitialSeed"
    initial_seed = ResourceMap.GetAsUnsignedInteger(key)
    ResourceMap.SetAsUnsignedInteger(key, 42)
    try:
        RandomGenerator.SetSeed(42)
        expected = draw_uniform_samples()
        with preserve_random_generator_state():
            draw_uniform_samples()

        actual = draw_uniform_samples()
    finally:
        ResourceMap.SetAsUnsignedInteger(key, initial_seed)

    assert_array_equal(actual, expected)
