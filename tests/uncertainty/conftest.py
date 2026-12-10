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
"""Fixtures for the tests of the uncertainty package."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from openturns import RandomGenerator
from openturns import Uniform

from gemseo.uncertainty._ot_random_generator import preserve_random_generator_state

from .util import draw_uniform_samples

if TYPE_CHECKING:
    from collections.abc import Iterator

    from openturns import RandomGeneratorState

    from gemseo.util.typing import RealArray


@pytest.fixture
def restore_random_generator() -> Iterator[None]:
    """Restore the state of the OpenTURNS random generator after the test.

    The state of an unused generator cannot be restored,
    so the generator is then seeded with the initial seed of the `ResourceMap`,
    which gives the same state.
    """
    with preserve_random_generator_state():
        yield


@pytest.fixture
def used_random_generator(
    restore_random_generator: None,
) -> tuple[RandomGeneratorState, RealArray]:
    """Use the OpenTURNS random generator, then give its state and next samples.

    Returns:
        The state of the used generator
        and the samples drawn from this state
        with `draw_uniform_samples`;
        the generator is set back to this state.
    """
    RandomGenerator.SetSeed(3)
    Uniform(0.0, 1.0).getSample(10)
    state = RandomGenerator.GetState()
    expected = draw_uniform_samples()
    RandomGenerator.SetState(state)
    return state, expected
