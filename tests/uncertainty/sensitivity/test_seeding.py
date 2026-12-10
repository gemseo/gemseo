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

import subprocess
import sys

from numpy.testing import assert_array_equal

from gemseo.uncertainty.sensitivity._seeding import seed_ot_random_generator

from ..util import draw_uniform_samples


def test_restore_state(used_random_generator) -> None:
    """Check that the state of a used generator is restored on exit."""
    _, expected = used_random_generator
    with seed_ot_random_generator(1):
        draw_uniform_samples()

    assert_array_equal(draw_uniform_samples(), expected)


def test_restore_unused_generator() -> None:
    """Check that an unused generator is left in a valid state on exit.

    Before openturns 1.28,
    the state of a generator not used yet is not initialized
    and would make the generator draw invalid numbers if restored,
    e.g. -1 from the uniform distribution over [0, 1].
    On exit, the generator is instead in the state it would have been initialized to,
    i.e. the one given by the initial seed of the `ResourceMap`,
    which is 0 by default, as in the new process of this test.
    The test runs in a new process, whose generator is not used yet.
    """
    code = """
from numpy import array
from openturns import RandomGenerator
from openturns import Uniform
from gemseo.uncertainty.sensitivity._seeding import seed_ot_random_generator

with seed_ot_random_generator(1):
    Uniform(0.0, 1.0).getSample(10)

samples = array(Uniform(0.0, 1.0).getSample(1000))
RandomGenerator.SetSeed(0)
assert (samples == array(Uniform(0.0, 1.0).getSample(1000))).all()
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_no_seed(used_random_generator) -> None:
    """Check that the generator is left untouched without seed."""
    _, expected = used_random_generator
    with seed_ot_random_generator(None) as reseeded:
        pass

    assert not reseeded
    assert_array_equal(draw_uniform_samples(), expected)
