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
"""Tests of the discovery of the drivers by the factory."""

from __future__ import annotations

import subprocess
import sys

import pytest


@pytest.mark.slow
def test_discovery_after_a_direct_import() -> None:
    """Check that a direct import of the module does not break the factory.

    Importing the factory with the module would create the factory
    before the class of the driver is defined.
    """
    code = (
        "import gemseo.optimization.penalty.base_penalty_optimization\n"
        "from gemseo.optimization.factory import optimization_library_factory\n"
        "assert 'SLSQP' in optimization_library_factory.algorithms\n"
        "assert 'BasePenaltyOptimization' not in "
        "optimization_library_factory.libraries\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
