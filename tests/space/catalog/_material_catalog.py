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
"""Catalogs shared by the tests feeding disciplines with catalog properties."""

from __future__ import annotations

from typing import Final

from gemseo.space import Catalog

material_catalog: Final[Catalog] = Catalog(
    properties={"young_modulus": [200.0, 70.0, 110.0], "density": [7.8, 2.7, 4.5]},
    labels=("steel", "aluminium", "titanium"),
)
"""A catalog of materials with the float properties `young_modulus` and `density`."""

integer_material_catalog: Final[Catalog] = Catalog(
    properties={"young_modulus": [200, 70, 110]},
    labels=("steel", "aluminium", "titanium"),
)
"""A catalog of materials with an integer property, e.g. read from a CSV file."""
