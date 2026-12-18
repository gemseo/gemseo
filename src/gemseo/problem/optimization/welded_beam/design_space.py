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
"""The design space of the welded beam."""

from __future__ import annotations

from numpy import arange

from gemseo.problem.optimization.welded_beam import Welding
from gemseo.problem.optimization.welded_beam._data import catalog
from gemseo.problem.optimization.welded_beam._data import initial_dimensions
from gemseo.problem.optimization.welded_beam._data import initial_material
from gemseo.problem.optimization.welded_beam._data import initial_welding
from gemseo.problem.optimization.welded_beam._data import step
from gemseo.space.design import DesignSpace


def create_design_space() -> DesignSpace:
    """Create the design space of the welded beam.

    Its variables are
    the catalog variable `material`,
    the categorical variable `welding`,
    whose labels are the values of
    [Welding][gemseo.problem.optimization.welded_beam.Welding],
    the discrete variables `weld_thickness` and `bar_thickness` in [0.0625, 2],
    the real variable `weld_length` in [0.1, 10]
    and the discrete variable `bar_height` in [2, 20],
    the discrete values being spaced by 0.0625.
    Their values are the initial point,
    feasible with steel whatever the welding:
    the material `steel`,
    the welding `two_sided`,
    `weld_thickness` and `bar_thickness` equal to 0.5,
    `weld_length` to 5
    and `bar_height` to 10.

    The catalog variable `material` and the categorical variable `welding`
    are explored by a DOE algorithm,
    which feeds the discipline with the properties of the sampled material
    and the label of the sampled welding.
    An optimization algorithm handles neither of them yet;
    meanwhile,
    use [filter()][gemseo.space.design.DesignSpace.filter]
    to remove them from the design space,
    the discipline then takes the properties of the initial material
    and the initial welding.

    Returns:
        A new design space at each call.
    """
    thicknesses = step * arange(1, 33)
    heights = step * arange(32, 321)
    design_space = DesignSpace()
    design_space.add_catalog_variable("material", catalog, value=initial_material)
    design_space.add_categorical_variable(
        "welding", tuple(Welding), value=initial_welding
    )
    design_space.add_discrete_variable(
        "weld_thickness", thicknesses, value=initial_dimensions["weld_thickness"]
    )
    design_space.add_real_variable(
        "weld_length",
        lower_bound=0.1,
        upper_bound=10.0,
        value=initial_dimensions["weld_length"],
    )
    design_space.add_discrete_variable(
        "bar_height", heights, value=initial_dimensions["bar_height"]
    )
    design_space.add_discrete_variable(
        "bar_thickness", thicknesses, value=initial_dimensions["bar_thickness"]
    )
    return design_space
