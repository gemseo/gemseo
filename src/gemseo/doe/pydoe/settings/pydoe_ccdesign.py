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
"""Settings for the central composite DOE from the pyDOE library."""

from __future__ import annotations

import logging
from enum import StrEnum
from typing import TYPE_CHECKING

from pydantic import Field
from pydantic import model_validator

from gemseo.doe.pydoe.settings.base_pydoe_settings import BasePyDOESettings

if TYPE_CHECKING:
    from typing import Self

logger = logging.getLogger(__name__)


class Alpha(StrEnum):
    """A parameter to describe how the variance is distributed."""

    ORTHOGONAL = "orthogonal"
    O = "o"  # noqa: E741
    ROTATABLE = "rotatable"
    R = "r"


class Face(StrEnum):
    """The relation between the axial points and the corner (factorial) points.

    In GEMSEO, the bounds of the input space correspond to the coded values -1 and 1.
    """

    CIRCUMSCRIBED = "circumscribed"
    CCC = "ccc"
    INSCRIBED = "inscribed"
    CCI = "cci"
    FACED = "faced"
    CCF = "ccf"


class PYDOE_CCDESIGN_Settings(BasePyDOESettings):  # noqa: N801
    """The settings for the central composite DOE from the pyDOE library."""

    alpha: Alpha = Field(
        default=Alpha.ORTHOGONAL,
        description="""A parameter to describe how the variance is distributed.

Either "orthogonal" or "rotatable".

This setting has no effect when `face` is `"ccf"` or `"faced"`.""",
    )

    center: tuple[int, int] = Field(
        default=(4, 4),
        description="The 2-tuple of center points for the central composite design.",
    )

    face: Face = Field(
        default=Face.CCF,
        description="""The relation between the axial and corner (factorial) points.

- `"ccf"` or `"faced"`: the axial points are on the faces of the box;
  all the points are within the bounds;
  `alpha` is ignored.
- `"cci"` or `"inscribed"`: the axial points are on the bounds;
  the factorial points are inside them.
- `"ccc"` or `"circumscribed"`: the axial points are outside the bounds,
  i.e. the unit samples are outside $[0, 1]$;
  to be used only with a design space whose disciplines accept inputs
  beyond its bounds.

With `"ccf"` and `"cci"`,
some points lie on the bounds,
so a random space requires bounded probability distributions.""",
    )

    @model_validator(mode="after")
    def __warn_about_alpha(self) -> Self:
        """Warn when `alpha` is rotatable with a face-centred design.

        Returns:
            The settings.
        """
        if self.face in {Face.CCF, Face.FACED} and self.alpha in {
            Alpha.ROTATABLE,
            Alpha.R,
        }:
            logger.warning(
                "The setting alpha has no effect "
                "with a face-centred central composite design (face='%s').",
                self.face,
            )

        return self
