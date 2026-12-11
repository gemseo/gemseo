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
"""Settings for the Sobol sequence DOE from the OpenTURNS library."""

from __future__ import annotations

from pydantic import Field
from pydantic import field_validator

from gemseo.doe.openturns.settings.base_ot_low_discrepancy_sequence import (
    BaseOTLowDiscrepancySequenceSettings,
)
from gemseo.enum._sobol_scrambling import SobolScrambling
from gemseo.util._compatibility import openturns as ot_compatibility


class OT_SOBOL_Settings(BaseOTLowDiscrepancySequenceSettings):  # noqa: N801
    """The settings for the Sobol sequence DOE from the OpenTURNS library."""

    scrambling: SobolScrambling = Field(
        default=SobolScrambling.NONE,
        description="""The scrambling of the sequence.

`MULTIDIGIT` applies the deterministic multi-digit scrambling;
it requires OpenTURNS 1.28 or later.
""",
    )

    @field_validator("scrambling")
    @classmethod
    def __check_scrambling(cls, scrambling: SobolScrambling) -> SobolScrambling:
        """Check that the scrambling is available with the installed OpenTURNS.

        Args:
            scrambling: The scrambling of the sequence.

        Returns:
            The scrambling of the sequence.

        Raises:
            ValueError: When the scrambling requires a more recent OpenTURNS.
        """
        if (
            scrambling == SobolScrambling.MULTIDIGIT
            and not ot_compatibility.sobol_sequence_has_scrambling
        ):
            msg = (
                f"The scrambling {scrambling} of the Sobol' sequence "
                "requires OpenTURNS 1.28 or later; "
                f"got OpenTURNS {ot_compatibility.ot_version}."
            )
            raise ValueError(msg)
        return scrambling
