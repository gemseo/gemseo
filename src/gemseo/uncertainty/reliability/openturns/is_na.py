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
"""Non-parametric adaptive importance sampling algorithm."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import ClassVar

from openturns import NAIS

from gemseo.uncertainty.reliability.openturns.base_is import BaseOTImportanceSampling
from gemseo.uncertainty.reliability.openturns.is_na_settings import OT_IS_NA_Settings

if TYPE_CHECKING:
    from openturns import RandomVector

    from gemseo.uncertainty.reliability.openturns.base_is_settings import (
        BaseOTISSettings,
    )


class OT_IS_NA(BaseOTImportanceSampling):  # noqa: N801
    """The non-parametric adaptive importance sampling algorithm."""

    settings_class: ClassVar[type[OT_IS_NA_Settings]] = OT_IS_NA_Settings

    _algo_class: ClassVar[type[NAIS]] = NAIS

    def _create_ot_algorithm(  # noqa: D102
        self, ot_event: RandomVector, settings: BaseOTISSettings
    ) -> NAIS:
        return self._algo_class(ot_event, settings.quantile_level)
