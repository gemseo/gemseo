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
"""First-order reliability method (FORM)."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import ClassVar

from openturns import FORM

from gemseo.uncertainty.reliability.openturns.base_form import BaseOTFORM
from gemseo.uncertainty.reliability.openturns.form_settings import OT_FORM_Settings

if TYPE_CHECKING:
    from openturns import FORMResult as OTFORMResult

    from gemseo.uncertainty.reliability.openturns.form_result import FORMResult
    from gemseo.uncertainty.reliability.problem import ReliabilityProblem


class OT_FORM(BaseOTFORM):  # noqa: N801
    """The first-order reliability method (FORM)."""

    settings_class: ClassVar[type[OT_FORM_Settings]] = OT_FORM_Settings

    _algo_class: ClassVar[type[FORM]] = FORM

    def _create_result(  # noqa: D102
        self,
        event_name: str,
        problem: ReliabilityProblem,
        result: OTFORMResult,
        settings: OT_FORM_Settings,
    ) -> FORMResult:
        return self._create_form_result(event_name, problem, result, settings)
