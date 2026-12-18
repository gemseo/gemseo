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
"""Capabilities to run a sensitivity analysis.

This package contains:

- an abstract class
  [BaseSensitivityAnalysis][gemseo.uncertainty.sensitivity.core.base.BaseSensitivityAnalysis]]
  to define the concept of sensitivity analysis,
- a factory
  [SensitivityAnalysisFactory][gemseo.uncertainty.sensitivity.factory.SensitivityAnalysisFactory]
  to create instances of
  [BaseSensitivityAnalysis][gemseo.uncertainty.sensitivity.core.base.BaseSensitivityAnalysis]],
- concrete classes implementing this abstract class:
  [CorrelationAnalysis][gemseo.uncertainty.sensitivity.correlation.CorrelationAnalysis]
  (based on OpenTURNS),
  [MorrisAnalysis][gemseo.uncertainty.sensitivity.morris.MorrisAnalysis],
  [SobolAnalysis][gemseo.uncertainty.sensitivity.sobol.SobolAnalysis]
  (based on OpenTURNS)
  and [HSICAnalysis][gemseo.uncertainty.sensitivity.hsic.HSICAnalysis]
  (based on OpenTURNS).
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING
from typing import Final

from gemseo.util.package_import import install_lazy_reexport

if TYPE_CHECKING:
    from collections.abc import Mapping

    # static visibility for mypy / IDEs
    from gemseo.uncertainty.sensitivity.correlation import CorrelationAnalysis  # noqa: F401
    from gemseo.uncertainty.sensitivity.factory import sensitivity_analysis_factory  # noqa: F401
    from gemseo.uncertainty.sensitivity.form import FORMAnalysis  # noqa: F401
    from gemseo.uncertainty.sensitivity.hsic import HSICAnalysis  # noqa: F401
    from gemseo.uncertainty.sensitivity.is_form_sampler_settings import (
        ISFORMSampler_Settings,  # noqa: F401
    )
    from gemseo.uncertainty.sensitivity.morris import MorrisAnalysis  # noqa: F401
    from gemseo.uncertainty.sensitivity.ro_sobol import ROSobolAnalysis  # noqa: F401
    from gemseo.uncertainty.sensitivity.sobol import SobolAnalysis  # noqa: F401

# Class name -> defining submodule (lazy-loaded on attribute access).
_name_to_location: Final[Mapping[str, str]] = MappingProxyType({
    "CorrelationAnalysis": "correlation",
    "FORMAnalysis": "form",
    "HSICAnalysis": "hsic",
    "ISFORMSampler_Settings": "is_form_sampler_settings",
    "MorrisAnalysis": "morris",
    "ROSobolAnalysis": "ro_sobol",
    "SobolAnalysis": "sobol",
    "sensitivity_analysis_factory": "factory",
})

install_lazy_reexport(globals(), _name_to_location)
