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
# Contributors:
#    INITIAL AUTHORS - initial API and implementation and/or initial
#                           documentation
#        :author: Matthias De Lozzo
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
"""Sensitivity analysis based on the first-order reliability method (FORM)."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from enum import StrEnum
from enum import auto
from typing import TYPE_CHECKING
from typing import ClassVar

from gemseo.uncertainty.reliability.openturns.form_settings import OT_FORM_Settings
from gemseo.uncertainty.reliability.scenario import ReliabilityScenario
from gemseo.uncertainty.sensitivity.base_ro import BaseROSensitivityAnalysis

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Mapping
    from pathlib import Path

    from gemseo.core.discipline.discipline import Discipline
    from gemseo.dataset.io_dataset import IODataset
    from gemseo.formulation.core.base_settings import BaseFormulationSettings
    from gemseo.scenario.backup_settings import BackupSettings
    from gemseo.space.random import RandomSpace
    from gemseo.uncertainty.reliability.event import Event
    from gemseo.uncertainty.sensitivity.core.base import FirstOrderIndicesType


class FORMAnalysisMethod(StrEnum):
    """A FORM analysis method."""

    CLASSICAL = auto()
    """The squares of the co-factors of the design point in the standard space."""

    ELLIPTICAL = auto()
    """The squares of the co-factors of the design point in the elliptical space."""

    PHYSICAL = auto()
    """The normalized squares of the physical sensitivities of the reliability index."""


class FORMAnalysis(BaseROSensitivityAnalysis[FORMAnalysisMethod]):
    r"""Sensitivity analysis based on the first-order reliability method (FORM).

    The first-order reliability method (FORM) estimates the probability of an event,
    e.g. an output of interest exceeding a threshold,
    by searching for the most probable failure point (MPFP)
    and approximating the limit-state surface at this point by a hyperplane.

    As a by-product,
    FORM provides importance factors
    quantifying the contribution of each input variable to the event.
    These importance factors can be interpreted as sensitivity indices
    with respect to the events rather than to the raw outputs of interest.

    Three types of importance factors are available
    (see
    [ImportanceFactors][gemseo.uncertainty.reliability.openturns.form_result.ImportanceFactors]):

    - `classical`: the squares of the co-factors of the design point
      in the standard space,
    - `elliptical`: the squares of the co-factors of the design point
      in the elliptical space of the isoprobabilistic transformation,
    - `physical`: the normalized squares of the physical sensitivities,
      i.e. the partial derivatives of the Hasofer-Lind reliability index
      with respect to the inputs in the physical space,
      which depend on the units of the inputs.
    """

    @dataclass(frozen=True)
    class SensitivityIndices:  # noqa: D106
        classical: FirstOrderIndicesType = field(default_factory=dict)
        """The classical importance factors."""

        elliptical: FirstOrderIndicesType = field(default_factory=dict)
        """The elliptical importance factors."""

        physical: FirstOrderIndicesType = field(default_factory=dict)
        """The physical importance factors."""

    _indices: SensitivityIndices

    _default_main_method: ClassVar[FORMAnalysisMethod] = FORMAnalysisMethod.CLASSICAL

    def __init__(self, samples: IODataset | str | Path = "") -> None:  # noqa: D107
        super().__init__(samples)
        if self.dataset is not None:
            self._output_names = list(self.dataset.misc["execution_result"])

    def compute_samples(
        self,
        disciplines: Collection[Discipline],
        random_space: RandomSpace,
        events: Mapping[str, Event],
        algo_settings: OT_FORM_Settings | None = None,
        backup_settings: BackupSettings | None = None,
        formulation_settings: BaseFormulationSettings | None = None,
    ) -> IODataset:
        """Run the FORM/SORM analysis and store the model evaluations.

        Unlike a sampling-based sensitivity analysis,
        FORM/SORM is an optimization method
        searching the standard space
        for the design point,
        a.k.a. most probable failure point (MPFP).
        The returned dataset therefore contains
        the model evaluations performed during this optimization
        (the optimizer iterates),
        not points drawn from a sampling of the random space.
        The importance factors are computed by
        [compute_indices][gemseo.uncertainty.sensitivity.form.FORMAnalysis.compute_indices]
        from the reliability result stored in `dataset.misc["execution_result"]`.

        Args:
            algo_settings: The settings
                of the first-order or second-order reliability method (FORM/SORM).
                If `None`, use the default FORM settings.
            backup_settings: The settings of the backup file
                to store the model evaluations if any.
                Loading this file resumes the study of a crashed run:
                its evaluations are part of the dataset,
                so this file must come from the same study.
            formulation_settings: The settings of the MDO formulation.
                If `None`,
                use the default settings of the MDF formulation.

        Returns:
            The model evaluations performed during the FORM/SORM optimization.

        Raises:
            ValueError: When the backup file exists
                and neither `backup_settings.erase`
                nor `backup_settings.load` is `True`.
        """
        settings = algo_settings or OT_FORM_Settings()
        if not settings.use_database:
            settings = settings.model_copy(update={"use_database": True})

        scenario = ReliabilityScenario(
            list(disciplines),
            random_space,
            formulation_settings=formulation_settings,
        )
        for event_name, event in events.items():
            scenario.add_event(event, event_name)

        self._set_backup_settings(scenario, backup_settings)
        scenario.execute(settings)
        self.dataset = scenario.to_dataset()
        self._input_names = list(random_space.variables)
        self._output_names = list(events)
        return self.dataset

    def compute_indices(  # noqa: D102
        self, output_names: str | Iterable[str] = ()
    ) -> SensitivityIndices:
        output_names = list(self._get_output_names(output_names))
        results = self.dataset.misc["execution_result"]
        self._indices = self.SensitivityIndices(**{
            factor_type: {
                output_name: [
                    {
                        input_name: getattr(
                            results[output_name].importance_factors,
                            f"{factor_type}_as_dict",
                        )[input_name]
                        for input_name in self._input_names
                    }
                ]
                for output_name in output_names
            }
            for factor_type in ("classical", "elliptical", "physical")
        })

        return self._indices
