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
"""Settings of the BiLevel formulation ."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import Field
from pydantic import model_validator

from gemseo.core.discipline.discipline import Discipline
from gemseo.formulation.mdf_settings import MDF_Settings
from gemseo.mda.core.base import BaseMDA
from gemseo.util.name_generator import NameGenerator

if TYPE_CHECKING:
    from typing import Self


class BiLevel_Settings(MDF_Settings):  # noqa: N801
    """Settings of the [BiLevel][gemseo.formulation.bilevel.BiLevel] formulation."""

    parallel_scenarios: bool = Field(
        default=False, description="Whether to run the sub-scenarios in parallel."
    )

    multithread_scenarios: bool = Field(
        default=True,
        description="""If `True` and parallel_scenarios=True,
the sub-scenarios are run in parallel using multi-threading;
if False and parallel_scenarios=True, multiprocessing is used.""",
    )

    apply_constraints_to_sub_scenarios: bool = Field(
        default=True,
        description="""Whether the constraints are added
to the optimization problem of the sub-scenario
capable of computing the constraint.""",
    )

    apply_constraints_to_system: bool = Field(
        default=True,
        description="""Whether the constraints are added
to the optimization problem of the system scenario.""",
    )

    reset_x0_before_opt: bool = Field(
        default=False,
        description="""Whether to restart the sub-optimizations
from the initial guesses, otherwise warm start them.""",
    )

    set_x0_before_opt: bool = Field(
        default=False,
        description="""Whether to warm start the sub-optimizations
from the disciplines' data, otherwise from the design space.""",
    )

    sub_scenarios_log_level: int | None = Field(
        default=None,
        description="""The level of the root logger
during the sub-scenarios executions.
If `None`, do not change the level of the root logger.""",
    )

    keep_opt_history: bool = Field(
        default=True,
        description="""Whether to keep database copies of the sub-scenario adapters
after each execution.
Depending on the size of the databases and the number of consecutive
executions, this can be very memory consuming.
If the adapter will be executed in parallel,
the worker processes send the kept databases back to the main process,
which costs memory and inter-process communication,
so this setting should be set to `False` for large parallel runs
and `save_opt_history` should be used instead.""",
    )

    save_opt_history: bool = Field(
        default=False,
        description="""Whether to save the optimization history
to an HDF5 file after each execution.""",
    )

    naming: NameGenerator.Naming = Field(
        default=NameGenerator.Naming.NUMBERED,
        description="""The way of naming the database files.
When the adapter will be executed in parallel, this method shall be set
to `UUID` because this method is multiprocess-safe.""",
    )

    use_mda1: bool = Field(
        default=True,
        description=(
            """Whether to use the first MDA.

WARNING: this option may only lead to a converging formulation
if you handle the couplings in the sub-optimizations
(i.e. in a distributed  MDF fashion)."""
        ),
    )

    use_mda2: bool = Field(
        default=True, description="""Whether to use the second MDA."""
    )

    mda1_instance: BaseMDA | Discipline | None = Field(
        default=None,
        description=(
            """The first MDA.

If `None` and if a first MDA is required,
the formulation creates it.
This MDA can also be an instance of `Discipline` that computes the strong
couplings."""
        ),
    )

    mda2_instance: BaseMDA | Discipline | None = Field(
        default=None,
        description=(
            """The second MDA.

If `None`, the formulation creates it.
This MDA can also be an instance of `Discipline` that computes
outputs (objective and constraints) for the system level optimizer."""
        ),
    )

    disciplines_as_sub_scenario: list[Discipline] | Discipline = Field(
        default_factory=list,
        description=(
            """The disciplines to be treated as sub-scenarios and not as disciplines.

Typically used when a discipline wraps a sub-optimization process
that is not using a GEMSEO scenario.
If empty, consider only the sub-optimization processes built from
`disciplines`."""
        ),
    )

    @model_validator(mode="after")
    def __validate(self) -> Self:
        """Validate the options."""
        if self.reset_x0_before_opt and self.set_x0_before_opt:
            msg = (
                "The options reset_x0_before_opt and set_x0_before_opt "
                "of BiLevel cannot both be True."
            )
            raise ValueError(msg)
        return self
