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
"""The base settings of the penalty optimization drivers."""

from __future__ import annotations

from typing import ClassVar

from pydantic import Field
from pydantic import NonNegativeFloat

from gemseo.optimization.core.base_optimizer_settings import BaseOptimizerSettings
from gemseo.optimization.penalty.strategy.settings.base_additive import (
    BaseAdditivePenaltySettings,
)
from gemseo.optimization.penalty.strategy.settings.joines_houck_additive import (
    JoinesHouckAdditivePenalty_Settings,
)
from gemseo.optimization.scipy_local.settings.slsqp import SLSQP_Settings
from gemseo.util.typing import StrKeyMapping  # noqa: TC001


class BasePenaltyOptimizationSettings(BaseOptimizerSettings):
    """The base settings of the penalty optimization drivers.

    Some inherited settings have another meaning than for the other optimizers:

    - `max_iter` is the maximum number of sub-problems,
      each one being a full optimization by the sub-driver,
      not the maximum number of evaluations;
      it is 20 by default;
      each outer iterate is an iteration,
      so that the iterations of a previous run count towards it
      when `reset_iteration_counters` is `False`;
    - `xtol_abs` and `xtol_rel` are the tolerances on the outer iterate:
      the driver stops when it no longer changes, component by component,
      from one sub-problem to the next,
      in the coordinates of the space the driver iterates on,
      encoded or not,
      unless `xtol_abs` is `None`;
    - `max_time` is checked between two sub-problems,
      so a run may exceed it by the duration of one sub-problem;
    - `relax_integer_variables` and `relax_discrete_variables`
      apply only to the kinds of variables the driver does not declare to handle:
      the ones it declares to handle are always relaxed,
      since it handles them by relaxing and penalizing them;
    - `use_database=False` leaves the database of the problem empty
      and the result empty, as for the other drivers,
      and the evaluations are no longer shared by the sub-problems.

    !!! warning "Limitations"

        `ftol_abs`, `ftol_rel`, `stop_crit_n_x` and `normalize_design_space`
        are not used, the sub-driver normalizing according to its own settings,
        and `scaling_threshold` must be `None`.
        `use_database` of `sub_algorithm_settings` is set to `True`,
        and its `eq_tolerance` and `ineq_tolerance` to the ones of the driver
        when they are set explicitly.
        The tolerances on the constraints of the problem are the ones of the driver,
        which judge the feasibility of the result;
        set them there rather than in `sub_algorithm_settings`.
        An approximated Jacobian perturbs the design variables
        in normalized coordinates
        when `normalize_design_space` of `sub_algorithm_settings` is `True`
        and in the coordinates of the space the driver iterates on otherwise,
        encoded or not,
        which suits the sub-drivers normalizing their own problem
        according to this setting,
        but not a meta-driver such as `MultiStart` or an augmented Lagrangian.
        The objective and the penalties must be scalar.
    """

    _inherited_field_defaults: ClassVar[StrKeyMapping] = {"max_iter": 20}
    """The default values of the inherited settings.

    `max_iter` is the maximum number of sub-problems,
    each being a full optimization,
    hence a default much lower than the one of the other optimizers.
    """

    sub_algorithm_settings: BaseOptimizerSettings = Field(
        default_factory=SLSQP_Settings,
        description="""The settings of the optimizer solving each sub-problem.

Its `use_database` is set to `True`,
since the solution of a sub-problem is read from its database,
and its `eq_tolerance` and `ineq_tolerance` to the ones of the driver
when they are set explicitly,
since the constraints of the sub-problems are the ones of the problem;
otherwise, the sub-driver keeps its own.""",
    )

    reoptimize_continuous_variables: bool = Field(
        default=False,
        description="""Whether to re-optimize the real variables at the end of the run.

The integer and discrete variables are fixed
at the projection of the last outer iterate onto their admissible values,
which the driver defines,
and the real ones are re-optimized without penalty,
so that the constraints hold despite this projection.
This last sub-problem does not count towards `max_iter`.""",
    )

    strategy_settings: BaseAdditivePenaltySettings = Field(
        default_factory=JoinesHouckAdditivePenalty_Settings,
        description="""The settings of the penalty strategy of the variables
that `variable_strategy_settings` does not name.

Without tolerance, the default,
the strategy never converges
and the driver solves up to `max_iter` sub-problems.""",
    )

    variable_strategy_settings: dict[str, BaseAdditivePenaltySettings] = Field(
        default_factory=dict,
        description="""The settings of the penalty strategies of some variables,
bound to their names,
so that their coefficients can increase at different rates.""",
    )

    xtol_abs: NonNegativeFloat | None = Field(
        default=0.0,
        description="""The absolute tolerance on the outer iterate.

If `None`,
the driver does not stop when the outer iterate no longer changes,
whatever `xtol_rel`.
A sub-problem may return its starting point
and the next ones, with other coefficients, move it.""",
    )
