# Copyright 2021 IRT Saint Exupéry, https://www.irt-saintexupery.com
#
# This work is licensed under a BSD 0-Clause License.
#
# Permission to use, copy, modify, and/or distribute this software
# for any purpose with or without fee is hereby granted.
#
# THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL
# WARRANTIES WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED
# WARRANTIES OF MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL
# THE AUTHOR BE LIABLE FOR ANY SPECIAL, DIRECT, INDIRECT,
# OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING
# FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT,
# NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION
# WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
# complexity: advanced
"""# Solve a mixed-variable optimization problem with continuation methods

## Goal

In this tutorial,
you will solve the design of a welded beam,
whose dimensions are real and discrete variables,
with a gradient-based optimizer,
which handles real variables only.

Several drivers of GEMSEO and of its plugins solve such mixed-variable problems.
This tutorial uses the two [continuation methods][concept-continuation-methods] of GEMSEO:

- [SinePenaltyOptimization][gemseo.optimization.penalty.sine_penalty_optimization.SinePenaltyOptimization],
- [IncrementalPenaltyOptimization][gemseo.optimization.penalty.incremental_penalty_optimization.IncrementalPenaltyOptimization].

You will solve the problem with each driver,
set the coefficients of their penalties variable by variable,
re-optimize the real variables at the end of the run
and compare the solutions of the two drivers.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from numpy import array
from pandas import DataFrame

from gemseo import configuration
from gemseo.formulation import DisciplinaryOpt_Settings
from gemseo.optimization import IncrementalPenaltyOptimization_Settings
from gemseo.optimization import JoinesHouckAdditivePenalty_Settings
from gemseo.optimization import SinePenaltyOptimization_Settings
from gemseo.optimization import SLSQP_Settings
from gemseo.problem.optimization.welded_beam import WeldedBeam
from gemseo.problem.optimization.welded_beam import create_design_space
from gemseo.scenario import MDOScenario

# %%
# ## Step 1 — Define the welded beam problem
#
# The welded beam problem comes from Deb and Goyal [@deb1996combined].
# A beam of length $L = 14$ in,
# welded on two sides to a support,
# carries a load $F = 6000$ lb at its free end:
#
# <img src="../../../../assets/images/algorithms/welded_beam.png#only-light" alt="A bar welded on two sides to a support carries a load at its free end" width="100%">
# <img src="../../../../assets/images/algorithms/welded_beam_dark.png#only-dark" alt="A bar welded on two sides to a support carries a load at its free end" width="100%">
#
# You want to minimize the cost of the weld and of the bar
# with respect to
# the weld thickness $h$, the weld length $l$,
# the bar height $t$ and the bar thickness $b$,
# under constraints on the shear stress $\tau$ in the weld,
# the bending stress $\sigma$, the buckling load $P_c$
# and the deflection $\delta$ of the bar:
#
# $$
# \begin{aligned}
# \min_{h, l, t, b} \quad & f(h, l, t, b) = 1.1047\, h^2 l + 0.0481\, t b (L + l) \\
# \text{s.t.} \quad & \tau(h, l, t) \leq 0.577 S, \\
# & \sigma(t, b) \leq S, \\
# & h \leq b, \\
# & P_c(t, b) \geq F, \\
# & \delta(t, b) \leq \delta_{\max}, \\
# & h, b \in \{0.0625 k,\ k = 1, \ldots, 32\}, \\
# & t \in \{0.0625 k,\ k = 32, \ldots, 320\}, \\
# & 0.1 \leq l \leq 10,
# \end{aligned}
# $$
#
# where
#
# $$
# \begin{aligned}
# \sigma & = \frac{6 F L}{t^2 b}, \\
# \delta & = \frac{4 F L^3}{E t^3 b}, \\
# P_c & = \frac{4.013\, t b^3 \sqrt{E G}}{6 L^2}
# \left(1 - \frac{t}{4 L}\sqrt{\frac{E}{G}}\right), \\
# \tau & = \sqrt{\tau'^2 + \tau''^2 + \tau' \tau'' \frac{l}{R}}
# \quad \text{with} \quad
# \tau' = \frac{F}{\sqrt{2} h l}
# \quad \text{and} \quad
# \tau'' = \frac{F (L + l/2) R}{J}, \\
# R & = \frac{1}{2}\sqrt{l^2 + (h + t)^2}, \\
# J & = \sqrt{2} h l \left(\frac{(h + t)^2}{4} + \frac{l^2}{12}\right),
# \end{aligned}
# $$
#
# $\delta_{\max} = 0.25$ in,
# and,
# for steel,
# $S = 3 \cdot 10^4$ psi, $E = 3 \cdot 10^7$ psi and $G = 1.2 \cdot 10^7$ psi.
# The weld length $l$ is a real variable,
# whereas the other dimensions are discrete variables,
# whose values are spaced by $0.0625$:
# $h$ and $b$ have 32 admissible values
# and $t$ has 289.
#
# !!! note
#     The tutorial [Solve a mixed optimization problem](plot_tutorial_mixed_optimization.md)
#     enumerates the combinations of the discrete variables
#     and optimizes the real ones for each of them.
#     Here,
#     this approach would require $32 \times 289 \times 32 = 295\,936$
#     optimizations of the weld length:
#     it is out of the question.
#     Global optimization algorithms also handle mixed variables,
#     such as EGO,
#     available in the plugin
#     [gemseo-egobox](https://gitlab.com/gemseo/dev/gemseo-egobox).
#
# The discipline [WeldedBeam][gemseo.problem.optimization.welded_beam.welded_beam.WeldedBeam]
# computes the cost and the normalized constraints,
# whose analytic derivatives are available.
#
# The design space of this problem holds the four dimensions,
# a choice of material, a catalog variable,
# and a choice of welding, a categorical variable:
create_design_space()

# %%
# These drivers do not handle the catalog and categorical variables:
# you remove them to solve the problem with steel,
# the default material,
# and a weld covering two sides of the bar,
# the default welding.
# The discipline also handles a weld covering its four sides.
# With two sides,
# the optimum is $f^* = 2.129332$
# at $(h, l, t, b) = (0.25, 4.40086, 8.25, 0.25)$.
#
# You enable the statistics of the disciplines,
# to compare the numbers of executions of the drivers at the end:
configuration.enable_discipline_statistics = True

# %%
# Each driver will start from a new scenario,
# which a function creates:


def create_scenario() -> MDOScenario:
    """Create a scenario to solve the welded beam problem with steel.

    Returns:
        The scenario.
    """
    design_space = create_design_space().filter([
        "weld_thickness",
        "weld_length",
        "bar_height",
        "bar_thickness",
    ])
    scenario = MDOScenario(
        [WeldedBeam()],
        design_space,
        formulation_settings=DisciplinaryOpt_Settings(),
    )
    scenario.add_objective("cost")
    for name in (
        "shear_stress",
        "bending_stress",
        "thickness_difference",
        "buckling",
        "deflection",
    ):
        scenario.add_constraint(name, constraint_type="ineq")

    return scenario


create_scenario().design_space

# %%
# ## Step 2 — Set the coefficients of the penalties
#
# A [continuation method][concept-continuation-methods]
# relaxes the discrete variables to real ones
# and adds to the objective a penalty per component of these variables,
# which is zero at the admissible values only.
# It solves a sequence of sub-problems with a sub-driver,
# here SLSQP,
# each one starting from the solution of the previous one,
# called an outer iterate.
# The coefficients of the penalties increase from one sub-problem to the next.
#
# You set them with the Joines-Houck strategy [@joines1994use],
# whose coefficient is $\mu_t = (C t)^\alpha$ for the sub-problem $t + 1$:
# the larger $C$ and $\alpha$,
# the faster the penalties increase.
# Its tolerance stops the run
# as soon as every penalty is lower than it.
shared_strategy = JoinesHouckAdditivePenalty_Settings(C=0.5, alpha=2.0, tolerance=1e-6)

# %%
# Both drivers solve their sub-problems with SLSQP,
# with at most 200 iterations per sub-problem.
# The setting `log_problem=False` keeps it from logging each sub-problem and its solution,
# which would repeat the problem at every outer iteration;
# the driver itself logs the problem and its solution once.
sub_algorithm_settings = SLSQP_Settings(max_iter=200, log_problem=False)

# %%
# !!! note
#     The setting `max_iter` of these drivers
#     is the maximum number of sub-problems,
#     not the maximum number of evaluations.

# %%
# ## Step 3 — Solve with SinePenaltyOptimization
#
# The driver `SinePenaltyOptimization` penalizes each relaxed component $z$
# with $\sin^2(\pi \sigma(z))$,
# where $\sigma$ is an increasing function
# taking the value $j$ at the $j$-th admissible value.
#
# The setting `strategy_settings` defines the strategy shared by the variables.
# The setting `variable_strategy_settings` gives some variables their own strategy:
# here,
# the penalty of the bar height increases more slowly,
# so that the bar thickness reaches an admissible value first.
#
# The solution of the last sub-problem is close to admissible values,
# but its rounding to them
# may no longer be optimal with respect to the real variables.
# The setting `reoptimize_continuous_variables` solves a last sub-problem,
# without penalty,
# with respect to the real variables only,
# the other ones being fixed at their admissible values.
sine_scenario = create_scenario()
sine_scenario.execute(
    SinePenaltyOptimization_Settings(
        strategy_settings=shared_strategy,
        variable_strategy_settings={
            "bar_height": JoinesHouckAdditivePenalty_Settings(
                C=0.05, alpha=2.0, tolerance=1e-6
            )
        },
        max_iter=60,
        sub_algorithm_settings=sub_algorithm_settings,
        reoptimize_continuous_variables=True,
    )
)

# %%
# !!! note
#     The values of the coefficients matter:
#     with the shared strategy for every variable,
#     the bar height reaches an admissible value
#     before the bar thickness
#     and the driver stops at a costlier solution.

# %%
# ## Step 4 — Solve with IncrementalPenaltyOptimization
#
# The driver `IncrementalPenaltyOptimization` replaces each component
# of a discrete variable with $N$ admissible values
# by $N - 1$ increments in $[0, 1]$,
# under ordering constraints,
# and penalizes the variance of the admissible value
# under the weights that these increments stand for.
# The sub-driver must then handle inequality constraints.
#
# You solve the problem with the default Joines-Houck strategy for every variable,
# i.e. $C = 1$ and $\alpha = 2$,
# with a tolerance of $10^{-6}$,
# and at most 10 sub-problems.
# The setting `xtol_abs=None` keeps the driver from stopping
# when the outer iterate no longer changes:
# the coefficients of the penalties then keep increasing.
incremental_scenario = create_scenario()
incremental_scenario.execute(
    IncrementalPenaltyOptimization_Settings(
        strategy_settings=JoinesHouckAdditivePenalty_Settings(tolerance=1e-6),
        max_iter=10,
        xtol_abs=None,
        sub_algorithm_settings=sub_algorithm_settings,
    )
)

# %%
# ## Step 5 — Compare the two drivers
#
# You gather the solutions of the two drivers
# and the numbers of executions and linearizations of the discipline
# in a table,
# after the known optimum:
scenarios = {
    "SinePenaltyOptimization": sine_scenario,
    "IncrementalPenaltyOptimization": incremental_scenario,
}
table = {
    "known optimum": {
        "cost": 2.129332,
        "weld_thickness": 0.25,
        "weld_length": 4.40085668,
        "bar_height": 8.25,
        "bar_thickness": 0.25,
    }
}
for name, scenario in scenarios.items():
    result = scenario.optimization_result
    statistics = scenario.disciplines[0].execution_statistics
    table[name] = {
        "cost": result.f_opt,
        **{
            variable_name: value[0]
            for variable_name, value in result.x_opt_as_dict.items()
        },
        "executions": statistics.n_executions,
        "linearizations": statistics.n_linearizations,
    }

DataFrame.from_dict(table, orient="index").astype({
    "executions": "Int64",
    "linearizations": "Int64",
})

# %%
# `SinePenaltyOptimization` reaches the optimum,
# whereas `IncrementalPenaltyOptimization` stops at a bar height $t = 8.3125$
# instead of $t = 8.25$,
# with a cost higher by 1.5 %.
# Its run is also much longer:
# its sub-problems have 351 variables instead of 4,
# i.e. the weld length and $31 + 288 + 31$ increments.
#
# The database of each problem holds the outer iterates of its driver,
# rounded to admissible values,
# after the starting point;
# it stores each point once.
# You plot their costs,
# with hollow markers for the infeasible ones:
figure, axes = plt.subplots()
for name, scenario in scenarios.items():
    problem = scenario.formulation.problem
    cost = array(problem.database.get_function_history("cost")[1:])
    is_feasible = array([
        problem.history.check_design_point_is_feasible(x)[0]
        for x in problem.database.get_x_vect_history()[1:]
    ])
    iterates = array(range(1, cost.size + 1))
    color = axes.plot(iterates, cost, label=name)[0].get_color()
    axes.plot(iterates[is_feasible], cost[is_feasible], "o", color=color)
    axes.plot(
        iterates[~is_feasible],
        cost[~is_feasible],
        "o",
        color=color,
        markerfacecolor="none",
    )

axes.axhline(2.129332, color="gray", linestyle="--", label="optimum")
axes.set_xlabel("Point of the database")
axes.set_ylabel("Cost")
axes.legend()
plt.show()

# %%
# The first point of both databases is the rounding
# of the solution of the relaxed problem.
# The cost of the outer iterates of `SinePenaltyOptimization`
# then decreases down to the optimum,
# with feasible points only.
# The database of `IncrementalPenaltyOptimization` holds points of the same cost,
# the roundings of its first 7 outer iterates,
# then a single infeasible point,
# cheaper than the optimum,
# the rounding of its last 3 outer iterates.
#
# The figure below follows the bar height $t$ and the bar thickness $b$
# along the outer iterates:
# move the slider to change the outer iterate
# or press the play button.
# For each driver,
# the upper panel plots the penalized cost along $t$,
# the other variables being fixed at the relaxed outer iterate,
# relative to the cost of this iterate.
# Its shaded values of $t$ break the bending stress constraint
# $6 F L / (t^2 b) \leq S$.
# The lower panel shows the plane of $t$ and $b$,
# where the bending stress and buckling constraints
# depend on these two variables only:
# they hold above their curves,
# the bending stress constraint above $b = 6 F L / (S t^2)$.
# Its dotted line is the value of $b$ of the upper panel,
# which is the cut of the lower panel along this line.
# The lower panel also keeps the path of the relaxed outer iterates
# and their roundings to admissible values,
# hollow when they are infeasible;
# the star is the solution.
#
# <iframe src="../../../../assets/images/algorithms/penalty_drivers_welded_beam.html" title="Bar height and thickness along the outer iterates of the two drivers" width="100%" height="1000" style="border: none;" loading="lazy"></iframe>
#
# Both drivers start with the relaxed problem,
# whose solution is $t \approx 8.2915$ and $h = b \approx 0.2444$,
# where the curves of the bending stress and buckling constraints cross,
# both constraints being active.
# This value of $t$ lies above the midpoint $8.28125$ of $8.25$ and $8.3125$:
# it is rounded to $8.3125$,
# and $b$ to $0.25$.
#
# - With `SinePenaltyOptimization`,
#   the penalties of $h$ and $b$ increase faster than the one of $t$:
#   $b$ moves towards $0.25$,
#   which lowers the bound of the bending stress constraint towards $8.1976$.
#   The cost then pulls $t$ down
#   below the midpoint $8.28125$,
#   where the penalty catches it at $8.25$,
#   the optimal value,
#   just above the curve of the bending stress constraint at $b = 0.25$.
# - With `IncrementalPenaltyOptimization`,
#   the penalties are tiny:
#   weighting $8.25$ and $8.3125$
#   gives a variance at most $1.2 \cdot 10^{-5}$ times
#   the largest one,
#   reached by weighting the lowest and the highest of the 289 admissible values.
#   Over the first 7 sub-problems,
#   they do not move $t$,
#   which stays above the midpoint $8.28125$.
#   When they finally move $b$ to $0.25$,
#   the cost pulls $t$ in a single jump
#   along the curve of the bending stress constraint
#   down to $8.1976$,
#   below the midpoint $8.21875$ of $8.1875$ and $8.25$:
#   the rounding gives $8.1875$,
#   below this curve,
#   which breaks the bending stress constraint.
#   The solution remains the feasible outer iterate with $t = 8.3125$,
#   whose weld length is the one of the relaxed problem.

# %%
# ## Key takeaways
#
# - `SinePenaltyOptimization` and `IncrementalPenaltyOptimization`
#   relax the discrete variables
#   and drive them towards admissible values
#   by solving a sequence of penalized sub-problems with a sub-driver.
# - The coefficients of the penalties increase from one sub-problem to the next;
#   the setting `variable_strategy_settings` sets them variable by variable,
#   and their values change the solution.
# - The setting `reoptimize_continuous_variables` re-optimizes the real variables
#   at the admissible values of the other ones,
#   but it does not change these values.
# - The variance penalty of `IncrementalPenaltyOptimization` is small
#   when a variable has many admissible values,
#   and its sub-problems have one variable per increment.
# - These drivers are heuristics on the relaxed problem
#   that round the outer iterates to the nearest admissible values,
#   regardless of the constraints.
#   Their solution is the best feasible point of the database
#   whose discrete variables are admissible:
#   a good admissible point,
#   not necessarily the global optimum.
#
# ## How-to guides
#
# For further information,
# please refer to the following how-to guides:
#
# - [How to reduce a design space][].
