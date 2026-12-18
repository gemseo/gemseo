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
"""Generate the figures of the continuation methods.

The figures illustrate
the section on continuation methods of the page on optimizers of the user guide,
a figure written in `docs/user_guide/concepts/algorithms/figs/`,
and the tutorial solving the welded beam problem with the penalty drivers,
two figures written in `docs/assets/images/algorithms/`:
a schematic of the welded beam
and an interactive plotly figure comparing the drivers,
a standalone HTML page
which the tutorial embeds in an iframe
and which takes the colors of the theme of the documentation.
They are committed with the documentation:
the documentation build does not run this script,
which must be run by hand from the root of the repository:

    uv run --extra all python tools/regenerate_continuation_figures.py

The drivers do not expose their relaxed outer iterates
nor the coefficients of their penalties,
so the script reads them through protected methods of
`gemseo.optimization.penalty.base_penalty_optimization.BasePenaltyOptimization`.
The script also prints them,
in order to check the values written in the tutorial.

The outer iterates can change from one platform to another,
as the rounding errors of the linear algebra change the path of the sub-driver:
generate the interactive figure on Linux,
where the documentation is built.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from typing import Final
from typing import NamedTuple

import matplotlib as mpl

mpl.use("Agg")
from itertools import starmap

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from matplotlib.colors import to_rgb
from matplotlib.patches import Polygon
from scipy.interpolate import PchipInterpolator

from gemseo.formulation import DisciplinaryOpt_Settings
from gemseo.optimization import IncrementalPenaltyOptimization_Settings
from gemseo.optimization import JoinesHouckAdditivePenalty_Settings
from gemseo.optimization import SinePenaltyOptimization_Settings
from gemseo.optimization import SLSQP_Settings
from gemseo.optimization.penalty.base_penalty_optimization import (
    BasePenaltyOptimization,
)
from gemseo.problem.optimization.welded_beam import WeldedBeam
from gemseo.problem.optimization.welded_beam import create_design_space
from gemseo.scenario import MDOScenario

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Generator
    from collections.abc import Mapping
    from collections.abc import MutableSequence
    from collections.abc import Sequence

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.typing import ColorType

    from gemseo.optimization.core.base_optimizer_settings import BaseOptimizerSettings
    from gemseo.util.typing import RealArray

_root: Final[Path] = Path(__file__).parent.parent
"""The root of the repository."""

_figs_dir: Final[Path] = _root / "docs/user_guide/concepts/algorithms/figs"
"""The output directory of the figures of the page on optimizers."""

_images_dir: Final[Path] = _root / "docs/assets/images/algorithms"
"""The output directory of the interactive figure of the tutorial."""


class _Theme(NamedTuple):
    """The colors and the style of the static figures of a documentation theme."""

    suffix: str
    """The suffix of the file names."""

    style: str
    """The Matplotlib style."""

    transparent: bool
    """Whether the background of the figures is transparent."""

    admissible: str
    """The color of the admissible values."""

    sequence: str
    """The name of the colormap of a sequence of curves."""

    solid: str
    """The opaque color of the solids of a schematic."""


_themes: Final[tuple[_Theme, ...]] = (
    _Theme("", "default", False, "#888888", "viridis", "#d9d9d9"),
    _Theme("_dark", "dark_background", True, "#9aa3b5", "plasma", "#454b5a"),
)
"""The themes, the first one being the default."""

_theme: _Theme = _themes[0]
"""The theme of the figures being drawn."""

# The welded beam with steel and a two-sided welding.
_load: Final[float] = 6000.0
"""The load $F$ at the free end of the beam, in lb."""

_length: Final[float] = 14.0
"""The length $L$ of the beam, in in."""

_allowable_stress: Final[float] = 3e4
"""The allowable stress $S$ of steel, in psi."""

_young_modulus: Final[float] = 3e7
"""The Young modulus $E$ of steel, in psi."""

_shear_modulus: Final[float] = 1.2e7
"""The shear modulus $G$ of steel, in psi."""

_bar_heights: Final[RealArray] = 0.0625 * np.arange(32, 321)
"""The admissible values of the bar height $t$."""

_bar_thicknesses: Final[RealArray] = 0.0625 * np.arange(1, 33)
"""The admissible values of the bar thickness $b$."""

_variable_names: Final[tuple[str, ...]] = (
    "weld_thickness",
    "weld_length",
    "bar_height",
    "bar_thickness",
)
"""The names of the design variables, in the order of the design vector."""

_constraint_names: Final[tuple[str, ...]] = (
    "shear_stress",
    "bending_stress",
    "thickness_difference",
    "buckling",
    "deflection",
)
"""The names of the inequality constraints."""

_t_limits: Final[tuple[float, float]] = (8.16, 8.34)
"""The limits of the bar height in the interactive figure."""

_b_limits: Final[tuple[float, float]] = (0.237, 0.257)
"""The limits of the bar thickness in the interactive figure."""

_y_limits: Final[tuple[float, float]] = (-0.03, 0.05)
"""The limits of the penalized cost relative to the outer iterate."""

_colors: Final[dict[str, str]] = {
    "curve": "#4c9be8",
    "rounded": "#e8604c",
    "solution": "#3fb950",
    "admissible": "rgba(136, 136, 136, 0.7)",
    "infeasible": "rgba(232, 96, 76, 0.2)",
    "bending": "#d29922",
    "buckling": "#a371f7",
}
"""The colors of the interactive figure, legible on both themes."""

_theme_script: Final[str] = """
const plot = document.getElementById("{plot_id}");
function readParentStyle() {
  try {
    const style = window.parent.getComputedStyle(window.parent.document.body);
    return style.getPropertyValue("--md-default-bg-color") ? style : null;
  } catch (error) {
    return null;
  }
}
function toRgb(color, fallback) {
  const probe = document.createElement("div");
  probe.style.color = fallback;
  probe.style.color = color;
  document.body.appendChild(probe);
  const rgb = getComputedStyle(probe).color;
  probe.remove();
  return rgb;
}
function applyTheme() {
  const style = readParentStyle();
  const get = (name, fallback) =>
    toRgb(style ? style.getPropertyValue(name).trim() : fallback, fallback);
  const background = get("--md-default-bg-color", "#ffffff");
  const foreground = get("--md-default-fg-color", "rgba(0, 0, 0, 0.87)");
  const light = get("--md-default-fg-color--light", "rgba(0, 0, 0, 0.54)");
  const lightest = get("--md-default-fg-color--lightest", "rgba(0, 0, 0, 0.07)");
  document.body.style.background = background;
  const update = {
    paper_bgcolor: background,
    plot_bgcolor: background,
    "font.color": foreground,
    "sliders[0].font.color": foreground,
    "sliders[0].currentvalue.font.color": foreground,
    "sliders[0].bgcolor": lightest,
    "sliders[0].bordercolor": light,
    "sliders[0].tickcolor": light,
    "updatemenus[0].bgcolor": background,
    "updatemenus[0].bordercolor": light,
    "updatemenus[0].font.color": foreground,
  };
  if (style) {
    update["font.family"] = style.fontFamily;
  }
  for (const axis of ["xaxis", "xaxis2", "xaxis3", "xaxis4",
                      "yaxis", "yaxis2", "yaxis3", "yaxis4"]) {
    update[axis + ".gridcolor"] = lightest;
    update[axis + ".linecolor"] = light;
    update[axis + ".zerolinecolor"] = lightest;
  }
  Plotly.relayout(plot, update);
}
applyTheme();
try {
  new MutationObserver(applyTheme).observe(window.parent.document.body, {
    attributes: true,
    attributeFilter: ["data-md-color-scheme"],
  });
} catch (error) {}
"""
"""The script giving the interactive figure the colors of the documentation page.

It reads the colors of the page embedding the figure
and follows the changes of its color scheme.
"""


def _compute_cost(h: float, l: float, t: RealArray, b: float) -> RealArray:  # noqa: E741
    """Compute the cost of the welded beam with steel and a two-sided welding.

    Args:
        h: The weld thickness.
        l: The weld length.
        t: The bar height.
        b: The bar thickness.

    Returns:
        The cost.
    """
    return 1.1047 * h**2 * l + 0.0481 * t * b * (_length + l)


def _compute_min_bar_height(b: float) -> float:
    """Compute the smallest bar height satisfying the bending stress constraint.

    Args:
        b: The bar thickness.

    Returns:
        The smallest bar height.
    """
    return float(np.sqrt(6 * _load * _length / (_allowable_stress * b)))


def _compute_bending_thickness(t: RealArray) -> RealArray:
    """Compute the bar thickness for which the bending stress equals its limit.

    The bending stress constraint depends only on the bar height and thickness:
    it is satisfied above this bar thickness.

    Args:
        t: The bar height.

    Returns:
        The bar thickness.
    """
    return 6 * _load * _length / (_allowable_stress * t**2)


def _compute_buckling_thickness(t: RealArray) -> RealArray:
    """Compute the bar thickness for which the buckling load equals the load.

    The buckling constraint depends only on the bar height and thickness:
    it is satisfied above this bar thickness.

    Args:
        t: The bar height.

    Returns:
        The bar thickness.
    """
    correction = 1 - t * np.sqrt(_young_modulus / _shear_modulus) / (4 * _length)
    factor = 4.013 / (6 * _length**2) * np.sqrt(_young_modulus * _shear_modulus)
    return np.cbrt(_load / (factor * t * correction))


def _compute_sine_penalty(z: RealArray, values: RealArray) -> RealArray:
    r"""Compute the sine penalty $\sin^2(\pi \sigma(z))$.

    Args:
        z: The relaxed values.
        values: The admissible values.

    Returns:
        The penalty.
    """
    index = PchipInterpolator(values, np.arange(values.size))(z)
    return np.sin(np.pi * index) ** 2


def _compute_variance_penalty(z: RealArray, values: RealArray) -> RealArray:
    """Compute the smallest variance penalty of the incremental encoding.

    For a relaxed value between two neighbouring admissible values,
    the smallest variance is reached by weighting these two values only.

    Args:
        z: The relaxed values.
        values: The admissible values.

    Returns:
        The penalty, normalized by the largest variance.
    """
    position = np.clip(np.searchsorted(values, z) - 1, 0, values.size - 2)
    lower = values[position]
    upper = values[position + 1]
    return 4 * (z - lower) * (upper - z) / (values[-1] - values[0]) ** 2


class _OuterIterate(NamedTuple):
    """An outer iterate of a penalty driver."""

    relaxed: RealArray
    """The relaxed outer iterate, as `(h, l, t, b)`."""

    rounded: RealArray
    """The rounded outer iterate, as `(h, l, t, b)`."""

    coefficient: float | None
    """The coefficient of the penalty of the bar height, `None` at re-optimization.

    The re-optimization of the real variables is the last outer iterate
    of a run with `reoptimize_continuous_variables=True`.
    """

    is_feasible: bool
    """Whether the rounded outer iterate satisfies the constraints."""


class _Run(NamedTuple):
    """The run of a penalty driver on the welded beam."""

    name: str
    """The name of the driver."""

    iterates: list[_OuterIterate]
    """The outer iterates."""

    solution: RealArray
    """The solution, as `(h, l, t, b)`."""

    cost: float
    """The cost of the solution."""

    message: str
    """The message of the driver at the end of the run."""


@contextmanager
def _record_outer_iterates(
    iterates: MutableSequence[tuple[RealArray, RealArray]],
    coefficients: MutableSequence[float | None],
) -> Generator[None, None, None]:
    """Record the outer iterates and the coefficients of a penalty driver.

    Args:
        iterates: The relaxed and rounded outer iterates, filled in by the run.
        coefficients: The coefficients of the penalty of the bar height
            of the sub-problems, filled in by the run.

    Yields:
        Nothing.
    """
    cls = BasePenaltyOptimization
    project = cls._BasePenaltyOptimization__project
    create_sub_problem = cls._BasePenaltyOptimization__create_sub_problem

    def record_projection(self: Any, x: RealArray) -> tuple[RealArray, RealArray]:
        decoding = self._BasePenaltyOptimization__decoding
        relaxed = x if decoding is None else decoding.evaluate(x)
        rounded, rounded_in_driver_space = project(self, x)
        iterates.append((relaxed.copy(), rounded.copy()))
        return rounded, rounded_in_driver_space

    def record_coefficients(self: Any, *args: Any) -> Any:
        coefficients.append(
            next(
                value
                for name, value in args[3].items()
                if name.startswith("bar_height")
            )
        )
        return create_sub_problem(self, *args)

    cls._BasePenaltyOptimization__project = record_projection
    cls._BasePenaltyOptimization__create_sub_problem = record_coefficients
    try:
        yield
    finally:
        cls._BasePenaltyOptimization__project = project
        cls._BasePenaltyOptimization__create_sub_problem = create_sub_problem


def _run_driver(name: str, settings: BaseOptimizerSettings) -> _Run:
    """Solve the welded beam problem of the tutorial with a penalty driver.

    Args:
        name: The name of the driver.
        settings: The settings of the driver.

    Returns:
        The run.
    """
    design_space = create_design_space().filter(list(_variable_names))
    scenario = MDOScenario(
        [WeldedBeam()],
        design_space,
        formulation_settings=DisciplinaryOpt_Settings(),
    )
    scenario.add_objective("cost")
    for constraint_name in _constraint_names:
        scenario.add_constraint(constraint_name, constraint_type="ineq")

    iterates = []
    coefficients = []
    with _record_outer_iterates(iterates, coefficients):
        scenario.execute(settings)

    result = scenario.optimization_result
    discipline = WeldedBeam()
    tolerance = scenario.formulation.problem.tolerances.inequality

    def check_feasibility(x: RealArray) -> bool:
        output = discipline.execute({
            name: np.array([value])
            for name, value in zip(_variable_names, x, strict=True)
        })
        return max(float(output[name][0]) for name in _constraint_names) <= tolerance

    # An extra outer iterate is the re-optimized one.
    coefficients += [None] * (len(iterates) - len(coefficients))
    return _Run(
        name,
        [
            _OuterIterate(relaxed, rounded, coefficient, check_feasibility(rounded))
            for (relaxed, rounded), coefficient in zip(
                iterates, coefficients, strict=True
            )
        ],
        result.x_opt,
        float(result.f_opt),
        result.message,
    )


def _run_drivers() -> tuple[_Run, _Run]:
    """Solve the welded beam problem with the settings of the tutorial.

    Returns:
        The runs of `SinePenaltyOptimization` and `IncrementalPenaltyOptimization`.
    """
    sub_algorithm_settings = SLSQP_Settings(max_iter=200, log_problem=False)
    sine = _run_driver(
        "SinePenaltyOptimization",
        SinePenaltyOptimization_Settings(
            strategy_settings=JoinesHouckAdditivePenalty_Settings(
                C=0.5, alpha=2.0, tolerance=1e-6
            ),
            variable_strategy_settings={
                "bar_height": JoinesHouckAdditivePenalty_Settings(
                    C=0.05, alpha=2.0, tolerance=1e-6
                )
            },
            max_iter=60,
            sub_algorithm_settings=sub_algorithm_settings,
            reoptimize_continuous_variables=True,
        ),
    )
    incremental = _run_driver(
        "IncrementalPenaltyOptimization",
        IncrementalPenaltyOptimization_Settings(
            strategy_settings=JoinesHouckAdditivePenalty_Settings(tolerance=1e-6),
            max_iter=10,
            xtol_abs=None,
            sub_algorithm_settings=sub_algorithm_settings,
        ),
    )
    return sine, incremental


def _print_runs(runs: Sequence[_Run]) -> None:
    """Print the outer iterates and the solutions of the runs.

    Args:
        runs: The runs.
    """
    for run in runs:
        sys.stdout.write(f"{run.name}: {run.message}\n")
        for k, (relaxed, rounded, coefficient, is_feasible) in enumerate(
            run.iterates, 1
        ):
            h, l, t, b = relaxed  # noqa: E741
            sys.stdout.write(
                f"  {k:2d} mu={coefficient} h={h:.4f} l={l:.5f} t={t:.4f} "
                f"b={b:.4f} rounded t={rounded[2]:g} b={rounded[3]:g} "
                f"feasible={is_feasible}\n"
            )
        h, l, t, b = run.solution  # noqa: E741
        sys.stdout.write(
            f"  solution h={h:g} l={l:.6f} t={t:g} b={b:g} cost={run.cost:.7f}\n"
        )


def _save(fig: Figure, name: str, directory: Path = _figs_dir) -> None:
    """Save a static figure with the suffix of the current theme.

    Args:
        fig: The figure.
        name: The file name of the default theme.
        directory: The directory of the figure.
    """
    path = Path(name)
    name = f"{path.stem}{_theme.suffix}{path.suffix}"
    fig.savefig(
        directory / name,
        dpi=110,
        bbox_inches="tight",
        transparent=_theme.transparent,
    )
    plt.close(fig)


def _find_local_minimum(z: RealArray, start: int) -> int:
    """Descend a sampled function from a starting index to a local minimum.

    Args:
        z: The sampled function.
        start: The starting index.

    Returns:
        The index of the local minimum.
    """
    i = start
    while True:
        if i > 0 and z[i - 1] < z[i]:
            i -= 1
        elif i < z.size - 1 and z[i + 1] < z[i]:
            i += 1
        else:
            return i


def _plot_continuation_principle() -> None:
    """Plot the penalized objective of an integer variable for increasing coefficients.

    The minimum of each penalized objective is found from the previous one,
    as the continuation does,
    and moves from the relaxed optimum to an admissible value.
    """
    z = np.linspace(0, 3, 3001)
    values = np.arange(4.0)
    objective = (z - 1.4) ** 2
    penalty = _compute_sine_penalty(z, values)
    coefficients = [(0.5 * t) ** 2 for t in range(5)]
    colors = plt.get_cmap(_theme.sequence)(np.linspace(0.1, 0.85, len(coefficients)))
    fig, ax = plt.subplots(figsize=(6, 3.4), layout="constrained")
    i_min = int(np.argmin(objective))
    for coefficient, color in zip(coefficients, colors, strict=True):
        penalized = objective + coefficient * penalty
        i_min = _find_local_minimum(penalized, i_min)
        ax.plot(z, penalized, color=color, label=rf"$\mu_t = {coefficient:g}$")
        ax.plot(z[i_min], penalized[i_min], "o", color=color, markersize=6)

    for value in values:
        ax.axvline(value, color=_theme.admissible, linewidth=0.8, linestyle=":")

    ax.set_xlim(0, 3)
    ax.set_ylim(0, 1.2)
    ax.set_xticks(values)
    ax.set_xlabel("relaxed integer variable $z$")
    ax.set_ylabel(r"$f(z) + \mu_t \sin^2(\pi z)$")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    _save(fig, "continuation_principle.png")


def _draw_dimension(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    label: str,
    offset: tuple[float, float],
) -> None:
    """Draw a dimension line with its label.

    Args:
        ax: The axes.
        start: The start of the line.
        end: The end of the line.
        label: The label of the dimension.
        offset: The offset of the label from the middle of the line.
    """
    color = plt.rcParams["text.color"]
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={
            "arrowstyle": "<->",
            "color": color,
            "linewidth": 0.8,
            "shrinkA": 0,
            "shrinkB": 0,
        },
    )
    ax.text(
        (start[0] + end[0]) / 2 + offset[0],
        (start[1] + end[1]) / 2 + offset[1],
        label,
        ha="center",
        va="center",
    )


def _project(x: float, y: float, depth: float) -> tuple[float, float]:
    """Project a point of the welded beam on the plane of the figure.

    The oblique projection draws the depth upwards and to the right.

    Args:
        x: The abscissa along the bar.
        y: The height.
        depth: The depth, from the front face of the bar.

    Returns:
        The coordinates in the plane of the figure.
    """
    return x + 0.55 * depth, y + 0.4 * depth


def _shade(color: ColorType, factor: float) -> tuple[float, float, float]:
    """Lighten or darken a color.

    Args:
        color: The color.
        factor: The weight of the white, if positive, or of the black, otherwise.

    Returns:
        The shaded color.
    """
    rgb = np.array(to_rgb(color))
    target = 1.0 if factor > 0 else 0.0
    return tuple(rgb + abs(factor) * (target - rgb))


def _draw_box(
    ax: Axes,
    x: tuple[float, float],
    y: tuple[float, float],
    depth: tuple[float, float],
    color: ColorType,
    **style: Any,
) -> None:
    """Draw the front, top and right faces of a box.

    Args:
        ax: The axes.
        x: The bounds of the abscissa.
        y: The bounds of the height.
        depth: The bounds of the depth.
        color: The color of the front face.
        **style: The style of the front face.
    """
    edge = plt.rcParams["text.color"]
    (x_0, x_1), (y_0, y_1), (d_0, d_1) = x, y, depth
    faces = (
        ([(x_0, y_0, d_0), (x_1, y_0, d_0), (x_1, y_1, d_0), (x_0, y_1, d_0)], 0.0),
        ([(x_0, y_1, d_0), (x_1, y_1, d_0), (x_1, y_1, d_1), (x_0, y_1, d_1)], 0.35),
        ([(x_1, y_0, d_0), (x_1, y_0, d_1), (x_1, y_1, d_1), (x_1, y_1, d_0)], -0.25),
    )
    for corners, factor in faces:
        ax.add_patch(
            Polygon(
                list(starmap(_project, corners)),
                facecolor=_shade(color, factor),
                edgecolor=edge,
                linewidth=0.8,
                **(style if factor == 0.0 else {}),
            )
        )


def _plot_welded_beam() -> None:
    """Plot a schematic of the welded beam with a two-sided welding.

    The bar lies against the support,
    to which two fillet welds of length $l$ fix its upper and lower edges,
    and carries a load at its free end.
    The dimensions are not to scale.
    """
    edge = plt.rcParams["text.color"]
    weld_color = _colors["bending"]
    t, b, h, l, length = 1.6, 0.7, 0.35, 2.2, 7.0  # noqa: E741
    tip = l + length
    fig, ax = plt.subplots(figsize=(7.5, 3.0), layout="constrained")

    # The support, behind the bar.
    support_color = _shade(_theme.solid, -0.15)
    _draw_box(ax, (-1.2, l), (-1.8, 1.8), (b, b + 0.8), support_color, hatch="///")

    # The lower weld, then the bar, then the upper weld,
    # so that the nearest faces are drawn last.
    for sign in (-1, 1):
        y_edge = sign * t / 2
        y_toe = y_edge + sign * h
        slope = [
            (0.0, y_toe, b),
            (l, y_toe, b),
            (l, y_edge, b - h),
            (0.0, y_edge, b - h),
        ]
        end = [(l, y_edge, b), (l, y_toe, b), (l, y_edge, b - h)]
        if sign == 1:
            _draw_box(ax, (0.0, tip), (-t / 2, t / 2), (0.0, b), _theme.solid)

        for corners, factor in ((slope, 0.0), (end, -0.3)):
            ax.add_patch(
                Polygon(
                    list(starmap(_project, corners)),
                    facecolor=_shade(weld_color, factor),
                    edgecolor=edge,
                    linewidth=0.6,
                )
            )

    # The load.
    load = _project(tip - 0.4, t / 2, b / 2)
    ax.annotate(
        "",
        xy=load,
        xytext=(load[0], load[1] + 1.4),
        arrowprops={"arrowstyle": "-|>", "color": edge, "linewidth": 1.5},
    )
    ax.text(load[0] + 0.2, load[1] + 1.0, "$F$", ha="left", va="center")

    # The dimensions.
    y_dimension = -t / 2 - 0.8
    for x in (0.0, l, tip):
        ax.plot([x, x], [-t / 2, y_dimension - 0.15], color=edge, lw=0.5, ls=":")

    _draw_dimension(ax, (0.0, y_dimension), (l, y_dimension), "$l$", (0, -0.3))
    _draw_dimension(ax, (l, y_dimension), (tip, y_dimension), "$L$", (0, -0.3))
    x_t = tip + 0.55 * b + 0.35
    _draw_dimension(ax, (x_t, -t / 2), (x_t, t / 2), "$t$", (0.3, 0))
    _draw_dimension(
        ax,
        _project(tip + 0.3, -t / 2 - 0.3, 0.0),
        _project(tip + 0.3, -t / 2 - 0.3, b),
        "$b$",
        (0.35, -0.1),
    )
    _draw_dimension(
        ax,
        _project(l + 0.25, t / 2, b),
        _project(l + 0.25, t / 2 + h, b),
        "$h$",
        (0.3, 0),
    )
    ax.text(*_project(-0.5, 1.95, b + 0.4), "support", ha="center", va="bottom")
    ax.annotate(
        "weld",
        xy=_project(0.6 * l, t / 2 + h / 3, b - h / 3),
        xytext=(l + 1.6, t / 2 + 1.0),
        color=weld_color,
        va="center",
        arrowprops={"arrowstyle": "-", "color": weld_color, "linewidth": 0.8},
    )
    ax.text(l + length / 2, 0.0, "bar", ha="center", va="center")
    ax.set_aspect("equal")
    ax.set_xlim(-1.5, tip + 1.6)
    ax.set_ylim(-2.6, 3.0)
    ax.axis("off")
    _save(fig, "welded_beam.png", _images_dir)


def _describe_feasibility(is_feasible: bool) -> str:
    """Describe the feasibility of a rounded outer iterate.

    Args:
        is_feasible: Whether the rounded outer iterate is feasible.

    Returns:
        The description.
    """
    return "feasible" if is_feasible else "infeasible"


def _describe_iterate(
    run: _Run,
    compute_penalty: Callable[[RealArray, RealArray], RealArray],
    t: RealArray,
    frame: int,
    n_frames: int,
) -> tuple[list[dict[str, Any]], str]:
    """Describe the state of a run at a step of the slider.

    Args:
        run: The run.
        compute_penalty: The function computing the penalty of the bar height.
        t: The values of the bar height to plot the penalized cost.
        frame: The index of the step of the slider.
        n_frames: The number of steps of the slider,
            the last one showing the solution.

    Returns:
        The data of the traces of the run, in the order of `_trace_styles`,
        and the status of the run.
    """
    k = min(frame, len(run.iterates) - 1)
    relaxed, rounded, coefficient, is_feasible = run.iterates[k]
    h, l, t_k, b = relaxed  # noqa: E741
    is_reoptimization = coefficient is None
    if is_reoptimization:
        h, l, t_k, b = rounded  # noqa: E741
        coefficient = 0.0

    min_t = _compute_min_bar_height(b)
    penalized = (
        _compute_cost(h, l, t, b)
        + coefficient * compute_penalty(t, _bar_heights)
        - _compute_cost(h, l, t_k, b)
    ).astype(np.float32)
    y_k = coefficient * compute_penalty(np.array([t_k]), _bar_heights)[0]
    satisfies_bending = t >= min_t
    past = run.iterates[: k + 1]
    relaxed_k = [i for i, it in enumerate(past, 1) if it.coefficient is not None]
    is_last = frame == n_frames - 1
    region_x = [_t_limits[0], min_t, min_t, _t_limits[0], _t_limits[0]]
    traces = [
        {"x": region_x, "y": [-1.0, -1.0, 1.0, 1.0, -1.0]},
        {"y": np.where(satisfies_bending, penalized, np.nan)},
        {"y": np.where(satisfies_bending, np.nan, penalized)},
        {"x": [t_k], "y": [y_k]},
        {"x": list(_t_limits), "y": [b, b]},
        {
            "x": [past[i - 1].relaxed[2] for i in relaxed_k],
            "y": [past[i - 1].relaxed[3] for i in relaxed_k],
            "text": relaxed_k,
        },
        {
            "x": [it.rounded[2] for it in past],
            "y": [it.rounded[3] for it in past],
            "text": [
                f"{i} ({_describe_feasibility(it.is_feasible)})"
                for i, it in enumerate(past, 1)
            ],
            "marker": {"symbol": [_symbols[it.is_feasible] for it in past]},
        },
        {
            "x": [rounded[2]],
            "y": [rounded[3]],
            "text": [_describe_feasibility(is_feasible)],
            "marker": {"symbol": [_symbols[is_feasible]]},
        },
        {"x": [t_k], "y": [b]},
        {
            "x": [run.solution[2]] if is_last else [],
            "y": [run.solution[3]] if is_last else [],
        },
    ]
    if is_last:
        status = (
            f"solution: t = {run.solution[2]:g}, b = {run.solution[3]:g}, "
            f"cost = {run.cost:.6f}"
        )
    elif frame >= len(run.iterates):
        status = f"stopped: {run.message}"
    elif is_reoptimization:
        status = "re-optimization of the weld length l, without penalty"
    else:
        status = (
            f"sub-problem {k + 1}: μ = {coefficient:.3g}, "
            f"rounded outer iterate {_describe_feasibility(is_feasible)}"
        )

    return traces, status


def _describe_constraints() -> list[dict[str, Any]]:
    """Describe the constraints in the plane of the bar height and thickness.

    Returns:
        The traces of the region where the bending stress or the buckling constraint
        is broken, of the boundaries of these two constraints
        and of the admissible values of the bar height and thickness.
    """
    t = np.linspace(*_t_limits, 181)
    bending = _compute_bending_thickness(t)
    buckling = _compute_buckling_thickness(t)
    t_values = _bar_heights[
        (_bar_heights >= _t_limits[0]) & (_bar_heights <= _t_limits[1])
    ]
    b_values = _bar_thicknesses[
        (_bar_thicknesses >= _b_limits[0]) & (_bar_thicknesses <= _b_limits[1])
    ]
    grid_t, grid_b = np.meshgrid(t_values, b_values)
    return [
        {
            "x": np.concatenate((t, t[::-1])),
            "y": np.concatenate((np.maximum(bending, buckling), np.zeros(t.size))),
            "mode": "lines",
            "fill": "toself",
            "fillcolor": _colors["infeasible"],
            "line": {"width": 0},
            "hoverinfo": "skip",
        },
        {
            "x": t,
            "y": bending,
            "mode": "lines",
            "line": {"color": _colors["bending"], "width": 2},
            "hovertemplate": "bending stress equal to S<br>t = %{x:.4f}, b = %{y:.4f}",
        },
        {
            "x": t,
            "y": buckling,
            "mode": "lines",
            "line": {"color": _colors["buckling"], "width": 2},
            "hovertemplate": "buckling load equal to F<br>t = %{x:.4f}, b = %{y:.4f}",
        },
        {
            "x": grid_t.ravel(),
            "y": grid_b.ravel(),
            "mode": "markers",
            "marker": {"color": _colors["admissible"], "size": 7},
            "hovertemplate": "admissible values: t = %{x:g}, b = %{y:g}",
        },
    ]


_symbols: Final[dict[bool, str]] = {True: "square", False: "square-open"}
"""The symbols of the feasible and infeasible rounded outer iterates."""

_n_main_traces: Final[int] = 4
"""The number of traces of the main panel of a run, the first ones."""

_trace_styles: Final[tuple[dict[str, Any], ...]] = (
    {
        "mode": "lines",
        "fill": "toself",
        "fillcolor": _colors["infeasible"],
        "line": {"width": 0},
        "hoverinfo": "skip",
    },
    {
        "mode": "lines",
        "line": {"color": _colors["curve"], "width": 2},
        "hovertemplate": "t = %{x:.4f}<br>relative penalized cost = %{y:.5f}",
    },
    {
        "mode": "lines",
        "line": {"color": _colors["curve"], "width": 2},
        "opacity": 0.35,
        "hovertemplate": "t = %{x:.4f}, bending stress greater than S"
        "<br>relative penalized cost = %{y:.5f}",
    },
    {
        "mode": "markers",
        "marker": {"color": _colors["curve"], "size": 11},
        "hovertemplate": "relaxed outer iterate: t = %{x:.4f}",
    },
    {
        "mode": "lines",
        "line": {"color": _colors["curve"], "width": 1, "dash": "dot"},
        "hovertemplate": "bar thickness of the panel above: b = %{y:.4f}",
    },
    {
        "mode": "lines+markers",
        "line": {"color": _colors["curve"], "width": 1},
        "marker": {"color": _colors["curve"], "size": 7},
        "opacity": 0.45,
        "hovertemplate": "relaxed outer iterate %{text}<br>t = %{x:.4f}, b = %{y:.4f}",
    },
    {
        "mode": "markers",
        "marker": {
            "color": _colors["rounded"],
            "size": 10,
            "line": {"color": _colors["rounded"], "width": 2},
        },
        "opacity": 0.45,
        "hovertemplate": "rounded outer iterate %{text}<br>t = %{x:g}, b = %{y:g}",
    },
    {
        "mode": "markers",
        "marker": {
            "color": _colors["rounded"],
            "size": 14,
            "line": {"color": _colors["rounded"], "width": 2},
        },
        "hovertemplate": "rounded outer iterate, %{text}<br>t = %{x:g}, b = %{y:g}",
    },
    {
        "mode": "markers",
        "marker": {"color": _colors["curve"], "size": 11},
        "hovertemplate": "relaxed outer iterate<br>t = %{x:.4f}, b = %{y:.4f}",
    },
    {
        "mode": "markers",
        "marker": {"color": _colors["solution"], "size": 20, "symbol": "star"},
        "hovertemplate": "solution: t = %{x:g}, b = %{y:g}",
    },
)
"""The styles of the traces of a run.

The first traces are in the main panel:
the region where the bending stress constraint is broken,
the penalized cost where this constraint is satisfied and broken,
and the relaxed outer iterate.
The other ones are in the plane of the bar height and thickness:
the bar thickness of the main panel,
the path of the relaxed outer iterates,
the previous rounded outer iterates,
the rounded outer iterate,
the relaxed outer iterate
and the solution.
"""


def _merge_style(trace: Mapping[str, Any], style: Mapping[str, Any]) -> dict[str, Any]:
    """Merge the data of a trace with its style.

    Args:
        trace: The data of the trace.
        style: The style of the trace.

    Returns:
        The properties of the trace.
    """
    properties = {**style, **trace}
    if "marker" in trace and "marker" in style:
        properties["marker"] = {**style["marker"], **trace["marker"]}

    return properties


def _plot_outer_iterates(runs: Sequence[_Run]) -> None:
    """Plot the outer iterates of the runs, with a slider.

    Args:
        runs: The runs.
    """
    n_frames = max(len(run.iterates) for run in runs) + 1
    labels = [f"{frame + 1}" for frame in range(n_frames - 1)] + ["solution"]
    penalties = (_compute_sine_penalty, _compute_variance_penalty)
    t = np.linspace(*_t_limits, 361)
    # The main panel and the plane of the bar height and thickness of each run,
    # from the top.
    axes = ("", "2", "3", "4")
    planes = ("2", "4")
    domains = ((0.8, 0.97), (0.57, 0.775), (0.3, 0.47), (0.07, 0.275))
    shapes = []
    for i_axis in axes:
        for values, limits, is_horizontal in (
            (_bar_heights, _t_limits, False),
            (_bar_thicknesses, _b_limits, True),
        ):
            if is_horizontal and i_axis not in planes:
                continue

            midpoints = (values[1:] + values[:-1]) / 2
            for points, is_admissible in ((values, True), (midpoints, False)):
                for value in points[(points >= limits[0]) & (points <= limits[1])]:
                    line = {
                        "color": _colors["admissible"],
                        "width": 1,
                        "dash": "solid" if is_admissible else "dash",
                    }
                    if is_horizontal:
                        position = {
                            "xref": f"x{i_axis} domain",
                            "yref": f"y{i_axis}",
                            "x0": 0,
                            "x1": 1,
                            "y0": value,
                            "y1": value,
                        }
                    else:
                        position = {
                            "xref": f"x{i_axis}",
                            "yref": f"y{i_axis} domain",
                            "x0": value,
                            "x1": value,
                            "y0": 0,
                            "y1": 1,
                        }
                    shapes.append({
                        "type": "line",
                        **position,
                        "line": line,
                        "layer": "below",
                    })

    static_annotations = [
        {
            "text": "upper panels: penalized cost along t "
            "at the bar thickness b of the dotted line below"
            "<br>shaded: bending stress greater than S, "
            "or buckling load less than F in the lower panels"
            "<br>solid lines: admissible values; dashed lines: midpoints"
            "<br>hollow squares: infeasible rounded outer iterates; star: solution",
            "xref": "paper",
            "yref": "paper",
            "x": 0.5,
            "y": -0.02,
            "xanchor": "center",
            "yanchor": "top",
            "showarrow": False,
            "font": {"size": 11},
        }
    ]
    for i_axis in planes:
        for text, color, t_label, compute_b, x_anchor in (
            ("\u03c3 = S", "bending", 8.165, _compute_bending_thickness, "left"),
            ("buckling", "buckling", 8.335, _compute_buckling_thickness, "right"),
        ):
            static_annotations.append({
                "text": text,
                "xref": f"x{i_axis}",
                "yref": f"y{i_axis}",
                "x": t_label,
                "y": float(compute_b(np.array(t_label))),
                "xanchor": x_anchor,
                "yanchor": "bottom",
                "showarrow": False,
                "font": {"size": 11, "color": _colors[color]},
            })

    # The traces of the constraints come first, so that they lie below the others.
    data = [
        go.Scatter(**trace, xaxis=f"x{i_axis}", yaxis=f"y{i_axis}", showlegend=False)
        for i_axis in planes
        for trace in _describe_constraints()
    ]
    n_static_traces = len(data)
    frames = []
    for frame in range(n_frames):
        frame_data = []
        annotations = list(static_annotations)
        for i_run, (run, compute_penalty) in enumerate(
            zip(runs, penalties, strict=True)
        ):
            traces, status = _describe_iterate(run, compute_penalty, t, frame, n_frames)
            # The frames hold only the data changing from one step to the next.
            frame_data.extend(go.Scatter(**trace) for trace in traces)
            if frame == 0:
                for i_trace, (trace, style) in enumerate(
                    zip(traces, _trace_styles, strict=True)
                ):
                    axis = axes[2 * i_run + (i_trace >= _n_main_traces)]
                    data.append(
                        go.Scatter(
                            **_merge_style({"x": t, **trace}, style),
                            xaxis=f"x{axis}",
                            yaxis=f"y{axis}",
                            showlegend=False,
                            name="",
                        )
                    )

            annotations.append({
                "text": f"<b>{run.name}</b> — {status}",
                "xref": "paper",
                "yref": "paper",
                "x": 0,
                "y": domains[2 * i_run][1] + 0.005,
                "xanchor": "left",
                "yanchor": "bottom",
                "showarrow": False,
                "font": {"size": 13},
            })

        frames.append(
            go.Frame(
                data=frame_data,
                traces=list(range(n_static_traces, n_static_traces + len(frame_data))),
                name=str(frame),
                layout={"annotations": annotations},
            )
        )

    axis_style = {"showline": True, "mirror": True, "ticks": "outside"}
    layout = {
        "height": 1000,
        "margin": {"l": 70, "r": 20, "t": 30, "b": 180},
        "hovermode": "closest",
        "shapes": shapes,
        "annotations": frames[0].layout.annotations,
        "sliders": [
            {
                "active": 0,
                "x": 0.1,
                "len": 0.9,
                "y": -0.1,
                "yanchor": "top",
                "pad": {"t": 30},
                "currentvalue": {"prefix": "outer iterate: ", "font": {"size": 13}},
                "steps": [
                    {
                        "method": "animate",
                        "label": label,
                        "args": [
                            [str(frame)],
                            {
                                "mode": "immediate",
                                "frame": {"duration": 0, "redraw": True},
                                "transition": {"duration": 0},
                            },
                        ],
                    }
                    for frame, label in enumerate(labels)
                ],
            }
        ],
        "updatemenus": [
            {
                "type": "buttons",
                "direction": "left",
                "showactive": False,
                # The buttons lie in the left margin, beside the slider.
                "x": -0.1,
                "y": -0.1,
                "xanchor": "left",
                "yanchor": "top",
                "pad": {"t": 55},
                "buttons": [
                    {
                        "label": "▶",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {"duration": 800, "redraw": True},
                                "fromcurrent": True,
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                    {
                        "label": "❚❚",
                        "method": "animate",
                        "args": [
                            [None],
                            {
                                "mode": "immediate",
                                "frame": {"duration": 0, "redraw": False},
                            },
                        ],
                    },
                ],
            }
        ],
    }
    for i_axis, domain in zip(axes, domains, strict=True):
        is_plane = i_axis in planes
        layout[f"xaxis{i_axis}"] = {
            **axis_style,
            "anchor": f"y{i_axis}",
            "range": _t_limits,
            # The planes show the values of the bar height.
            "showticklabels": is_plane,
            "title": {"text": "bar height t" if i_axis == "4" else ""},
            **({} if i_axis == "" else {"matches": "x"}),
        }
        layout[f"yaxis{i_axis}"] = {
            **axis_style,
            "anchor": f"x{i_axis}",
            "domain": domain,
            **(
                {"range": _b_limits, "title": {"text": "bar thickness b"}}
                if is_plane
                else {
                    "range": _y_limits,
                    "title": {"text": "penalized cost<br>(relative)"},
                }
            ),
        }

    fig = go.Figure(data=data, frames=frames, layout=layout)
    html = fig.to_html(
        include_plotlyjs="cdn",
        full_html=True,
        auto_play=False,
        default_width="100%",
        default_height="100%",
        config={"displaylogo": False, "responsive": True},
        post_script=_theme_script,
        # A fixed identifier keeps the page unchanged from one run to the next.
        div_id="penalty-drivers-welded-beam",
    )
    html = html.replace(
        "<head>",
        "<head><style>html, body {margin: 0; height: 100%; overflow: hidden;}</style>",
        1,
    )
    # The hooks of the repository strip the trailing whitespaces.
    html = "\n".join(line.rstrip() for line in html.splitlines())
    (_images_dir / "penalty_drivers_welded_beam.html").write_text(
        f"{html}\n", encoding="utf8", newline="\n"
    )


def _main() -> None:
    """Generate the figures and print the checks."""
    _figs_dir.mkdir(parents=True, exist_ok=True)
    _images_dir.mkdir(parents=True, exist_ok=True)
    runs = _run_drivers()
    _print_runs(runs)
    global _theme
    for theme in _themes:
        _theme = theme
        with plt.style.context(theme.style):
            _plot_continuation_principle()
            _plot_welded_beam()

    _plot_outer_iterates(runs)


if __name__ == "__main__":
    _main()
