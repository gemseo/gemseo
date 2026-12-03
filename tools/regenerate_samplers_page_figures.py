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
"""Generate the figures of the page on samplers of the user guide.

The figures illustrate
classical, space-filling and special designs of experiments (DOE)
in the unit square or cube,
and the mapping of the unit interval onto the variables of a design space.
They are written in `docs/user_guide/concepts/algorithms/figs/`
and are committed with the documentation:
the documentation build does not run this script,
which must be run by hand from the root of the repository:

    uv run --extra all python tools/regenerate_samplers_page_figures.py

It also prints the numbers of samples of several DOE algorithms
and the quality measures of the space-filling designs,
in order to check the formulas written in the page.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Final
from typing import NamedTuple

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import ConnectionPatch

from gemseo import compute_doe
from gemseo.doe import DiagonalDOE_Settings
from gemseo.doe import Halton_Settings
from gemseo.doe import LHS_Settings
from gemseo.doe import MC_Settings
from gemseo.doe import MorrisDOE_Settings
from gemseo.doe import OATDOE_Settings
from gemseo.doe import OT_AXIAL_Settings
from gemseo.doe import OT_COMPOSITE_Settings
from gemseo.doe import OT_FACTORIAL_Settings
from gemseo.doe import OT_LHS_Settings
from gemseo.doe import OT_OPT_LHS_Settings
from gemseo.doe import OT_SOBOL_INDICES_Settings
from gemseo.doe import OT_SOBOL_Settings
from gemseo.doe import PYDOE_BBDESIGN_Settings
from gemseo.doe import PYDOE_CCDESIGN_Settings
from gemseo.doe import PYDOE_FF2N_Settings
from gemseo.doe import PYDOE_FULLFACT_Settings
from gemseo.doe import PYDOE_LHS_Settings
from gemseo.doe import PYDOE_PBDESIGN_Settings
from gemseo.doe import Sobol_Settings
from gemseo.doe.doe_quality import compute_discrepancy
from gemseo.doe.doe_quality import compute_mindist_criterion
from gemseo.space import DesignSpace

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping
    from collections.abc import Sequence

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from gemseo.doe.core.base_doe_settings import BaseDOESettings
    from gemseo.util.typing import RealArray

_figs_dir: Final[Path] = (
    Path(__file__).parent.parent / "docs/user_guide/concepts/algorithms/figs"
)
"""The output directory."""


class Theme(NamedTuple):
    """The colors and the style of the figures of a theme of the documentation."""

    suffix: str
    """The suffix of the file names."""

    style: str
    """The Matplotlib style."""

    transparent: bool
    """Whether the background of the figures is transparent."""

    marker: str
    """The color of the markers."""

    grid: str
    """The color of the grids."""

    cube: str
    """The color of the edges of the unit cube."""

    path: str
    """The color of the paths linking points."""

    sequence: tuple[str, str, str]
    """The colors of the chunks of the Sobol' sequence."""

    sequence_edge: str
    """The color of the edges of the markers of the Sobol' sequence."""

    accent: str
    """The color of the annotations of the variable mapping."""

    cell_edge: str
    """The color of the separators of the cells."""

    blues_range: tuple[float, float]
    """The range of the colormap "Blues" used to fill the cells."""

    real_limits: tuple[float, float]
    """The limits of the colormap "Blues" for the real variable."""

    pane: tuple[float, float, float, float] | None
    """The RGBA color of the panes of the 3D axes, or `None` for the style one."""


_themes: Final[tuple[Theme, ...]] = (
    Theme(
        "",
        "default",
        False,
        "#1f77b4",
        "#dddddd",
        "#bbbbbb",
        "#888888",
        ("#08306b", "#4292c6", "#c6dbef"),
        "#555555",
        "#08306b",
        "white",
        (0.25, 0.7),
        (-1.5, 4.5),
        None,
    ),
    Theme(
        "_dark",
        "dark_background",
        True,
        "#5eb0ef",
        "#3d4350",
        "#6b7385",
        "#9aa3b5",
        ("#2171b5", "#6baed6", "#deebf7"),
        "#aab2c2",
        "#9ecae1",
        "#1e2129",
        (0.55, 0.85),
        (-4.0, 3.5),
        (1.0, 1.0, 1.0, 0.04),
    ),
)
"""The themes, the first one being the default."""

_theme: Theme = _themes[0]
"""The theme of the figures being drawn."""

_marker_size: Final[int] = 18
"""The size of the markers."""

_panel_width: Final[float] = 3.0
"""The width of a panel, in inches."""

_seed: Final[int] = 123
"""The seed of the random algorithms."""

_n_samples: Final[int] = 64
"""The default number of samples."""

_times: Final[str] = "\N{MULTIPLICATION SIGN}"
"""The multiplication sign, to annotate repeated points."""


def sample(dimension: int, settings: BaseDOESettings) -> RealArray:
    """Sample the unit hypercube.

    Args:
        dimension: The dimension of the hypercube.
        settings: The settings of the DOE algorithm.

    Returns:
        The samples.
    """
    return compute_doe(dimension, settings_model=settings)


def compute_quality(samples: RealArray) -> str:
    """Return the quality measures of samples as a title line.

    Args:
        samples: The samples.

    Returns:
        The centered discrepancy and the minimum distance.
    """
    cd = compute_discrepancy(samples, type_name="CD")
    mindist = compute_mindist_criterion(samples)
    return f"CD = {cd:.1e}, min dist = {mindist:.3f}"


def make_figure(n_rows: int, n_cols: int) -> tuple[Figure, np.ndarray]:
    """Create a figure with square panels.

    Args:
        n_rows: The number of rows.
        n_cols: The number of columns.

    Returns:
        The figure and the 2D array of axes.
    """
    return plt.subplots(
        n_rows,
        n_cols,
        figsize=(_panel_width * n_cols, _panel_width * n_rows + 0.5 * n_rows),
        squeeze=False,
        layout="constrained",
    )


def style_axes(ax: Axes, title: str, margin: float = 0.03) -> None:
    """Apply the common style to a 2D panel.

    Args:
        ax: The axes.
        title: The title.
        margin: The margin around the unit square.
    """
    ax.set_xlim(-margin, 1 + margin)
    ax.set_ylim(-margin, 1 + margin)
    ax.set_aspect("equal")
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.grid(color=_theme.grid, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("$u_1$")
    ax.set_ylabel("$u_2$")
    ax.set_title(title, fontsize=9)
    ax.tick_params(labelsize=8)


def find_repeated_points(samples: RealArray) -> tuple[RealArray, np.ndarray]:
    """Find the points appearing several times in samples.

    Args:
        samples: The samples.

    Returns:
        The repeated points and their multiplicities.
    """
    points, counts = np.unique(np.round(samples, 9), axis=0, return_counts=True)
    is_repeated = counts > 1
    return points[is_repeated], counts[is_repeated]


def scatter(ax: Axes, samples: RealArray, **kwargs: object) -> None:
    """Draw the samples and annotate the multiplicity of repeated points.

    Args:
        ax: The axes.
        samples: The samples.
        **kwargs: The options of `scatter`.
    """
    kwargs.setdefault("color", _theme.marker)
    ax.scatter(samples[:, 0], samples[:, 1], s=_marker_size, zorder=3, **kwargs)
    for point, n_repeats in zip(*find_repeated_points(samples), strict=True):
        ax.annotate(
            f"{_times}{n_repeats}",
            point,
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
            zorder=4,
        )


def save(fig: Figure, name: str) -> None:
    """Save a figure with the suffix of the current theme.

    Args:
        fig: The figure.
        name: The file name of the default theme.
    """
    path = Path(name)
    name = f"{path.stem}{_theme.suffix}{path.suffix}"
    fig.savefig(
        _figs_dir / name,
        dpi=110,
        bbox_inches="tight",
        transparent=_theme.transparent,
    )
    plt.close(fig)
    print(f"Saved {name}")


def plot_designs_2d(designs: Mapping[str, BaseDOESettings], margin: float) -> None:
    """Draw each design in 2D in its own figure.

    Args:
        designs: The settings of the DOE algorithms bound to the figure file names.
        margin: The margin around the unit square.
    """
    for file_name, settings in designs.items():
        fig, axes = make_figure(1, 1)
        samples = sample(2, settings)
        scatter(axes[0, 0], samples)
        style_axes(axes[0, 0], f"{len(samples)} samples", margin=margin)
        save(fig, file_name)


def plot_classical_designs() -> None:
    """Draw the classical designs in 2D."""
    levels = (0.5, 1.0)
    plot_designs_2d(
        {
            "doe_full_factorial.png": PYDOE_FULLFACT_Settings(levels=5),
            "doe_two_level_full_factorial.png": PYDOE_FF2N_Settings(),
            "doe_axial.png": OT_AXIAL_Settings(levels=levels),
            "doe_factorial.png": OT_FACTORIAL_Settings(levels=levels),
            "doe_composite.png": OT_COMPOSITE_Settings(levels=levels),
            "doe_central_composite.png": PYDOE_CCDESIGN_Settings(),
        },
        margin=0.25,
    )


def plot_design_3d(settings: BaseDOESettings, file_name: str) -> None:
    """Draw a design in 3D in its own figure.

    Args:
        settings: The settings of the DOE algorithm.
        file_name: The name of the figure file.
    """
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    samples = sample(3, settings)
    fig = plt.figure(figsize=(4.5, 4.5))
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    for a, b in combinations(corners, 2):
        if np.abs(a - b).sum() == 1:
            ax.plot(
                *zip(a, b, strict=False), color=_theme.cube, linewidth=0.8, zorder=1
            )
    ax.scatter(
        *samples.T, s=_marker_size * 2, color=_theme.marker, depthshade=False, zorder=3
    )
    for point, n_repeats in zip(*find_repeated_points(samples), strict=True):
        ax.text(*(point + 0.05), f"{_times}{n_repeats}", fontsize=8)
    ax.set_xlabel("$u_1$")
    ax.set_ylabel("$u_2$")
    ax.set_zlabel("$u_3$")
    for set_ticks in (ax.set_xticks, ax.set_yticks, ax.set_zticks):
        set_ticks([0, 0.5, 1])
    ax.set_box_aspect((1, 1, 1))
    if _theme.pane is not None:
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color(_theme.pane)
    ax.set_title(f"{len(samples)} samples", fontsize=9)
    save(fig, file_name)


def plot_classical_designs_3d() -> None:
    """Draw the Plackett-Burman and Box-Behnken designs in 3D."""
    plot_design_3d(PYDOE_PBDESIGN_Settings(), "doe_plackett_burman.png")
    plot_design_3d(PYDOE_BBDESIGN_Settings(), "doe_box_behnken.png")


def plot_space_filling_designs() -> None:
    """Draw four space-filling designs and print their quality."""
    designs = {
        "Monte Carlo": MC_Settings(n_samples=_n_samples, seed=_seed),
        "LHS": LHS_Settings(n_samples=_n_samples, seed=_seed, scramble=True),
        "Sobol'": Sobol_Settings(n_samples=_n_samples, seed=_seed, scramble=True),
        "Halton": Halton_Settings(n_samples=_n_samples, seed=_seed),
    }
    fig, axes = make_figure(2, 2)
    for ax, (name, settings) in zip(axes.ravel(), designs.items(), strict=False):
        samples = sample(2, settings)
        scatter(ax, samples)
        quality = compute_quality(samples)
        style_axes(ax, f"{name}\n{quality}")
        print(f"space filling | {name:12s} | {quality}")
    save(fig, "doe_space_filling.png")


def plot_lhs_designs() -> None:
    """Draw an LHS and an optimized LHS of 10 samples with the strata."""
    n = 10
    designs = {
        "doe_lhs.png": OT_LHS_Settings(n_samples=n, seed=_seed),
        "doe_optimized_lhs.png": OT_OPT_LHS_Settings(n_samples=n, seed=_seed),
    }
    for file_name, settings in designs.items():
        fig, axes = make_figure(1, 1)
        ax = axes[0, 0]
        samples = sample(2, settings)
        scatter(ax, samples)
        quality = compute_quality(samples)
        style_axes(ax, f"{len(samples)} samples\n{quality}")
        ticks = np.linspace(0, 1, n + 1)
        ax.set_xticks(ticks, minor=True)
        ax.set_yticks(ticks, minor=True)
        ax.grid(visible=False, which="major")
        ax.grid(visible=True, which="minor", color=_theme.grid, linewidth=0.8)
        ax.tick_params(which="minor", length=0)
        print(f"lhs strata    | {file_name:22s} | {quality}")
        save(fig, file_name)


def plot_sobol_sequence() -> None:
    """Draw the first points of a Sobol' sequence by chunks."""
    samples = sample(2, OT_SOBOL_Settings(n_samples=_n_samples))
    for n in (16, 32):
        prefix = sample(2, OT_SOBOL_Settings(n_samples=n))
        print(
            f"sobol prefix n={n} equals first rows of n={_n_samples}: "
            f"{np.allclose(prefix, samples[:n])}"
        )
    chunks = list(zip((0, 16, 32), (16, 32, 64), _theme.sequence, strict=True))
    fig, axes = make_figure(1, 3)
    for ax, n in zip(axes[0], (16, 32, 64), strict=False):
        for start, stop, color in chunks:
            if start < n:
                scatter(
                    ax,
                    samples[start:stop],
                    color=color,
                    edgecolor=_theme.sequence_edge,
                    linewidth=0.4,
                )
        style_axes(ax, f"Sobol', first {n} points")
    save(fig, "doe_sobol_sequence.png")


def plot_scrambling() -> None:
    """Draw the projections of Halton sequences onto the last two dimensions."""
    d = 40
    n = 256
    designs = {
        "Halton": Halton_Settings(n_samples=n, scramble=False),
        "Scrambled Halton": Halton_Settings(n_samples=n, seed=_seed, scramble=True),
    }
    fig, axes = make_figure(1, 2)
    for ax, (name, settings) in zip(axes[0], designs.items(), strict=False):
        samples = sample(d, settings)[:, -2:]
        scatter(ax, samples)
        style_axes(ax, f"{name}, dims {d - 1}-{d}")
        ax.set_xlabel(f"$u_{{{d - 1}}}$")
        ax.set_ylabel(f"$u_{{{d}}}$")
    save(fig, "doe_scrambling.png")


def plot_diagonal_design() -> None:
    """Draw the diagonal design."""
    plot_designs_2d({"doe_diagonal.png": DiagonalDOE_Settings(n_samples=10)}, 0.03)


def plot_oat_design() -> None:
    """Draw the one-at-a-time design."""
    fig, axes = make_figure(1, 1)
    ax = axes[0, 0]
    initial_point = np.array([0.3, 0.4])
    samples = sample(2, OATDOE_Settings(initial_point=initial_point, step=0.2))
    ax.plot(*samples.T, color=_theme.path, linewidth=0.8, zorder=2)
    scatter(ax, samples)
    ax.annotate(
        "initial point",
        samples[0],
        xytext=(6, -12),
        textcoords="offset points",
        fontsize=8,
    )
    style_axes(ax, f"{len(samples)} samples")
    save(fig, "doe_oat.png")


def plot_morris_design() -> None:
    """Draw the Morris design."""
    fig, axes = make_figure(1, 1)
    ax = axes[0, 0]
    samples = sample(
        2,
        MorrisDOE_Settings(
            n_samples=12,
            step=0.15,
            doe_algo_settings=PYDOE_LHS_Settings(seed=_seed),
        ),
    )
    trajectories = samples.reshape(-1, 3, 2)
    for trajectory in trajectories:
        ax.plot(*trajectory.T, color=_theme.path, linewidth=0.8, zorder=2)
    scatter(ax, samples)
    style_axes(ax, f"{len(trajectories)} trajectories, {len(samples)} samples")
    save(fig, "doe_morris.png")


def map_unit_interval(space: DesignSpace, n_points: int) -> tuple[RealArray, RealArray]:
    """Map a regular grid of the unit interval onto a one-dimensional space.

    The diagonal DOE samples the unit interval regularly,
    so the samples are the images of the grid by the mapping of the space.

    Args:
        space: The space with a single variable of size 1.
        n_points: The number of points of the grid.

    Returns:
        The grid of the unit interval and its image.
    """
    grid = np.linspace(0, 1, n_points)
    settings = DiagonalDOE_Settings(n_samples=n_points)
    return grid, compute_doe(space, settings_model=settings).ravel()


def find_cells(grid: RealArray, values: RealArray) -> list[tuple[float, float, float]]:
    """Find the cells of the unit interval mapped to the same value.

    Args:
        grid: The regular grid of the unit interval.
        values: The image of the grid.

    Returns:
        The cells as `(start, stop, value)`,
        the edges being halfway between two grid points of different values.
    """
    changes = np.flatnonzero(np.diff(values)) + 1
    edges = [0.0, *((grid[changes - 1] + grid[changes]) / 2), 1.0]
    starts = [0, *changes]
    return [(edges[k], edges[k + 1], values[start]) for k, start in enumerate(starts)]


def draw_cells(
    ax: Axes, cells: list[tuple[float, float, float]], labels: Sequence[str]
) -> None:
    """Draw the cells of the unit interval with their values and widths.

    Args:
        ax: The axes.
        cells: The cells as `(start, stop, value)`.
        labels: The label of each cell.
    """
    colors = plt.get_cmap("Blues")(np.linspace(*_theme.blues_range, len(cells)))
    for (start, stop, _), label, color in zip(cells, labels, colors, strict=True):
        ax.axvspan(
            start, stop, ymin=0.15, ymax=0.85, color=color, ec=_theme.cell_edge, lw=2
        )
        middle = (start + stop) / 2
        ax.text(middle, 0.62, label, ha="center", va="center", fontsize=10)
        width = Fraction(stop - start).limit_denominator(12)
        ax.text(middle, 0.32, f"width {width}", ha="center", va="center", fontsize=8)


def style_strip(ax: Axes, title: str, x_limits: tuple[float, float] = (0, 1)) -> None:
    """Apply the common style to a horizontal strip.

    Args:
        ax: The axes.
        title: The title, written on the left.
        x_limits: The limits of the horizontal axis.
    """
    ax.set_xlim(*x_limits)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_ylabel(title, rotation=0, ha="right", va="center", fontsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(labelsize=8, length=0)


def plot_variable_mapping() -> None:
    """Draw the mapping of the unit interval onto the variables of a design space.

    The real, integer, categorical and discrete variables are mapped by GEMSEO.
    """
    n_points = 1201
    labels = ("A", "B", "C")
    choices = (10, 29, 30)
    spaces = {name: DesignSpace() for name in ("real", "integer", "cat", "discrete")}
    spaces["real"].add_real_variable("x", lower_bound=0.0, upper_bound=3.0)
    spaces["integer"].add_integer_variable("x", lower_bound=0, upper_bound=3)
    spaces["cat"].add_categorical_variable("x", labels)
    spaces["discrete"].add_discrete_variable("x", choices)

    fig, axes = plt.subplots(
        5,
        1,
        figsize=(7.5, 5.0),
        layout="constrained",
        height_ratios=(1, 1, 1, 1, 0.9),
    )
    ax = axes[0]
    grid, values = map_unit_interval(spaces["real"], n_points)
    ax.imshow(
        values[np.newaxis, :],
        extent=(0, 1, 0.15, 0.85),
        aspect="auto",
        cmap="Blues",
        vmin=_theme.real_limits[0],
        vmax=_theme.real_limits[1],
    )
    for value in range(4):
        u = value / 3
        ax.plot([u, u], [0.15, 0.3], color=_theme.accent, linewidth=1)
        ax.text(u, 0.5, f"{value}", ha=("left", "center", "center", "right")[value])
    style_strip(ax, "real\n$[0, 3]$")
    ticks = [Fraction(k, 6) for k in range(7)]
    ax.set_xticks([float(tick) for tick in ticks], [f"{tick}" for tick in ticks])
    ax.xaxis.tick_top()
    ax.set_xlabel("$u$", fontsize=9)
    ax.xaxis.set_label_position("top")

    ax = axes[1]
    cells = find_cells(*map_unit_interval(spaces["integer"], n_points))
    draw_cells(ax, cells, [f"{value:.0f}" for *_, value in cells])
    style_strip(ax, "integer\n$\\{0,\\ldots,3\\}$")
    ax.set_xticks([])

    ax = axes[2]
    cells = find_cells(*map_unit_interval(spaces["cat"], n_points))
    draw_cells(ax, cells, [labels[int(value)] for *_, value in cells])
    centers = [(i + 0.5) / len(labels) for i in range(len(labels))]
    ax.plot(centers, [0.06] * len(centers), "^", color=_theme.accent, markersize=6)
    style_strip(ax, "categorical\nA, B, C")
    ax.set_xticks([])

    ax = axes[3]
    grid, values = map_unit_interval(spaces["discrete"], n_points)
    positions = np.searchsorted(choices, values)
    cells = find_cells(grid, positions)
    draw_cells(ax, cells, [f"{choices[int(value)]}" for *_, value in cells])
    style_strip(ax, "discrete\n10, 29, 30")
    ax.set_xticks([])

    ax_values = axes[4]
    style_strip(ax_values, "discrete\nvalues", (choices[0] - 1, choices[-1] + 1))
    ax_values.axhline(0.3, color=_theme.sequence_edge, linewidth=0.8)
    ax_values.plot(choices, [0.3] * len(choices), "o", color=_theme.accent)
    for choice in choices:
        ax_values.text(choice, 0.0, f"{choice}", ha="center", va="center", fontsize=8)
    ax_values.set_xticks([])
    for (start, stop, _), choice in zip(cells, choices, strict=True):
        connection = ConnectionPatch(
            xyA=((start + stop) / 2, 0.15),
            coordsA=ax.transData,
            xyB=(choice, 0.38),
            coordsB=ax_values.transData,
            color=_theme.path,
            linewidth=0.8,
        )
        # The connection is kept out of the tight bounding box,
        # whose computation would use its coordinates before the layout.
        connection.set_in_layout(False)
        fig.add_artist(connection)
    save(fig, "doe_variable_mapping.png")


def print_count_table() -> None:
    """Print the numbers of samples of several algorithms."""
    default_ccd = PYDOE_CCDESIGN_Settings()
    print(
        "CCD defaults:",
        f"center={default_ccd.center}, alpha={default_ccd.alpha.value}, "
        f"face={default_ccd.face.value}",
    )
    levels = {"1 level": (0.5,), "2 levels": (0.5, 1.0)}
    rows: dict[str, Callable[[], BaseDOESettings]] = {
        "BBDESIGN default": PYDOE_BBDESIGN_Settings,
        "BBDESIGN center=1": lambda: PYDOE_BBDESIGN_Settings(center=1),
        "CCDESIGN default": PYDOE_CCDESIGN_Settings,
        "CCDESIGN center=(1,1)": lambda: PYDOE_CCDESIGN_Settings(center=(1, 1)),
        "FF2N": PYDOE_FF2N_Settings,
        "PBDESIGN": PYDOE_PBDESIGN_Settings,
        "MorrisDOE default": MorrisDOE_Settings,
        "SOBOL_INDICES n=100, 2nd order": lambda: OT_SOBOL_INDICES_Settings(
            n_samples=100, eval_second_order=True
        ),
        "SOBOL_INDICES n=100, 1st order": lambda: OT_SOBOL_INDICES_Settings(
            n_samples=100, eval_second_order=False
        ),
        "SOBOL_INDICES n=1000, 2nd order": lambda: OT_SOBOL_INDICES_Settings(
            n_samples=1000, eval_second_order=True
        ),
        "SOBOL_INDICES n=1000, 1st order": lambda: OT_SOBOL_INDICES_Settings(
            n_samples=1000, eval_second_order=False
        ),
    }
    for label, level in levels.items():
        rows[f"OT_AXIAL {label}"] = lambda level=level: OT_AXIAL_Settings(levels=level)
        rows[f"OT_FACTORIAL {label}"] = lambda level=level: OT_FACTORIAL_Settings(
            levels=level
        )
        rows[f"OT_COMPOSITE {label}"] = lambda level=level: OT_COMPOSITE_Settings(
            levels=level
        )
    dimensions = (2, 3, 4, 5)
    header = "".join(f"{f'd={d}':>8s}" for d in dimensions)
    print(f"{'algorithm':32s}{header}")
    for label, factory in rows.items():
        cells = []
        for dimension in dimensions:
            try:
                cells.append(str(len(sample(dimension, factory()))))
            except ValueError as error:
                # Some algorithms do not support some dimensions,
                # e.g. Box-Behnken requires at least 3 variables;
                # a pydantic ValidationError is a ValueError.
                cells.append(f"err:{type(error).__name__}"[:7])
        row = "".join(f"{cell:>8s}" for cell in cells)
        print(f"{label:32s}{row}")


def main() -> None:
    """Generate the figures of each theme and print the checks."""
    _figs_dir.mkdir(parents=True, exist_ok=True)
    global _theme  # noqa: PLW0603
    print_count_table()
    for theme in _themes:
        _theme = theme
        with plt.style.context(theme.style):
            plot_variable_mapping()
            plot_classical_designs()
            plot_classical_designs_3d()
            plot_space_filling_designs()
            plot_lhs_designs()
            plot_sobol_sequence()
            plot_scrambling()
            plot_diagonal_design()
            plot_oat_design()
            plot_morris_design()


if __name__ == "__main__":
    main()
