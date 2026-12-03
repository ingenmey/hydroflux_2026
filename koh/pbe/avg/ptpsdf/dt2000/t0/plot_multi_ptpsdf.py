#!/usr/bin/env python3
"""Plot multiple 2D probability distributions in one image.

Each species contributes only its highest-probability-density region (HDR):
KEEP_MASS is the fraction of that species' total probability contained in
its plotted region (NOT a fraction of the number of pixels).

Every species has its own discrete WHITE -> SPECIES COLOR scale, beginning
at the HDR cutoff. Outside the region, that species contributes pure white.
When species overlap, their RGB colors are multiplied, making the result
independent of drawing order. All color bars go into a separate *_box.png.

Place this file beside the .dat files and run: python3 plot_multi_ptpsdf.py
Requires: numpy, matplotlib, scipy.
"""

# ------- EDIT THESE SETTINGS -------
DATASETS = [
    {"file": "ptpsdf_t-100to100_H-H_g1.dat",        "name": "H-H (g1)",       "color": "#CC79A7", "keep_mass": 0.10},
    {"file": "ptpsdf_t-100to100_K-K_g2.dat",        "name": "K-K (g2)",       "color": "#009E73", "keep_mass": 0.10},
    {"file": "ptpsdf_t-100to100_O-O_g3.dat",        "name": "O-O (g3)",       "color": "#D55E00", "keep_mass": 0.10},
    {"file": "ptpsdf_t-100to100_H3O2-outer-H.dat",  "name": "H3O2 outer H",   "color": "#0072B2", "keep_mass": 0.90},
    {"file": "ptpsdf_t-100to100_transferred-H.dat", "name": "Transferred H",  "color": "#0072B2", "keep_mass": 0.90},
]
# Optional dataset-specific overrides: "value_min", "value_max", "gamma".
# If not provided, shared settings below apply. In automatic mode, each
# color scale runs from that species' HDR cutoff to its maximum.

OUTPUT_FILE = "ptpsdf_combined_HDR.png"
TITLE = r"PBE, $-0.05\,\text{ps}$ to $0.05\,\text{ps}$"
X_TITLE = r"$r$ / pm"
Y_TITLE = r"$z$ / pm"
VALUE_TITLE = "Probability"
X_SCALE = 100.0
Y_SCALE = 100.0
VALUE_SCALE = 1.0
X_MIN = -500.0
X_MAX = 500.0
Y_MIN = -500.0
Y_MAX = 500.0
X_TICS = None
Y_TICS = None
MINOR_DIVISIONS = 2

# As in the original script, this controls the displayed value range.
# AUTO=True: each species' minimum is its HDR cutoff and maximum is its peak.
# AUTO=False: VALUE_MIN/MAX are shared defaults, optionally overridden for
# each dataset. Values at or below the HDR cutoff ALWAYS remain white.
AUTO_VALUE_RANGE = True
VALUE_MIN = 0.0
VALUE_MAX = 1.0

SMOOTHING_MODE = "both"        # "none", "gaussian", "rebin", or "both"
SIGMA_X = 0.05                # Gaussian sigma in unscaled Angstroms
SIGMA_Y = 0.05
REBIN_X = 2
REBIN_Y = 2
REBIN_OPERATION = "sum"     # "sum" or "mean"
RENORMALIZE = True
UPSAMPLE_FACTOR = 16
UPSAMPLE_ORDER = 3

DRAW_CONTOURS = True          # Contours at all internal discrete color levels
N_CONTOURS = 10              # Number of discrete colors, including white
INTENSITY_GAMMA = 0.70      # < 1 makes light/intermediate colors more visible
CONTOUR_LINEWIDTH = 0.30
DRAW_BOUNDARIES = False        # Additionally mark each species' HDR outline
BOUNDARY_LINEWIDTH = 0.75

IMAGE_WIDTH = 1000
IMAGE_HEIGHT = 1000
HEATMAP_LEFT = 150
HEATMAP_TOP = 50
HEATMAP_WIDTH = 800
HEATMAP_HEIGHT = 800
DPI = 100
TITLE_FONT_SIZE = 28
AXIS_LABEL_FONT_SIZE = 23
TICK_FONT_SIZE = 23

# Separate image, with one independent horizontal scale per species.
# With 5 species these settings make a 1000x850 pixel *_box.png.
WRITE_COLOR_SCALE = True
COLOR_SCALE_IMAGE_WIDTH = 1000
COLOR_SCALE_IMAGE_HEIGHT = 850
COLOR_SCALE_LEFT = 150
COLOR_SCALE_TOP = 80           # Top of the first colored bar, in pixels
COLOR_SCALE_WIDTH = 800
COLOR_SCALE_HEIGHT = 45       # Height of each bar
COLOR_SCALE_ROW_GAP = 110    # Blank space between colored bars
COLOR_SCALE_LABEL_FONT_SIZE = 23
COLOR_SCALE_DETAIL_FONT_SIZE = 15
SHOW_COLOR_SCALE_DETAILS = True

REFERENCE_ATOMS = [
    (0.0, -1.2811152768626453, "#FF3333", 1.52),
    (0.0,  1.2811152768626453, "#FF3333", 1.52),
]
REFERENCE_BONDS = []
SHOW_REFERENCE = True
REFERENCE_RADIUS_SCALE = 0.3
# -----------------------------------

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap, to_rgb
from matplotlib.patches import Ellipse
from matplotlib.ticker import AutoMinorLocator, MultipleLocator
from scipy.ndimage import gaussian_filter, zoom


def load_grid(filename):
    data = np.loadtxt(filename, comments="#", usecols=(0, 1, 2), ndmin=2)
    if not np.isfinite(data).all():
        raise ValueError(f"{filename}: non-finite coordinates or probabilities")
    x = np.unique(data[:, 0])
    y = np.unique(data[:, 1])
    ix = np.searchsorted(x, data[:, 0])
    iy = np.searchsorted(y, data[:, 1])
    if (len(data) != len(x) * len(y)
            or len(np.unique(np.column_stack((ix, iy)), axis=0)) != len(data)):
        raise ValueError(f"{filename}: input is not a complete rectangular grid")
    values = np.full((len(y), len(x)), np.nan)
    values[iy, ix] = data[:, 2]
    if np.isnan(values).any() or (values < 0).any():
        raise ValueError(f"{filename}: missing or negative probabilities")
    if values.sum() <= 0:
        raise ValueError(f"{filename}: probabilities sum to zero")
    return x, y, values


def rebin(x, y, values):
    if (not isinstance(REBIN_X, int) or not isinstance(REBIN_Y, int)
            or REBIN_X < 1 or REBIN_Y < 1):
        raise ValueError("REBIN_X and REBIN_Y must be positive integers")
    ny = values.shape[0] // REBIN_Y
    nx = values.shape[1] // REBIN_X
    if nx == 0 or ny == 0:
        raise ValueError("Rebin factors exceed the input grid size")
    values = values[:ny * REBIN_Y, :nx * REBIN_X]
    values = values.reshape(ny, REBIN_Y, nx, REBIN_X)
    if REBIN_OPERATION == "sum":
        values = values.sum(axis=(1, 3))
    elif REBIN_OPERATION == "mean":
        values = values.mean(axis=(1, 3))
    else:
        raise ValueError("REBIN_OPERATION must be 'sum' or 'mean'")
    x = x[:nx * REBIN_X].reshape(nx, REBIN_X).mean(axis=1)
    y = y[:ny * REBIN_Y].reshape(ny, REBIN_Y).mean(axis=1)
    return x, y, values


def prepare_grid(x, y, values):
    """Apply the original script's processing order to every dataset."""
    original_sum = float(values.sum())
    if SMOOTHING_MODE in {"rebin", "both"}:
        x, y, values = rebin(x, y, values)
    if SMOOTHING_MODE in {"gaussian", "both"}:
        if len(x) < 2 or len(y) < 2:
            raise ValueError("Gaussian smoothing needs at least 2 points per axis")
        sigma = (SIGMA_Y / abs(np.median(np.diff(y))),
                 SIGMA_X / abs(np.median(np.diff(x))))
        values = gaussian_filter(values, sigma=sigma, mode="nearest")
    elif SMOOTHING_MODE not in {"none", "rebin"}:
        raise ValueError("SMOOTHING_MODE must be 'none', 'gaussian', 'rebin', or 'both'")

    if RENORMALIZE and values.sum() > 0:
        values *= original_sum / values.sum()
    if UPSAMPLE_FACTOR > 1:
        values = np.clip(zoom(values, UPSAMPLE_FACTOR, order=UPSAMPLE_ORDER), 0, None)
        x = np.linspace(x[0], x[-1], values.shape[1])
        y = np.linspace(y[0], y[-1], values.shape[0])

    return x * X_SCALE, y * Y_SCALE, values * VALUE_SCALE


def highest_mass_mask(values, fraction):
    """Include highest-valued cells until >= fraction of the total mass.

    All cells tied at the cutoff are included to avoid artificial asymmetry.
    """
    if not (0 < fraction <= 1):
        raise ValueError("Each keep_mass must be > 0 and <= 1")
    positive = values[values > 0]
    sorted_values = np.sort(positive)[::-1]
    running_mass = np.cumsum(sorted_values, dtype=np.float64)
    index = min(np.searchsorted(running_mass, fraction * values.sum(), side="left"),
                len(sorted_values) - 1)
    cutoff = float(sorted_values[index])
    mask = (values >= cutoff) & (values > 0)
    actual_mass = float(values[mask].sum() / values.sum())
    return mask, cutoff, actual_mass


def species_scale(ds, cutoff, peak):
    """Return value limits, discrete colors, and matching Matplotlib mapping."""
    if AUTO_VALUE_RANGE:
        lower = ds.get("value_min", cutoff)
        upper = ds.get("value_max", peak)
    else:
        lower = ds.get("value_min", VALUE_MIN)
        upper = ds.get("value_max", VALUE_MAX)

    # White at the cutoff (and everything below): manual lower limits cannot
    # make excluded low-probability cells contribute any colored intensity.
    lower = max(float(lower), cutoff)
    upper = float(upper)
    if upper <= lower:
        if np.isclose(upper, lower) and cutoff == peak and "value_min" not in ds:
            # Flat or one-level dataset: use white below the peak, peak in full color.
            lower = 0.0
        else:
            raise ValueError(f"{ds['name']}: color maximum must exceed its HDR cutoff/minimum")
    if upper <= lower:
        raise ValueError(f"{ds['name']}: invalid color range")

    gamma = float(ds.get("gamma", INTENSITY_GAMMA))
    if gamma <= 0:
        raise ValueError(f"{ds['name']}: gamma must be positive")
    color = np.array(to_rgb(ds["color"]))
    fractions = np.linspace(0.0, 1.0, N_CONTOURS) ** gamma
    colors = (1.0 - fractions[:, None] * (1.0 - color)).astype(np.float32)
    # The first discrete bin is exactly white; the final bin is exactly color.
    cmap = ListedColormap(colors, name="discrete_" + ds["name"])
    bounds = np.linspace(lower, upper, N_CONTOURS + 1)
    norm = BoundaryNorm(bounds, N_CONTOURS, clip=True)
    return lower, upper, colors, cmap, norm, bounds


def grid_extent(coords):
    if len(coords) < 2:
        raise ValueError("Need at least two coordinates per axis")
    step = abs(np.median(np.diff(coords)))
    return coords[0] - step / 2, coords[-1] + step / 2


def check_rectangle(left, top, width, height, image_width, image_height, label):
    if (left < 0 or top < 0 or width <= 0 or height <= 0
            or left + width > image_width or top + height > image_height):
        raise ValueError(f"{label} rectangle must fit inside its image")


def write_color_scales(base, layers):
    count = len(layers)
    last_bottom = (COLOR_SCALE_TOP + (count - 1) *
                   (COLOR_SCALE_HEIGHT + COLOR_SCALE_ROW_GAP) + COLOR_SCALE_HEIGHT)
    check_rectangle(COLOR_SCALE_LEFT, COLOR_SCALE_TOP, COLOR_SCALE_WIDTH,
                    last_bottom - COLOR_SCALE_TOP, COLOR_SCALE_IMAGE_WIDTH,
                    COLOR_SCALE_IMAGE_HEIGHT, "Color scales")
    fig = plt.figure(figsize=(COLOR_SCALE_IMAGE_WIDTH / DPI,
                              COLOR_SCALE_IMAGE_HEIGHT / DPI), dpi=DPI,
                     facecolor="white")
    for i, layer in enumerate(layers):
        ds = layer["dataset"]
        top = COLOR_SCALE_TOP + i * (COLOR_SCALE_HEIGHT + COLOR_SCALE_ROW_GAP)
        bottom = COLOR_SCALE_IMAGE_HEIGHT - top - COLOR_SCALE_HEIGHT
        cb_ax = fig.add_axes((COLOR_SCALE_LEFT / COLOR_SCALE_IMAGE_WIDTH,
                              bottom / COLOR_SCALE_IMAGE_HEIGHT,
                              COLOR_SCALE_WIDTH / COLOR_SCALE_IMAGE_WIDTH,
                              COLOR_SCALE_HEIGHT / COLOR_SCALE_IMAGE_HEIGHT))
        scalar_map = matplotlib.cm.ScalarMappable(norm=layer["norm"], cmap=layer["cmap"])
        cbar = fig.colorbar(scalar_map, cax=cb_ax, orientation="horizontal",
                            spacing="uniform")
        cbar.set_ticks([layer["lower"], layer["upper"]])
        cbar.set_ticklabels([f"{layer['lower']:.3g}", f"{layer['upper']:.3g}"])
        cbar.ax.tick_params(labelsize=TICK_FONT_SIZE)
        # End-aligned labels avoid clipping the long scientific values.
        ticklabels = cbar.ax.get_xticklabels()
        ticklabels[0].set_horizontalalignment("left")
        ticklabels[-1].set_horizontalalignment("right")

        label = ds["name"] + (f"  —  {VALUE_TITLE}" if VALUE_TITLE else "")
        fig.text(COLOR_SCALE_LEFT / COLOR_SCALE_IMAGE_WIDTH,
                 1 - (top - 5) / COLOR_SCALE_IMAGE_HEIGHT, label,
                 va="bottom", fontsize=COLOR_SCALE_LABEL_FONT_SIZE)
        if SHOW_COLOR_SCALE_DETAILS:
            details_y = 1 - (top + COLOR_SCALE_HEIGHT + 40) / COLOR_SCALE_IMAGE_HEIGHT
            fig.text(COLOR_SCALE_LEFT / COLOR_SCALE_IMAGE_WIDTH, details_y,
                     (f"Kept {layer['actual_mass']:.1%} of probability "
                      f"(requested {ds['keep_mass']:.1%}); "
                      f"HDR cutoff = {layer['cutoff']:.3g}"),
                     va="top", fontsize=COLOR_SCALE_DETAIL_FONT_SIZE)

    path = (base / OUTPUT_FILE).with_name(Path(OUTPUT_FILE).stem + "_box.png")
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    print(f"Saved color scales: {path}")


def main():
    base = Path(__file__).resolve().parent
    if not DATASETS:
        raise ValueError("DATASETS is empty")
    if N_CONTOURS < 2:
        raise ValueError("N_CONTOURS must be >= 2 (first bin is white)")
    if X_SCALE == 0 or Y_SCALE == 0 or VALUE_SCALE <= 0:
        raise ValueError("Coordinate scales must be nonzero; VALUE_SCALE must be positive")
    if UPSAMPLE_FACTOR < 1 or int(UPSAMPLE_FACTOR) != UPSAMPLE_FACTOR:
        raise ValueError("UPSAMPLE_FACTOR must be a positive integer")

    layers = []
    common_x = common_y = None
    for ds in DATASETS:
        x, y, values = load_grid(base / ds["file"])
        original_sum = float(values.sum())
        x, y, values = prepare_grid(x, y, values)
        if common_x is None:
            common_x, common_y = x, y
        elif (x.shape != common_x.shape or y.shape != common_y.shape
              or not np.allclose(x, common_x, atol=1e-8, rtol=0)
              or not np.allclose(y, common_y, atol=1e-8, rtol=0)):
            raise ValueError(f"Grid in {ds['file']} differs from the first dataset")
        mask, cutoff, actual_mass = highest_mass_mask(values, ds["keep_mass"])
        peak = float(values.max())
        lower, upper, colors, cmap, norm, bounds = species_scale(ds, cutoff, peak)
        layers.append(dict(dataset=ds, values=values, mask=mask, cutoff=cutoff,
                           actual_mass=actual_mass, lower=lower, upper=upper,
                           colors=colors, cmap=cmap, norm=norm, bounds=bounds))
        print(f"{ds['name']}: requested {ds['keep_mass']:.1%}, "
              f"retained {actual_mass:.3%}, "
              f"area {mask.mean():.2%}, "
              f"cutoff >= {cutoff:.6g}, max {peak:.6g}, "
              f"original sum {original_sum:.8g}")

    # Every species contributes a discretized white-to-color RGB image.
    # Multiplication is commutative: species order cannot change the result.
    rgb = np.ones((*layers[0]["values"].shape, 3), dtype=np.float32)
    for layer in layers:
        values, mask = layer["values"], layer["mask"]
        indices = np.asarray(layer["norm"](values), dtype=np.intp)
        indices = np.clip(indices, 0, N_CONTOURS - 1)
        # Masked-out cells are treated as white (not as background-colored).
        for channel in range(3):
            channel_colors = layer["colors"][indices, channel]
            rgb[..., channel] *= np.where(mask, channel_colors, 1.0)

    check_rectangle(HEATMAP_LEFT, HEATMAP_TOP, HEATMAP_WIDTH, HEATMAP_HEIGHT,
                    IMAGE_WIDTH, IMAGE_HEIGHT, "Heatmap")
    heatmap_bottom = IMAGE_HEIGHT - HEATMAP_TOP - HEATMAP_HEIGHT
    fig = plt.figure(figsize=(IMAGE_WIDTH / DPI, IMAGE_HEIGHT / DPI), dpi=DPI)
    ax = fig.add_axes((HEATMAP_LEFT / IMAGE_WIDTH,
                       heatmap_bottom / IMAGE_HEIGHT,
                       HEATMAP_WIDTH / IMAGE_WIDTH,
                       HEATMAP_HEIGHT / IMAGE_HEIGHT))
    extent_x = grid_extent(common_x)
    extent_y = grid_extent(common_y)
    ax.imshow(np.clip(rgb, 0, 1), origin="lower", interpolation="nearest",
              rasterized=True, extent=(*extent_x, *extent_y), aspect="auto")

    if DRAW_CONTOURS:
        for layer in layers:
            # Internal boundaries between discretized bins, limited to HDR.
            # Masking keeps contour strokes outside plotted regions invisible.
            contours = layer["bounds"][1:-1]
            if len(contours) and layer["mask"].any():
                masked_values = np.ma.masked_where(~layer["mask"], layer["values"])
                ax.contour(common_x, common_y, masked_values, levels=contours,
                           colors=[layer["dataset"]["color"]],
                           linewidths=CONTOUR_LINEWIDTH)

    if DRAW_BOUNDARIES:
        for layer in layers:
            mask = layer["mask"]
            if mask.any() and not mask.all():
                ax.contour(common_x, common_y, mask.astype(float), levels=[0.5],
                           colors=[layer["dataset"]["color"]],
                           linewidths=BOUNDARY_LINEWIDTH)

    if SHOW_REFERENCE:
        for first, second in REFERENCE_BONDS:
            a, b = REFERENCE_ATOMS[first], REFERENCE_ATOMS[second]
            ax.plot([a[0] * X_SCALE, b[0] * X_SCALE],
                    [a[1] * Y_SCALE, b[1] * Y_SCALE],
                    color="black", linewidth=2, zorder=5)
        for atom_x, atom_y, color, radius in REFERENCE_ATOMS:
            ax.add_patch(Ellipse(
                (atom_x * X_SCALE, atom_y * Y_SCALE),
                2 * radius * abs(X_SCALE) * REFERENCE_RADIUS_SCALE,
                2 * radius * abs(Y_SCALE) * REFERENCE_RADIUS_SCALE,
                facecolor=color, edgecolor="black", linewidth=.7, zorder=6))

    ax.set_xlim(extent_x[0] if X_MIN is None else X_MIN,
                extent_x[1] if X_MAX is None else X_MAX)
    ax.set_ylim(extent_y[0] if Y_MIN is None else Y_MIN,
                extent_y[1] if Y_MAX is None else Y_MAX)
    ax.set_xlabel(X_TITLE, fontsize=AXIS_LABEL_FONT_SIZE)
    ax.set_ylabel(Y_TITLE, fontsize=AXIS_LABEL_FONT_SIZE)
    if TITLE:
        ax.set_title(TITLE, fontsize=TITLE_FONT_SIZE)
    if X_TICS is not None:
        ax.xaxis.set_major_locator(MultipleLocator(X_TICS))
    if Y_TICS is not None:
        ax.yaxis.set_major_locator(MultipleLocator(Y_TICS))
    if MINOR_DIVISIONS is not None:
        ax.xaxis.set_minor_locator(AutoMinorLocator(MINOR_DIVISIONS))
        ax.yaxis.set_minor_locator(AutoMinorLocator(MINOR_DIVISIONS))
    ax.tick_params(axis="both", which="both", labelsize=TICK_FONT_SIZE)
    ax.grid(which="major", color="0.1", linewidth=.15, linestyle='--')
    ax.grid(which="minor", color="0.1", linewidth=.15, linestyle='--')

    output = base / OUTPUT_FILE
    fig.savefig(output, dpi=DPI)
    plt.close(fig)
    print(f"Saved plot: {output}")
    if WRITE_COLOR_SCALE:
        write_color_scales(base, layers)


if __name__ == "__main__":
    main()
