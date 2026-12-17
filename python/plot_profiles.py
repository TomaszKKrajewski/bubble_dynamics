#!/usr/bin/env python3

import argparse
import math
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, TextBox, RadioButtons, Button


def load_profiles(filename):
    if not os.path.isfile(filename):
        raise FileNotFoundError(f"File not found: {filename}")

    with np.load(filename) as data:
        if "r" not in data or "xi" not in data:
            raise ValueError("The file must contain 'r' and 'xi'.")

        r = np.asarray(data["r"]).squeeze()
        xi = np.asarray(data["xi"]).squeeze()

        if r.ndim != 1 or xi.ndim != 1 or len(r) != len(xi):
            raise ValueError("'r' and 'xi' must be 1D arrays of equal length.")

        fields = {}
        for key in data.files:
            if key in ("r", "xi"):
                continue

            values = np.asarray(data[key]).squeeze()
            if values.ndim == 1 and len(values) == len(r):
                fields[key] = values
            else:
                print(f"Skipping '{key}': incompatible array shape.")

    if not fields:
        raise ValueError("No plottable 1D profiles found.")

    return r, xi, fields


def main():
    parser = argparse.ArgumentParser(
        description="Interactively plot profiles from an NPZ file."
    )
    parser.add_argument("filename", help="Path to the .npz file")
    args = parser.parse_args()

    r, xi, fields = load_profiles(args.filename)
    names = list(fields)
    n = len(names)

    order_r = np.argsort(r)
    order_xi = np.argsort(xi)

    ncols = min(3, n)
    nrows = math.ceil(n / ncols)

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(5.0 * ncols, 2.8 * nrows),
        squeeze=False,
    )

    # Reserve a dedicated area below the plots for all controls.
    fig.subplots_adjust(
        left=0.07, right=0.97,
        top=0.94, bottom=0.43,
        hspace=0.48, wspace=0.30,
    )

    axes_flat = axes.ravel()
    lines = {}

    current = {"axis": "r", "style": "Lines"}
    state = {"updating": False}

    for i, name in enumerate(names):
        ax = axes_flat[i]
        line, = ax.plot(
            r[order_r],
            fields[name][order_r],
            linestyle="-",
            marker="None",
            linewidth=1.3,
        )
        lines[name] = line
        ax.set_title(name)
        ax.set_xlabel("r")
        ax.set_ylabel(name)
        ax.grid(True, alpha=0.3)

    for i in range(n, len(axes_flat)):
        axes_flat[i].set_visible(False)

    def domain():
        values = r if current["axis"] == "r" else xi
        lo = float(np.nanmin(values))
        hi = float(np.nanmax(values))

        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            raise ValueError(f"Invalid range for {current['axis']}.")

        return lo, hi

    # Controls occupy distinct, non-overlapping regions.
    ax_scale = fig.add_axes([0.22, 0.345, 0.65, 0.025])
    ax_position = fig.add_axes([0.22, 0.295, 0.65, 0.025])

    ax_min = fig.add_axes([0.22, 0.225, 0.22, 0.045])
    ax_max = fig.add_axes([0.55, 0.225, 0.22, 0.045])

    ax_axis = fig.add_axes([0.035, 0.225, 0.12, 0.12])
    ax_style = fig.add_axes([0.80, 0.19, 0.17, 0.18])
    ax_reset = fig.add_axes([0.55, 0.145, 0.22, 0.045])

    scale_slider = Slider(
        ax_scale, "Window width (%)",
        1.0, 100.0, valinit=100.0, valstep=0.5,
    )
    position_slider = Slider(
        ax_position, "Window position (%)",
        0.0, 100.0, valinit=0.0, valstep=0.5,
    )

    min_box = TextBox(ax_min, "xmin ", initial=f"{domain()[0]:.8g}")
    max_box = TextBox(ax_max, "xmax ", initial=f"{domain()[1]:.8g}")

    axis_selector = RadioButtons(ax_axis, (r"$r$", r"$\xi$"), active=0)
    style_selector = RadioButtons(
        ax_style,
        ("Lines", "Points", "Lines + points"),
        active=0,
    )
    reset_button = Button(ax_reset, "Reset full range")

    def update_plots(xmin, xmax):
        if not np.isfinite(xmin) or not np.isfinite(xmax) or xmax <= xmin:
            return

        for ax in axes_flat[:n]:
            ax.set_xlim(xmin, xmax)

        fig.canvas.draw_idle()

    def sync_sliders(xmin, xmax):
        lo, hi = domain()
        width = hi - lo
        window_width = np.clip(xmax - xmin, width * 0.01, width)
        scale = 100.0 * window_width / width
        available_shift = width - window_width

        position = (
            100.0 * (xmin - lo) / available_shift
            if available_shift > 0 else 0.0
        )
        position = float(np.clip(position, 0.0, 100.0))

        state["updating"] = True
        scale_slider.set_val(float(scale))
        position_slider.set_val(position)
        state["updating"] = False

    def apply_slider(_=None):
        if state["updating"]:
            return

        lo, hi = domain()
        width = hi - lo
        window_width = width * scale_slider.val / 100.0
        available_shift = width - window_width

        xmin = lo + available_shift * position_slider.val / 100.0
        xmax = xmin + window_width

        state["updating"] = True
        min_box.set_val(f"{xmin:.8g}")
        max_box.set_val(f"{xmax:.8g}")
        state["updating"] = False

        update_plots(xmin, xmax)

    def apply_text(_=None):
        if state["updating"]:
            return

        try:
            xmin = float(min_box.text)
            xmax = float(max_box.text)
        except ValueError:
            print("Enter valid numerical xmin and xmax values.")
            return

        if not np.isfinite(xmin) or not np.isfinite(xmax) or xmax <= xmin:
            print("xmax must be greater than xmin.")
            return

        lo, hi = domain()
        xmin = max(lo, xmin)
        xmax = min(hi, xmax)

        if xmax <= xmin:
            print("The requested interval is outside the data range.")
            return

        state["updating"] = True
        min_box.set_val(f"{xmin:.8g}")
        max_box.set_val(f"{xmax:.8g}")
        state["updating"] = False

        sync_sliders(xmin, xmax)
        update_plots(xmin, xmax)

    def change_axis(axis_name):
        current["axis"] = axis_name

        if axis_name == "r":
            values, order = r, order_r
        else:
            values, order = xi, order_xi

        # Update BOTH coordinates and profile values consistently.
        for i, name in enumerate(names):
            lines[name].set_data(values[order], fields[name][order])
            axes_flat[i].set_xlabel(axis_name)
            axes_flat[i].relim()
            axes_flat[i].autoscale_view(scalex=False, scaley=True)

        reset()

    def change_style(style):
        current["style"] = style

        if style == "Lines":
            linestyle, marker = "-", "None"
        elif style == "Points":
            linestyle, marker = "None", "."
        else:
            linestyle, marker = "-", "."

        for line in lines.values():
            line.set_linestyle(linestyle)
            line.set_marker(marker)
            line.set_markersize(4 if style == "Lines + points" else 5)

        fig.canvas.draw_idle()

    def reset(_=None):
        lo, hi = domain()

        state["updating"] = True
        min_box.set_val(f"{lo:.8g}")
        max_box.set_val(f"{hi:.8g}")
        scale_slider.set_val(100.0)
        position_slider.set_val(0.0)
        state["updating"] = False

        update_plots(lo, hi)

    scale_slider.on_changed(apply_slider)
    position_slider.on_changed(apply_slider)
    min_box.on_submit(apply_text)
    max_box.on_submit(apply_text)
    axis_selector.on_clicked(change_axis)
    style_selector.on_clicked(change_style)
    reset_button.on_clicked(reset)

    fig.suptitle(os.path.basename(args.filename))
    plt.show()


if __name__ == "__main__":
    main()
