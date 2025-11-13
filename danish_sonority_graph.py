#!/usr/bin/env python3
"""
Plotting script for Danish sonority sequencing.

Uses danish_sonority_analysis.analyze_word() for the phonological analysis,
and focuses only on drawing:

 - the sonority curve
 - bracketed ONSET / NUCLEUS / CODA regions below the x-axis
 - a table with Onset / Nucleus / Coda for each syllable
   displayed to the RIGHT of the plot
"""

import re
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.table import Table
from matplotlib.transforms import blended_transform_factory

from danish_sonority_analysis import analyze_word


# ------------------------------------------------------------
# Plot function
# ------------------------------------------------------------
def plot_sonority(word: str, mode: str):

    # --- Run full analysis from the separate module ---
    info = analyze_word(word, mode)
    clusters = info["clusters"]
    values = info["values"]
    syllables = info["syllables"]
    boundaries = info["boundaries"]
    roles = info["roles"]
    syllable_struct = info["syllable_struct"]
    warnings = info["warnings"]

    # --- Print syllable structure in console ---
    print("\nSyllable structure:")
    for i, (onset, nucleus, coda, syll_str) in enumerate(syllable_struct, start=1):
        print(f"  Syllable {i}: {syll_str!r}")
        print(f"    Onset  : {onset!r}")
        print(f"    Nucleus: {nucleus!r}")
        print(f"    Coda   : {coda!r}")

    if warnings:
        print("\nPhonotactic warnings:")
        for w in warnings:
            print("  -", w)

    # --- Prepare data for plotting ---
    x = np.arange(len(clusters), dtype=float)
    y = np.array(values, dtype=float)

    if len(x) > 1:
        x_smooth = np.linspace(x.min(), x.max(), len(x) * 20)
        y_smooth = np.interp(x_smooth, x, y)
    else:
        x_smooth = x
        y_smooth = y

    # --------------------------------------------------------
    # Create figure + two axes:
    #  - ax: left, for the sonority curve
    #  - ax_table: right, for the onset/nucleus/coda table
    # --------------------------------------------------------
    fig = plt.figure(figsize=(11, 5))

    # [left, bottom, width, height] in figure coordinates
    ax = fig.add_axes([0.08, 0.18, 0.56, 0.72])        # main plot
    ax_table = fig.add_axes([0.70, 0.18, 0.27, 0.64])  # table on the right
    ax_table.axis("off")

    # --- Sonority curve and points ---
    ax.plot(x_smooth, y_smooth, linewidth=2, color="tab:blue", zorder=2)
    ax.scatter(
        x,
        y,
        s=50,
        facecolors="white",
        edgecolors="tab:blue",
        linewidths=1.5,
        zorder=3,
    )

    # IPA segment labels on the main x-axis
    ax.set_xticks(x)
    ax.set_xticklabels(clusters, fontsize=9)

    # --- Compute contiguous regions of same role (onset/nucleus/coda) ---
    # regions = list of (role, left_index, right_index)
    regions = []
    i = 0
    while i < len(roles):
        cat = roles[i]
        j = i + 1
        while j < len(roles) and roles[j] == cat:
            j += 1
        regions.append((cat, i, j - 1))
        i = j

    # --------------------------------------------------------
    # ONSET / NUCLEUS / CODA brackets + labels (old style,
    # but placed below the x-axis)
    # --------------------------------------------------------

    # data-x, axes-y transform
    trans_xaxis = ax.get_xaxis_transform()

    y_bar = -0.10       # vertical position of the horizontal bar (below axis)
    tick_half = 0.02     # half-height of the vertical "ticks" at each end
    label_offset = -0.10  # distance from bar up to the label

    for cat, left, right in regions:
        mid = (left + right) / 2.0

        # horizontal bar spanning exactly the region
        ax.hlines(
            y_bar,
            left,
            right,
            transform=trans_xaxis,
            linewidth=2,
            color="black",
            clip_on=False,
        )

        # small vertical ticks at ends of the bar
        ax.vlines(
            [left, right],
            y_bar - tick_half,
            y_bar + tick_half,
            transform=trans_xaxis,
            linewidth=2,
            color="black",
            clip_on=False,
        )

        # centered label above the bar (still below the axis)
        ax.text(
            mid,
            y_bar + label_offset,
            cat.upper(),
            ha="center",
            va="bottom",
            transform=trans_xaxis,
            fontsize=10,
            fontweight="bold",
            clip_on=False,
        )

    # --- Syllable boundary dotted lines ---
    for b in boundaries:
        ax.axvline(
            b - 0.5,
            linestyle=":",
            linewidth=1,
            color="gray",
            alpha=0.6,
            zorder=0,
        )

    # --- Axis labels and title ---
    ax.set_ylabel("Sonority level")
    ax.set_ylim(0, max(values) + 1)

    mode_label = "Danish IPA" if mode == "ipa" else "Danish orthography"
    ax.set_title(
        f"Sonority profile for '{word}' ({mode_label})\n"
        f"Syllables: {' . '.join(syl for _, _, _, syl in syllable_struct)}"
    )

    ax.set_xlabel("Segment position (with O/N/C)", labelpad=40)

    # --------------------------------------------------------
    # Build the ONSET / NUCLEUS / CODA table on the right
    # --------------------------------------------------------
    table_data = [["Onset", "Nucleus", "Coda"]]
    for onset, nucleus, coda, _ in syllable_struct:
        onset_disp = f"[{onset}]" if onset else "—"
        nucleus_disp = f"[{nucleus}]" if nucleus else "—"
        coda_disp = f"[{coda}]" if coda else "—"
        table_data.append([onset_disp, nucleus_disp, coda_disp])

    tbl = Table(ax_table, bbox=[0, 0, 1, 1])

    n_rows = len(table_data)
    n_cols = 3

    for r in range(n_rows):
        for c in range(n_cols):
            text = table_data[r][c]
            is_header = (r == 0)
            cell = tbl.add_cell(
                r,
                c,
                width=1 / n_cols,
                height=1 / n_rows,
                text=text,
                loc="center",
                facecolor="#e0e0e0" if is_header else "white",
            )
            txt = cell.get_text()
            txt.set_fontsize(11 if is_header else 10)
            if is_header:
                txt.set_weight("bold")

    ax_table.add_table(tbl)

    # --------------------------------------------------------
    # Save as PNG and show
    # --------------------------------------------------------
    safe_word = re.sub(r"[^0-9A-Za-zæøåÆØÅ]+", "_", word)
    filename = f"sonority_{safe_word}_{mode}.png"
    fig.savefig(filename, dpi=300, bbox_inches="tight")
    print(f"\n[Saved plot as '{filename}']")

    plt.show()


# ------------------------------------------------------------
# Simple CLI
# ------------------------------------------------------------
def main():
    print("Danish Sonority Sequencing Tool")
    print("1) Orthography")
    print("2) IPA")
    choice = input("Your choice [1/2]: ").strip()
    mode = "ipa" if choice == "2" else "orth"

    while True:
        raw = input("\nWord (empty quits): ").strip()
        if not raw:
            break
        try:
            plot_sonority(raw, mode)
        except Exception as e:
            print("Error:", e)


if __name__ == "__main__":
    main()
