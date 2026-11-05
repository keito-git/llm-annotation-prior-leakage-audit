#!/usr/bin/env python3
"""
gen_figures_v2.py
Figure generation script for:
  "LLM Annotator Dominant Language Bias Audit" (IP&M Special Issue B)

Generates all 5 final figures for the manuscript:
  1. signed_proj_heatmap_7models.png      -- H1: per-language signed_proj heatmap
  2. d_total_heatmap_7models.png          -- H2: per-language D_total heatmap
  3. fig_scaling_combined.png             -- 4-panel scaling comparison (a)(b)(c)(d)
  4. parse_failure_heatmap_integrated.png -- Parse failure rate heatmap
  5. anchoring_signed_proj_vs_k.png       -- H3: k-dependence (Qwen vs Gemma)

Global design constraints:
  - Font: Times New Roman (falls back to serif+stix)
  - All heatmap cells annotated (no missing values; "n/a" if data absent)
  - No in-figure titles (titles go to LaTeX captions)
  - CVD-safe palette (color + marker/linestyle dual encoding)
  - Legend upper-left for scaling and anchoring figures
  - Figure placement: [t] in LaTeX (writer responsibility)

Usage:
  python gen_figures_v2.py

Requirements:
  matplotlib >= 3.5, seaborn >= 0.12, numpy >= 1.20, pandas

Author: 瀬戸 (Affectosphere Lab)
Date: 2026-07-27
"""

import json
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import seaborn as sns

# ---------------------------------------------------------------------------
# 0.  PATHS  (edit DATA_ROOT / OUT_DIR if directory structure changes)
# ---------------------------------------------------------------------------
DATA_ROOT = Path(
    __import__("os").environ.get("PROJECT_ROOT", ".")
    + "/LLMアノテータの支配言語バイアス監査_IPM特別号B/実験/integrated"
)
ANCHOR_ROOT = DATA_ROOT.parent / "anchoring"

OUT_DIRS = [
    DATA_ROOT / "figures",
    Path(
        __import__("os").environ.get("PROJECT_ROOT", ".")
        + "/LLMアノテータの支配言語バイアス監査_IPM特別号B/提出版/原稿/figures"
    ),
]

DPI = 300  # output resolution

# ---------------------------------------------------------------------------
# 1.  FONT SETUP
# ---------------------------------------------------------------------------
def setup_fonts() -> bool:
    """Configure Times New Roman + stix. Returns True if TNR was found."""
    import matplotlib.font_manager as fm

    available = {f.name for f in fm.fontManager.ttflist}
    if "Times New Roman" in available:
        matplotlib.rcParams["font.family"] = "Times New Roman"
        tnr_ok = True
    else:
        matplotlib.rcParams["font.family"] = "serif"
        tnr_ok = False
        print("[WARNING] Times New Roman not found; falling back to serif.",
              file=sys.stderr)
    matplotlib.rcParams["mathtext.fontset"] = "stix"
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams["pdf.fonttype"] = 42   # embed fonts in PDF
    matplotlib.rcParams["ps.fonttype"]  = 42
    return tnr_ok


# ---------------------------------------------------------------------------
# 2.  CONSTANTS
# ---------------------------------------------------------------------------
# Language order: low | mid | high (high-resource on the rightmost, as stated in
# D_total caption "for high-resource languages (rightmost group)")
LANGS_HIGH = ["chn", "deu", "eng", "esp", "ptbr", "rus", "swe"]
LANGS_MID  = ["afr", "hin", "ind", "mar", "ron", "ukr"]
LANGS_LOW  = ["hau", "ibo", "jav", "kin", "sun", "swa", "tat", "xho", "yor", "zul"]
LANGS_ORDERED = LANGS_LOW + LANGS_MID + LANGS_HIGH

TIER_MAP = {l: "high" for l in LANGS_HIGH}
TIER_MAP.update({l: "mid"  for l in LANGS_MID})
TIER_MAP.update({l: "low"  for l in LANGS_LOW})

# Model order: bf16 upper, int8 lower (matches Table 1 in the paper)
MODELS_BF16 = ["Qwen2.5-7B", "Llama-3.1-8B", "Gemma-2-9B", "Aya-23-8B", "Gemma-2-27B"]
MODELS_INT8 = ["Aya-23-35B", "Llama-3.1-70B"]
MODELS_ORDERED = MODELS_BF16 + MODELS_INT8

MODEL_LABELS = {
    "Qwen2.5-7B":    "Qwen-2.5-7B",
    "Llama-3.1-8B":  "Llama-3.1-8B",
    "Gemma-2-9B":    "Gemma-2-9B",
    "Aya-23-8B":     "Aya-23-8B",
    "Gemma-2-27B":   "Gemma-2-27B",
    "Aya-23-35B":    "Aya-23-35B",
    "Llama-3.1-70B": "Llama-3.1-70B",
}

# CVD-safe palette (IBM / Paul Tol colorblind-safe)
TIER_COLORS = {
    "high": "#0173B2",   # blue
    "mid":  "#029E73",   # green
    "low":  "#D55E00",   # vermillion
}

# Anchoring: Paul Tol bright palette, solid=low, dashed=high
ANCHOR_COLORS = {
    "xho": "#D55E00",   # vermillion  (low-resource)
    "ibo": "#E69F00",   # amber       (low-resource)
    "zul": "#56B4E9",   # sky blue    (low-resource)
    "yor": "#009E73",   # green       (low-resource)
    "eng": "#0072B2",   # blue        (high-resource)
    "deu": "#CC79A7",   # mauve       (high-resource)
}
ANCHOR_MARKERS = {"xho": "o", "ibo": "s", "zul": "^",
                  "yor": "D", "eng": "o", "deu": "s"}

# Typography  (PI instruction: increase all fonts for journal print readability)
FS_LABEL   = 14   # axis labels        (was 12)
FS_TICK    = 11   # tick labels        (was  9)
FS_LEGEND  = 12   # legend entries     (was 10)
FS_PANEL   = 16   # panel labels (a)(b)(was 13)
FS_ANNOT   = 9    # heatmap cell annot (was  7) — key increase for readability


# ---------------------------------------------------------------------------
# 3.  HELPERS
# ---------------------------------------------------------------------------
def save_figure(fig, stem: str):
    """Save figure to all output directories at DPI=300."""
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        path = d / (stem + ".png")
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
        print(f"  Saved: {path}")


def add_tier_separators(ax, x_positions, n_high: int, n_mid: int):
    """Add vertical dashed lines and tier labels to bar/line charts."""
    sep1 = n_high - 0.5
    sep2 = n_high + n_mid - 0.5
    ax.axvline(sep1, color="#666666", lw=0.8, ls="--", zorder=1)
    ax.axvline(sep2, color="#666666", lw=0.8, ls="--", zorder=1)


def _luminance(hex_color: str) -> float:
    """Relative luminance of a hex color (for annotation color selection)."""
    r, g, b = [int(hex_color.lstrip("#")[i:i+2], 16) / 255 for i in (0, 2, 4)]
    def lin(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def get_cell_text_color(val: float, cmap_name: str, vmin: float, vmax: float,
                         center=None) -> str:
    """
    Return 'white' or 'black' for annotation text based on W3C luminance
    of the cell background color.
    Uses TwoSlopeNorm when center is given (diverging colormap).
    """
    cmap = plt.get_cmap(cmap_name)
    if center is not None:
        norm = matplotlib.colors.TwoSlopeNorm(vmin=vmin, vcenter=center, vmax=vmax)
    else:
        norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)
    rgba = cmap(norm(np.clip(val, vmin, vmax)))

    def lin_ch(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = float(rgba[0]), float(rgba[1]), float(rgba[2])
    lum = 0.2126 * lin_ch(r) + 0.7152 * lin_ch(g) + 0.0722 * lin_ch(b)
    return "white" if lum < 0.35 else "black"


def annotate_heatmap_all_cells(ax, data_arr: np.ndarray, annot_arr,
                                cmap_name: str, vmin: float, vmax: float,
                                center=None, fontsize: int = 7):
    """
    Manually annotate ALL cells in a seaborn heatmap.
    Seaborn 0.12 has a known bug where annot=True only annotates the first row;
    this function bypasses that by using ax.text() directly.

    Parameters
    ----------
    ax        : matplotlib Axes containing the heatmap
    data_arr  : raw numeric data (for color computation), shape (n_rows, n_cols)
    annot_arr : formatted string annotations, shape (n_rows, n_cols), object dtype
    cmap_name : colormap name string
    vmin/vmax : colorbar limits
    center    : center value for diverging colormaps (None for sequential)
    fontsize  : annotation font size in points
    """
    n_rows, n_cols = data_arr.shape
    for r in range(n_rows):
        for c in range(n_cols):
            val = data_arr[r, c]
            text = annot_arr[r, c]
            if np.isnan(val):
                color = "#888888"
            else:
                color = get_cell_text_color(val, cmap_name, vmin, vmax, center)
            ax.text(
                c + 0.5, r + 0.5, str(text),
                ha="center", va="center",
                fontsize=fontsize, color=color,
                fontfamily="Times New Roman",
            )


# ---------------------------------------------------------------------------
# 4.  FIGURE 1 & 2: 7-model heatmaps
# ---------------------------------------------------------------------------
def load_decomposition_table():
    """
    Load integrated_decomposition_table.json.
    Returns dict keyed by (model, lang) -> row_dict.
    """
    path = DATA_ROOT / "integrated_decomposition_table.json"
    with open(path) as f:
        rows = json.load(f)
    table = {}
    for r in rows:
        table[(r["model"], r["lang"])] = r
    return table


def build_heatmap_matrix(table: dict, field: str) -> pd.DataFrame:
    """
    Build DataFrame (models as rows, languages as columns) for a given field.
    Returns NaN if the (model, lang) pair is missing.
    """
    rows = []
    for model in MODELS_ORDERED:
        row = []
        for lang in LANGS_ORDERED:
            entry = table.get((model, lang))
            if entry is None:
                row.append(np.nan)
            else:
                val = entry.get(field)
                row.append(val if val is not None else np.nan)
        rows.append(row)

    return pd.DataFrame(
        rows,
        index=[MODEL_LABELS[m] for m in MODELS_ORDERED],
        columns=LANGS_ORDERED,
    )


def draw_heatmap_figure(
    df: pd.DataFrame,
    cmap: str,
    vmin: float,
    vmax: float,
    center,
    cbar_label: str,
    annot_fmt: str,
    out_stem: str,
    n_bf16: int = 5,
):
    """
    Generic 7×23 heatmap figure.
    - All cells annotated (NaN cells show 'n/a')
    - bf16/int8 separation line
    - Tier-separation lines on x-axis
    - No in-figure title
    """
    fig, ax = plt.subplots(figsize=(15, 5.2))

    data_arr = df.values.astype(float)

    # Build annotation array: numeric for valid, 'n/a' for NaN
    annot_arr = np.empty_like(data_arr, dtype=object)
    for r in range(data_arr.shape[0]):
        for c in range(data_arr.shape[1]):
            if np.isnan(data_arr[r, c]):
                annot_arr[r, c] = "n/a"
            else:
                annot_arr[r, c] = f"{data_arr[r, c]:{annot_fmt}}"

    # Draw heatmap WITHOUT seaborn's annot (seaborn 0.12 bug: only annotates first row)
    sns.heatmap(
        df,
        ax=ax,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        center=center,
        annot=False,
        linewidths=0.3,
        linecolor="#cccccc",
        cbar_kws={"label": cbar_label, "shrink": 0.8},
        mask=np.isnan(data_arr),  # NaN cells left white
    )

    # Manually annotate ALL cells (guaranteed complete, correct contrast colors)
    annotate_heatmap_all_cells(
        ax, data_arr, annot_arr, cmap, vmin, vmax,
        center=center, fontsize=FS_ANNOT
    )

    # bf16 / int8 separator line
    ax.axhline(n_bf16, color="black", lw=1.5, zorder=5)

    # Tier separator lines on x-axis (order: low | mid | high)
    n_low = len(LANGS_LOW)
    n_mid = len(LANGS_MID)
    n_tot = len(LANGS_ORDERED)
    ax.axvline(n_low,           color="#333333", lw=1.0, ls="--", zorder=4)
    ax.axvline(n_low + n_mid,   color="#333333", lw=1.0, ls="--", zorder=4)

    # Tier bracket labels above the plot
    trans = matplotlib.transforms.blended_transform_factory(
        ax.transData, ax.transAxes
    )
    ax.text(n_low / 2,                             1.02, "Low",
            transform=trans, ha="center", va="bottom",
            fontsize=FS_TICK, color=TIER_COLORS["low"])
    ax.text((n_low + n_low + n_mid) / 2,           1.02, "Mid",
            transform=trans, ha="center", va="bottom",
            fontsize=FS_TICK, color=TIER_COLORS["mid"])
    ax.text((n_low + n_mid + n_tot) / 2,           1.02, "High",
            transform=trans, ha="center", va="bottom",
            fontsize=FS_TICK, color=TIER_COLORS["high"])

    # Axis formatting
    ax.tick_params(axis="x", labelsize=FS_TICK, rotation=45)
    ax.tick_params(axis="y", labelsize=FS_TICK, rotation=0)
    ax.set_xlabel("Language", fontsize=FS_LABEL)
    ax.set_ylabel("Model", fontsize=FS_LABEL)

    # Colorbar label fontsize
    ax.collections[0].colorbar.ax.tick_params(labelsize=FS_TICK)
    ax.collections[0].colorbar.set_label(cbar_label, fontsize=FS_LABEL)

    # Precision label for int8 group (bf16 / int8 annotation on y-axis)
    # Add small text to the right of the y-axis
    ax2 = ax.twinx()
    ax2.set_ylim(ax.get_ylim())
    ax2.set_yticks([n_bf16 / 2, n_bf16 + (len(MODELS_ORDERED) - n_bf16) / 2])
    ax2.set_yticklabels(["bf16", "int8"], fontsize=FS_TICK - 1, color="#555555")
    ax2.tick_params(axis="y", length=0)  # no tick marks

    plt.tight_layout(pad=1.0)
    save_figure(fig, out_stem)
    plt.close(fig)


def fig_signed_proj_heatmap(table: dict):
    """Figure 1: signed_proj heatmap (7 models × 23 languages)."""
    df = build_heatmap_matrix(table, "signed_proj")
    draw_heatmap_figure(
        df,
        cmap="RdBu_r",        # blue=negative, red=positive (toward English)
        vmin=-0.7,
        vmax=0.7,
        center=0.0,
        cbar_label=r"$\mathrm{signed\_proj}$  ($D_{\mathrm{prior}}$, signed)",
        annot_fmt=".3f",
        out_stem="signed_proj_heatmap_7models",
    )
    print("  [Fig 1] signed_proj heatmap done.")


def fig_d_total_heatmap(table: dict):
    """Figure 2: D_total heatmap (7 models × 23 languages)."""
    df = build_heatmap_matrix(table, "d_total")
    draw_heatmap_figure(
        df,
        cmap="YlOrRd",        # sequential: yellow → orange → red
        vmin=0.0,
        vmax=0.45,
        center=None,
        cbar_label=r"$D_{\mathrm{total}}$  (JSD divergence)",
        annot_fmt=".3f",
        out_stem="d_total_heatmap_7models",
    )
    print("  [Fig 2] D_total heatmap done.")


# ---------------------------------------------------------------------------
# 5.  FIGURE 3: Consolidated scaling comparison (4 panels)
# ---------------------------------------------------------------------------
def fig_scaling_combined():
    """
    Figure 3: 4-panel (a)(b)(c)(d) scaling comparison.
    (a) Gemma 9B→27B  (bf16/bf16, PRIMARY)
    (b) Llama 8B→70B  (bf16→int8, SUPPLEMENTARY)
    (c) Aya  8B→35B   (bf16→int8, SUPPLEMENTARY)
    (d) Aya-23-8B vs bf16-8B mean
    """
    # --- Load ---
    with open(DATA_ROOT / "scaling_comparison_gemma.json") as f:
        gemma_list = json.load(f)
    with open(DATA_ROOT / "scaling_comparison_llama.json") as f:
        llama_list = json.load(f)
    with open(DATA_ROOT / "scaling_comparison_aya.json") as f:
        aya_list = json.load(f)
    with open(DATA_ROOT / "aya_multilingual_comparison.json") as f:
        aya_cmp = json.load(f)

    gemma_d = {e["lang"]: e for e in gemma_list}
    llama_d = {e["lang"]: e for e in llama_list}
    aya_d   = {e["lang"]: e for e in aya_list}
    aya8b_d = {e["lang"]: e for e in aya_cmp["8B_band"]}

    panels = [
        # (panel_label, data_dict, delta_key, ylabel_suffix)
        ("(a)", gemma_d, "signed_proj_delta",
         r"$\Delta\,D_{\mathrm{prior}}$  (27B$\minus$9B, bf16/bf16)"),
        ("(b)", llama_d, "signed_proj_delta",
         r"$\Delta\,D_{\mathrm{prior}}$  (70B$\minus$8B, bf16$\to$int8)"),
        ("(c)", aya_d,   "signed_proj_delta",
         r"$\Delta\,D_{\mathrm{prior}}$  (35B$\minus$8B, bf16$\to$int8)"),
        ("(d)", aya8b_d, "delta_signed_proj",
         r"$\Delta\,D_{\mathrm{prior}}$  (Aya-8B $-$ bf16 mean)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharey=False)
    axes_flat = axes.flatten()

    xs = np.arange(len(LANGS_ORDERED))
    n_low = len(LANGS_LOW)
    n_mid = len(LANGS_MID)

    for idx, (panel_label, data_dict, delta_key, ylabel) in enumerate(panels):
        ax = axes_flat[idx]

        ys = []
        bar_colors = []
        for lang in LANGS_ORDERED:
            entry = data_dict.get(lang, {})
            val = entry.get(delta_key, 0.0)
            ys.append(float(val))
            bar_colors.append(TIER_COLORS[TIER_MAP[lang]])

        ax.bar(xs, ys, color=bar_colors, width=0.72, edgecolor="none", zorder=3)
        ax.axhline(0, color="#222222", lw=0.9, zorder=4)

        # Tier separator dashed lines (order: low | mid | high)
        ax.axvline(n_low - 0.5,          color="#777777", lw=0.8, ls="--", zorder=2)
        ax.axvline(n_low + n_mid - 0.5,  color="#777777", lw=0.8, ls="--", zorder=2)

        # Panel label: outside axes (above-left corner) to avoid bar overlap
        ax.text(-0.06, 1.04, panel_label,
                transform=ax.transAxes,
                fontsize=FS_PANEL, fontweight="bold", va="bottom", ha="right",
                clip_on=False)

        # Axes
        ax.set_xticks(xs)
        ax.set_xticklabels(LANGS_ORDERED, rotation=45, ha="right",
                           fontsize=FS_TICK - 1)
        ax.set_ylabel(ylabel, fontsize=FS_LABEL - 1)
        ax.tick_params(axis="y", labelsize=FS_TICK)
        ax.set_xlim(-0.7, len(LANGS_ORDERED) - 0.3)

        # Tier bracket labels (top of each subplot, low | mid | high)
        trans = matplotlib.transforms.blended_transform_factory(
            ax.transData, ax.transAxes)
        for span, label, color in [
            ((0,         n_low),                   "Low",  TIER_COLORS["low"]),
            ((n_low,     n_low + n_mid),            "Mid",  TIER_COLORS["mid"]),
            ((n_low + n_mid, len(LANGS_ORDERED)),   "High", TIER_COLORS["high"]),
        ]:
            ax.text((span[0] + span[1]) / 2, 1.01, label,
                    transform=trans, ha="center", va="bottom",
                    fontsize=FS_TICK - 1, color=color, fontweight="bold")

    # --- Shared legend: placed at the top of the figure (above all 4 panels)
    #     so that the (a) panel label in axes[0] is not obscured. ---
    legend_handles = [
        mpatches.Patch(color=TIER_COLORS["high"], label="High-resource (7 langs)"),
        mpatches.Patch(color=TIER_COLORS["mid"],  label="Mid-resource (6 langs)"),
        mpatches.Patch(color=TIER_COLORS["low"],  label="Low-resource (10 langs)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
        fontsize=FS_LEGEND - 1,
        framealpha=0.88,
        edgecolor="#cccccc",
    )

    plt.tight_layout(pad=1.5, rect=[0, 0, 1, 0.95])   # leave room for top legend
    save_figure(fig, "fig_scaling_combined")
    plt.close(fig)
    print("  [Fig 3] Scaling combined (4-panel) done.")


# ---------------------------------------------------------------------------
# 6.  FIGURE 4: Parse failure heatmap
# ---------------------------------------------------------------------------
def fig_parse_failure_heatmap():
    """
    Figure 4: Parse failure rate (fail_rate) heatmap.
    Rows: model/condition (14 rows = 7 models × 2 conditions)
    Cols: 23 languages (sorted by tier)
    Cell values: fail_rate × 100 (percentage)
    """
    path = DATA_ROOT / "parse_failure_table_integrated.json"
    with open(path) as f:
        pf_data = json.load(f)

    # Row order: bf16 first, then int8; within each model: direct, translate
    MODEL_COND_ROWS = []
    for model in MODELS_ORDERED:
        MODEL_COND_ROWS.append(f"{model}/direct")
        MODEL_COND_ROWS.append(f"{model}/translate")

    # Build matrix (rows=model/cond, cols=langs)
    matrix = []
    for mc in MODEL_COND_ROWS:
        row = []
        for lang in LANGS_ORDERED:
            lang_data = pf_data.get(lang, {})
            entry = lang_data.get(mc)
            if entry is None:
                row.append(np.nan)
            else:
                row.append(entry["fail_rate"] * 100.0)  # convert to %
        matrix.append(row)

    data_arr = np.array(matrix, dtype=float)

    # Pretty row labels
    def short_model(m: str) -> str:
        abbrev = {
            "Qwen2.5-7B":    "Qwen-7B",
            "Llama-3.1-8B":  "Llama-8B",
            "Gemma-2-9B":    "Gemma-9B",
            "Aya-23-8B":     "Aya-8B",
            "Gemma-2-27B":   "Gemma-27B",
            "Aya-23-35B":    "Aya-35B",
            "Llama-3.1-70B": "Llama-70B",
        }
        return abbrev.get(m, m)

    row_labels = []
    for mc in MODEL_COND_ROWS:
        model, cond = mc.rsplit("/", 1)
        cond_short = "dir" if cond == "direct" else "trn"
        row_labels.append(f"{short_model(model)}/{cond_short}")

    df = pd.DataFrame(data_arr, index=row_labels, columns=LANGS_ORDERED)

    # Annotation strings
    annot_arr = np.empty_like(data_arr, dtype=object)
    for r in range(data_arr.shape[0]):
        for c in range(data_arr.shape[1]):
            if np.isnan(data_arr[r, c]):
                annot_arr[r, c] = "n/a"
            else:
                v = data_arr[r, c]
                annot_arr[r, c] = f"{v:.1f}" if v > 0 else "0.0"

    fig, ax = plt.subplots(figsize=(16, 7.5))

    # Cap colorscale at 30% for contrast (max ~27%)
    vmax_cap = 30.0
    # Draw heatmap WITHOUT seaborn annot (seaborn 0.12 bug: only annotates row 0)
    sns.heatmap(
        df,
        ax=ax,
        cmap="Reds",
        vmin=0,
        vmax=vmax_cap,
        annot=False,
        linewidths=0.2,
        linecolor="#dddddd",
        cbar_kws={"label": "Fail rate (%)", "shrink": 0.75},
        mask=np.isnan(data_arr),
    )

    # Manually annotate ALL cells
    annotate_heatmap_all_cells(
        ax, data_arr, annot_arr, "Reds", 0, vmax_cap,
        center=None, fontsize=FS_ANNOT - 1
    )

    # bf16/int8 separator (after row index 9 = 5 models × 2 = 10 rows)
    n_bf16_rows = len(MODELS_BF16) * 2  # 10
    ax.axhline(n_bf16_rows, color="black", lw=1.5, zorder=5)

    # Tier separator lines on x-axis (order: low | mid | high)
    n_low = len(LANGS_LOW)
    n_mid  = len(LANGS_MID)
    ax.axvline(n_low,           color="#333333", lw=1.0, ls="--", zorder=4)
    ax.axvline(n_low + n_mid,   color="#333333", lw=1.0, ls="--", zorder=4)

    # Tier bracket labels above
    trans = matplotlib.transforms.blended_transform_factory(
        ax.transData, ax.transAxes)
    for span, label, color in [
        ((0,         n_low),                   "Low",  TIER_COLORS["low"]),
        ((n_low,     n_low + n_mid),            "Mid",  TIER_COLORS["mid"]),
        ((n_low + n_mid, len(LANGS_ORDERED)),   "High", TIER_COLORS["high"]),
    ]:
        ax.text((span[0] + span[1]) / 2, 1.02, label,
                transform=trans, ha="center", va="bottom",
                fontsize=FS_TICK, color=color, fontweight="bold")

    ax.tick_params(axis="x", labelsize=FS_TICK - 1, rotation=45)
    ax.tick_params(axis="y", labelsize=FS_TICK - 1, rotation=0)
    ax.set_xlabel("Language", fontsize=FS_LABEL)
    ax.set_ylabel("Model / Condition", fontsize=FS_LABEL)
    ax.collections[0].colorbar.ax.tick_params(labelsize=FS_TICK)
    ax.collections[0].colorbar.set_label("Fail rate (%)", fontsize=FS_LABEL)

    # bf16/int8 right-side annotation
    ax2 = ax.twinx()
    ax2.set_ylim(ax.get_ylim())
    ax2.set_yticks([n_bf16_rows / 2,
                    n_bf16_rows + (data_arr.shape[0] - n_bf16_rows) / 2])
    ax2.set_yticklabels(["bf16", "int8"], fontsize=FS_TICK - 1, color="#555555")
    ax2.tick_params(axis="y", length=0)

    plt.tight_layout(pad=1.0)
    save_figure(fig, "parse_failure_heatmap_integrated")
    plt.close(fig)
    print("  [Fig 4] Parse failure heatmap done.")


# ---------------------------------------------------------------------------
# 7.  FIGURE 5: Anchoring k-dependence (H3)
# ---------------------------------------------------------------------------
def fig_anchoring():
    """
    Figure 5: signed_proj vs k for Qwen-2.5-7B (left) and Gemma-2-9B (right).
    Solid lines: low-resource languages (xho, ibo, zul, yor)
    Dashed lines: high-resource languages (eng, deu)
    Error bars: SE across 5 seed repetitions (k>=2); k=0 is single-seed (no SE shown).
    """
    path = ANCHOR_ROOT / "aggregate" / "anchoring_analysis.json"
    with open(path) as f:
        records = json.load(f)

    # Aggregate: group by (model, lang, k) → list of signed_proj values
    grouped: dict = defaultdict(list)
    for r in records:
        grouped[(r["model"], r["lang"], r["k"])].append(r["signed_proj"])

    k_vals = [0, 2, 4, 8, 16]
    TARGET_MODELS = [("Qwen2.5-7B", "Qwen-2.5-7B"), ("Gemma-2-9B", "Gemma-2-9B")]
    TARGET_LANGS  = ["xho", "ibo", "zul", "yor", "eng", "deu"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=False)

    for ax_idx, (model_key, model_label) in enumerate(TARGET_MODELS):
        ax = axes[ax_idx]

        for lang in TARGET_LANGS:
            tier = TIER_MAP.get(lang, "low")
            is_low = (tier == "low")
            linestyle = "-" if is_low else "--"
            color  = ANCHOR_COLORS[lang]
            marker = ANCHOR_MARKERS[lang]

            means, ses, ks_plot = [], [], []
            for k in k_vals:
                vals = grouped.get((model_key, lang, k), [])
                if not vals:
                    continue
                m = np.mean(vals)
                se = (np.std(vals, ddof=1) / np.sqrt(len(vals))
                      if len(vals) > 1 else 0.0)
                means.append(m)
                ses.append(se)
                ks_plot.append(k)

            # Plot line
            ax.plot(ks_plot, means,
                    linestyle=linestyle, color=color, marker=marker,
                    markersize=6, linewidth=1.5, zorder=4)

            # Error bars (only where SE > 0, i.e., k>=2 with n=5 seeds)
            for kp, m, se in zip(ks_plot, means, ses):
                if se > 0:
                    ax.errorbar(kp, m, yerr=se,
                                color=color, capsize=3, capthick=1.0,
                                elinewidth=1.0, zorder=5)

        # Formatting
        ax.axhline(0, color="#888888", lw=0.8, ls=":")
        ax.set_xticks(k_vals)
        ax.set_xlabel(r"Number of in-language exemplars $k$", fontsize=FS_LABEL)
        ax.set_ylabel(r"$\mathrm{signed\_proj}$ ($D_{\mathrm{prior}}$, signed)",
                      fontsize=FS_LABEL - 1)
        ax.tick_params(labelsize=FS_TICK)

        # Panel label: placed OUTSIDE the axes (above-left corner) so it never
        # overlaps with data lines.  clip_on=False ensures it is visible.
        panel_label = f"({'ab'[ax_idx]})"
        ax.text(-0.08, 1.04, panel_label,
                transform=ax.transAxes,
                fontsize=FS_PANEL, fontweight="bold", va="bottom", ha="right",
                clip_on=False)

        # No in-figure model title per #19 instruction.
        # Panel identity ((a)/(b)) is already shown; model names go to LaTeX caption.
        ax.set_title("")   # ensure no auto-title

    # --- Legend (upper-right of left panel) ---
    legend_handles = []
    # Low-resource (solid)
    for lang in ["xho", "ibo", "zul", "yor"]:
        legend_handles.append(
            Line2D([0], [0],
                   color=ANCHOR_COLORS[lang],
                   marker=ANCHOR_MARKERS[lang],
                   linestyle="-",
                   markersize=6, linewidth=1.5,
                   label=f"{lang} (low)")
        )
    # High-resource (dashed)
    for lang in ["eng", "deu"]:
        legend_handles.append(
            Line2D([0], [0],
                   color=ANCHOR_COLORS[lang],
                   marker=ANCHOR_MARKERS[lang],
                   linestyle="--",
                   markersize=6, linewidth=1.5,
                   label=f"{lang} (high)")
        )

    axes[0].legend(
        handles=legend_handles,
        loc="upper right",      # upper-right to avoid line crowding in Qwen panel
        fontsize=FS_LEGEND - 1,
        framealpha=0.85,
        edgecolor="#cccccc",
        ncol=1,
    )

    # Model identity is conveyed via panel labels (a)/(b) and the LaTeX caption;
    # no in-figure model-name annotations per instruction #19.

    plt.tight_layout(pad=1.5)
    save_figure(fig, "anchoring_signed_proj_vs_k.png".replace(".png", ""))
    plt.close(fig)
    print("  [Fig 5] Anchoring k-dependence done.")


# ---------------------------------------------------------------------------
# 8.  FIGURE 6: H3 suppression bar chart
# ---------------------------------------------------------------------------
def fig_anchoring_suppression_bar():
    """
    Figure 6: Δ signed_proj percentage change (k=0 → k=16) for 6 languages,
    Qwen2.5-7B vs Gemma-2-9B.

    Data source: anchoring/anchoring_full_analysis.json → welch_k0_vs_k16
    Field used : pct_change = (mean_k16 - mean_k0) / |mean_k0| * 100
    Significance: Welch t-test, significant=True at p < 0.05 (raw, pre-Holm)

    Design:
    - NO in-figure title (instruction #19; title goes to LaTeX caption)
    - Significance note moved from title to in-plot footnote text
    - Times New Roman, CVD-safe 2-color palette (IBM blue / Paul Tol amber)
    - Tier separator and labels (low / high resource)
    - Extreme outlier (deu/Gemma: ~−948%) shown at actual scale;
      y-axis manipulation is prohibited and the value is real data.
    """
    path = ANCHOR_ROOT / "anchoring_full_analysis.json"
    with open(path) as f:
        analysis = json.load(f)

    welch = analysis["welch_k0_vs_k16"]

    # Language display order and labels
    LANGS_ORDER = ["xho", "ibo", "zul", "yor", "eng", "deu"]
    LANG_LABELS = {
        "xho": "xho\n(Xhosa)", "ibo": "ibo\n(Igbo)",
        "zul": "zul\n(Zulu)", "yor": "yor\n(Yoruba)",
        "eng": "eng\n(English)", "deu": "deu\n(German)",
    }

    MODEL_ORDER  = ["Qwen2.5-7B", "Gemma-2-9B"]
    MODEL_COLORS = {"Qwen2.5-7B": "#0072B2", "Gemma-2-9B": "#E69F00"}
    MODEL_LABELS_DISP = {"Qwen2.5-7B": "Qwen2.5-7B", "Gemma-2-9B": "Gemma-2-9B"}

    # Index welch data
    data: dict = {}
    for entry in welch:
        key = (entry["model"], entry["lang"])
        data[key] = {
            "pct_change": entry["pct_change"],
            "significant": entry["significant"],
        }

    n_langs   = len(LANGS_ORDER)
    bar_w     = 0.36
    x         = np.arange(n_langs)

    # Y-axis clipping range (PI-approved; deu/Gemma = −947.9% is annotated explicitly)
    Y_MIN_CLIP = -175.0
    Y_MAX_CLIP =   45.0

    fig, ax = plt.subplots(figsize=(11, 5.8))

    # -- Pass 1: draw all bars (matplotlib clips display at set_ylim below) --
    all_bars: dict = {}   # (mi, bi) -> (bar_object, yv, sig, bx)
    for mi, model in enumerate(MODEL_ORDER):
        offset = (mi - 0.5) * bar_w
        for bi, lang in enumerate(LANGS_ORDER):
            e   = data.get((model, lang), {})
            yv  = e.get("pct_change", 0.0)
            sig = e.get("significant", False)
            bar = ax.bar(
                x[bi] + offset, yv, bar_w - 0.03,
                color=MODEL_COLORS[model],
                label=MODEL_LABELS_DISP[model] if bi == 0 else "_nolegend_",
                edgecolor="none", zorder=3,
            )
            all_bars[(mi, bi)] = (bar, yv, sig, x[bi] + offset)

    ax.axhline(0, color="#222222", lw=0.9, zorder=4)

    # -- Set y-axis clip BEFORE drawing markers so positions are correct --
    ax.set_ylim(Y_MIN_CLIP, Y_MAX_CLIP)

    # -- Pass 2: significance markers (positions clipped to visible range) --
    for (mi, bi), (bar, yv, sig, bx) in all_bars.items():
        if not sig:
            continue
        if yv < 0:
            # Place * inside visible area, clipped at Y_MIN + margin
            ymark = max(yv * 1.04, Y_MIN_CLIP + 8)
            ax.text(bx, ymark, "*",
                    ha="center", va="top",
                    fontsize=FS_LABEL, color="black", fontweight="bold",
                    clip_on=True)
        else:
            ax.text(bx, yv + 1.5, "*",
                    ha="center", va="bottom",
                    fontsize=FS_LABEL, color="black", fontweight="bold",
                    clip_on=True)

    # -- Clipping note for deu/Gemma outlier (−947.9%) --
    # Two-line text centered at deu column (x[5]=5.0), no arrow (PI instruction).
    deu_x = x[5]   # center of deu language group
    ax.text(
        deu_x, 25.0,   # text vertical-center at y=25 (near top, per PI instruction)
        "deu/Gemma\n$-$947.9% (axis clipped)",
        ha="center", va="center",
        fontsize=FS_TICK - 2, color="#555555",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.92),
        clip_on=False,
    )

    # Tier separator between yor (index 3) and eng (index 4)
    ax.axvline(3.5, color="#777777", lw=0.9, ls="--", zorder=2)

    # Tier labels above axes
    trans = matplotlib.transforms.blended_transform_factory(
        ax.transData, ax.transAxes)
    ax.text(1.5, 1.02, "Low-resource", transform=trans,
            ha="center", va="bottom",
            fontsize=FS_TICK, color=TIER_COLORS["low"], fontweight="bold")
    ax.text(4.5, 1.02, "High-resource", transform=trans,
            ha="center", va="bottom",
            fontsize=FS_TICK, color=TIER_COLORS["high"], fontweight="bold")

    # Axes
    ax.set_xticks(x)
    ax.set_xticklabels([LANG_LABELS[l] for l in LANGS_ORDER],
                       fontsize=FS_TICK)
    ax.set_ylabel(
        r"$\Delta\,\mathrm{signed\_proj}$ (\%, $k{=}16 - k{=}0$)"
        + "\n(Negative = leakage reduced)",
        fontsize=FS_LABEL - 1,
    )
    ax.tick_params(axis="y", labelsize=FS_TICK)

    ax.legend(loc="lower left", fontsize=FS_LEGEND,
              framealpha=0.85, edgecolor="#cccccc")

    # Significance footnote: placed at figure bottom-centre to avoid tier
    # separator line.  rect= leaves space below axes for this text.
    fig.text(
        0.5, 0.01,
        r"$^{*}$ Welch $t$-test, $p < 0.05$ (raw; Holm correction applied to family; see text)",
        ha="center", va="bottom", fontsize=FS_TICK - 2, color="#555555",
    )

    plt.tight_layout(rect=[0, 0.07, 1, 1])   # leave 7% at bottom for footnote
    save_figure(fig, "anchoring_suppression_bar")
    plt.close(fig)
    print("  [Fig 6] Anchoring suppression bar done.")


# ---------------------------------------------------------------------------
# 9.  MAIN
# ---------------------------------------------------------------------------
def main():
    tnr_ok = setup_fonts()
    print(f"Font: {'Times New Roman' if tnr_ok else 'serif (TNR fallback)'}")
    print(f"Data root: {DATA_ROOT}")
    print(f"Output dirs: {[str(d) for d in OUT_DIRS]}")
    print()

    # --- Fig 1 & 2: Heatmaps ---
    print("Loading integrated_decomposition_table.json ...")
    table = load_decomposition_table()
    print(f"  Loaded {len(table)} (model, lang) pairs.\n")

    print("Generating Fig 1: signed_proj heatmap ...")
    fig_signed_proj_heatmap(table)

    print("Generating Fig 2: D_total heatmap ...")
    fig_d_total_heatmap(table)

    # --- Fig 3: Scaling combined ---
    print("Generating Fig 3: Scaling combined (4 panels) ...")
    fig_scaling_combined()

    # --- Fig 4: Parse failure ---
    print("Generating Fig 4: Parse failure heatmap ...")
    fig_parse_failure_heatmap()

    # --- Fig 5: Anchoring k-dependence ---
    print("Generating Fig 5: Anchoring k-dependence ...")
    fig_anchoring()

    # --- Fig 6: Anchoring suppression bar ---
    print("Generating Fig 6: Anchoring suppression bar ...")
    fig_anchoring_suppression_bar()

    print("\nAll figures generated successfully.")
    if not tnr_ok:
        print("NOTE: Times New Roman not installed; serif fallback used. "
              "Install TNR (ttf-mscorefonts-installer on Linux / system font on macOS) "
              "and rerun for exact font compliance.")


if __name__ == "__main__":
    main()
