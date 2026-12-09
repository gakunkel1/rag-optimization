import warnings
from contextlib import contextmanager

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

CM = 1 / 2.54

# Lightest -> darkest
DEFAULT_SERIES_STYLES = [
    {"marker": "o", "face": "white",   "edge": "black"},
    {"marker": "s", "face": "#8c8c8c", "edge": "black"},
    {"marker": "^", "face": "black",   "edge": "black"},
    {"marker": "D", "face": "#d0d0d0", "edge": "black"},
    {"marker": "v", "face": "#505050", "edge": "black"},
]


class APAChartFormatter:
    def __init__(self, font_name="Calibri", font_size=10, width_cm=16.51,
                 dpi=300, labels=None, series_styles=None):
        self.font_name = font_name
        self.font_size = font_size
        self.width_cm = width_cm
        self.dpi = dpi
        self.labels = dict(labels or {})
        self.series_styles = series_styles or DEFAULT_SERIES_STYLES

    @contextmanager
    def _style(self):
        rc = {
            "font.family": self._font_family(),
            "font.size": self.font_size,
            "axes.titlesize": self.font_size,
            "axes.labelsize": self.font_size,
            "xtick.labelsize": self.font_size - 1,
            "ytick.labelsize": self.font_size,
            "legend.fontsize": self.font_size - 1,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 3,
            "ytick.major.size": 0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "axes.edgecolor": "black",
            "text.color": "black",
            "axes.labelcolor": "black",
            "xtick.color": "black",
            "ytick.color": "black",
            "savefig.dpi": self.dpi,
            "figure.dpi": 100,
        }
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="findfont")
            with plt.rc_context(rc):
                yield

    def _font_family(self):
        """Requested font first, then metric-compatible fallbacks; only names
        that are installed, so matplotlib doesn't log a warning per text item."""
        installed = {f.name for f in font_manager.fontManager.ttflist}
        wanted = [self.font_name, "Carlito", "Arial", "Liberation Sans", "DejaVu Sans"]
        return [f for f in wanted if f in installed] or ["DejaVu Sans"]

    def _label(self, value):
        return self.labels.get(value, str(value))

    def _order(self, values, explicit=None):
        present = list(dict.fromkeys(values))
        if explicit is not None:
            return [v for v in explicit if v in present]
        keys = list(self.labels)
        known = sorted([v for v in present if v in keys], key=keys.index)
        return known + [v for v in present if v not in keys]

    def _style_for(self, i):
        return self.series_styles[i % len(self.series_styles)]

    def _prepare(self, df, panel_col, group_col, series_col, mean_col,
                 lower_col, upper_col, baseline_group, panel_order,
                 group_order, series_order):
        data = df.dropna(subset=[mean_col]).copy()
        is_base = (data[group_col] == baseline_group) if baseline_group is not None \
            else pd.Series(False, index=data.index)
        base = data[is_base]
        cond = data[~is_base]
        panels = self._order(data[panel_col], panel_order)
        groups = self._order(cond[group_col], group_order)
        series = self._order(cond[series_col], series_order)
        return cond, base, panels, groups, series

    @staticmethod
    def _baseline_row(base, panel_col, panel):
        rows = base[base[panel_col] == panel]
        return None if rows.empty else rows.iloc[0]

    def _legend(self, fig, series, baseline_shown, baseline_label, kind,
                style_idx=None):
        style_idx = style_idx or {s: j for j, s in enumerate(series)}
        handles = []
        for s in series:
            st = self._style_for(style_idx[s])
            if kind == "dot":
                handles.append(Line2D([], [], linestyle="none", marker=st["marker"],
                                      markersize=5, markerfacecolor=st["face"],
                                      markeredgecolor=st["edge"],
                                      markeredgewidth=0.8, label=self._label(s)))
            else:
                handles.append(Patch(facecolor=st["face"], edgecolor=st["edge"],
                                     linewidth=0.6, label=self._label(s)))
        if baseline_shown:
            handles.append(Line2D([], [], color="#4d4d4d", linestyle=(0, (4, 2)),
                                  linewidth=0.9, label=baseline_label))
        fig.legend(handles=handles, loc="outside upper center",
                   ncol=len(handles), frameon=False, handlelength=1.6,
                   columnspacing=1.4, handletextpad=0.5)

    def forest_plot(self, df, value_label, *,
                    panel_col="dataset", group_col="chunking_method",
                    series_col="reranker_tier", mean_col="mean",
                    lower_col="ci_lower", upper_col="ci_upper",
                    baseline_group="None", baseline_label="No retrieval (baseline)",
                    panel_order=None, group_order=None, series_order=None,
                    share_x=False, log_scale=False, include_zero=False,
                    x_limits=None, width_cm=None, row_height_cm=0.42):
        """
        Horizontal dot-and-whisker (forest) plot, one panel per `panel_col`.

        log_scale    : for latency, etc where conditions differ by orders of magnitude
        include_zero : extend axis to 0
        x_limits     : (lo, hi), or {panel: (lo, hi)} for per-panel limits
        """
        cond, base, panels, groups, series = self._prepare(
            df, panel_col, group_col, series_col, mean_col, lower_col, upper_col,
            baseline_group, panel_order, group_order, series_order)

        style_idx = {s: j for j, s in enumerate(series)}  # fixed per series

        if log_scale:
            bad = cond[(cond[lower_col] <= 0) | (cond[mean_col] <= 0)]
            if not bad.empty:
                names = ", ".join(
                    f"{self._label(r[panel_col])} / {self._label(r[group_col])} / "
                    f"{self._label(r[series_col])}" for _, r in bad.iterrows())
                warnings.warn(f"log scale: left out non-positive rows ({names}). "
                              "Mention this in the figure note.")
                cond = cond.drop(bad.index)
                series = [s for s in series if (cond[series_col] == s).any()]

        n_s = len(series)
        gap = 0.9
        step = n_s + gap
        positions = {(g, s): i * step + j
                     for i, g in enumerate(groups) for j, s in enumerate(series)}
        centers = [i * step + (n_s - 1) / 2 for i in range(len(groups))]
        n_rows = len(groups) * n_s + (len(groups) - 1) * gap

        width = width_cm or self.width_cm
        height = row_height_cm * n_rows + 2.6

        with self._style():
            fig, axes = plt.subplots(
                1, len(panels), sharey=True, sharex=share_x,
                figsize=(width * CM, height * CM), layout="constrained", squeeze=False)
            axes = axes[0]
            baseline_shown = False

            for ax, panel in zip(axes, panels):
                b = self._baseline_row(base, panel_col, panel)
                if b is not None:
                    ax.axvspan(b[lower_col], b[upper_col], color="#e6e6e6",
                               linewidth=0, zorder=0)
                    ax.axvline(b[mean_col], color="#4d4d4d", linestyle=(0, (4, 2)),
                               linewidth=0.9, zorder=1)
                    baseline_shown = True

                for i in range(1, len(groups)):
                    ax.axhline(i * step - (gap + 1) / 2,
                               color="#d9d9d9", linewidth=0.5, zorder=0)

                sub = cond[cond[panel_col] == panel]
                for s in series:
                    st = self._style_for(style_idx[s])
                    rows = sub[sub[series_col] == s]
                    rows = rows[rows[group_col].isin(groups)]
                    if rows.empty:
                        continue
                    y = [positions[(g, s)] for g in rows[group_col]]
                    m = rows[mean_col].to_numpy(float)
                    lo = rows[lower_col].to_numpy(float)
                    hi = rows[upper_col].to_numpy(float)
                    ax.errorbar(m, y, xerr=[np.clip(m - lo, 0, None),
                                            np.clip(hi - m, 0, None)],
                                fmt="none", ecolor="black", elinewidth=0.8,
                                capsize=2, capthick=0.8, zorder=2)
                    ax.plot(m, y, linestyle="none", marker=st["marker"],
                            markersize=5, markerfacecolor=st["face"],
                            markeredgecolor=st["edge"], markeredgewidth=0.8,
                            zorder=3)

                ax.set_title(self._label(panel), pad=4)
                if log_scale:
                    ax.set_xscale("log")
                    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                if include_zero and not log_scale:
                    lo_, hi_ = ax.get_xlim()
                    ax.set_xlim(min(0, lo_), hi_)
                if x_limits is not None:
                    lim = x_limits.get(panel) if isinstance(x_limits, dict) else x_limits
                    if lim is not None:
                        ax.set_xlim(*lim)
                ax.spines["left"].set_visible(False)

            axes[0].set_yticks(centers)
            axes[0].set_yticklabels([self._label(g) for g in groups])
            axes[0].set_ylim(n_rows - 0.4, -0.6)  # first group at the top
            fig.supxlabel(value_label, fontsize=self.font_size)
            self._legend(fig, series, baseline_shown, baseline_label, "dot",
                         style_idx)
        return fig

    def column_chart(self, df, value_label, *,
                     panel_col="dataset", group_col="chunking_method",
                     series_col="reranker_tier", mean_col="mean",
                     lower_col="ci_lower", upper_col="ci_upper",
                     baseline_group="None", baseline_label="No retrieval (baseline)",
                     panel_order=None, group_order=None, series_order=None,
                     share_y=False, y_limits=None, width_cm=None, height_cm=7.0):
        """
        Grouped columns with 95% CI error bars, one panel per `panel_col`. Bars start at 0.
        """
        cond, base, panels, groups, series = self._prepare(
            df, panel_col, group_col, series_col, mean_col, lower_col, upper_col,
            baseline_group, panel_order, group_order, series_order)

        n_s = len(series)
        slot = 0.8 / n_s
        bar_w = slot * 0.88
        x = np.arange(len(groups))

        with self._style():
            fig, axes = plt.subplots(
                1, len(panels), sharey=share_y,
                figsize=((width_cm or self.width_cm) * CM, height_cm * CM),
                layout="constrained", squeeze=False)
            axes = axes[0]
            baseline_shown = False

            for ax, panel in zip(axes, panels):
                b = self._baseline_row(base, panel_col, panel)
                if b is not None:
                    ax.axhspan(b[lower_col], b[upper_col], color="#e6e6e6",
                               linewidth=0, zorder=0)
                    ax.axhline(b[mean_col], color="#4d4d4d", linestyle=(0, (4, 2)),
                               linewidth=0.9, zorder=4)
                    baseline_shown = True

                sub = cond[cond[panel_col] == panel]
                for j, s in enumerate(series):
                    st = self._style_for(j)
                    rows = sub[sub[series_col] == s].set_index(group_col)
                    rows = rows.reindex(groups)
                    m = rows[mean_col].to_numpy(float)
                    lo = rows[lower_col].to_numpy(float)
                    hi = rows[upper_col].to_numpy(float)
                    xs = x - 0.4 + slot * (j + 0.5)
                    ax.bar(xs, m, width=bar_w, color=st["face"],
                           edgecolor=st["edge"], linewidth=0.6, zorder=2)
                    ax.errorbar(xs, m, yerr=[np.clip(m - lo, 0, None),
                                             np.clip(hi - m, 0, None)],
                                fmt="none", ecolor="black", elinewidth=0.8,
                                capsize=2, capthick=0.8, zorder=3)

                ax.set_xticks(x)
                ax.set_xticklabels([self._label(g) for g in groups])
                ax.tick_params(axis="x", length=0)
                ax.tick_params(axis="y", length=3)
                ax.set_title(self._label(panel), pad=4)
                ax.set_ylim(bottom=0)
                if y_limits is not None:
                    lim = y_limits.get(panel) if isinstance(y_limits, dict) else y_limits
                    if lim is not None:
                        ax.set_ylim(*lim)

            fig.supylabel(value_label, fontsize=self.font_size)
            self._legend(fig, series, baseline_shown, baseline_label, "bar")
        return fig

    def save(self, fig, path, close=True):
        """Save as .png / .tiff (raster, at self.dpi) or .pdf / .svg (vector)."""
        fig.savefig(path, dpi=self.dpi)
        if close:
            plt.close(fig)