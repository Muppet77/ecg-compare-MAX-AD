#!/usr/bin/env python3
"""Analyze ECG beat repeatability across acquisition paths."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

try:
    from scipy.signal import find_peaks
except ModuleNotFoundError:
    find_peaks = None


AD_COLOR = "#a82727"
AD_OVERLAY_COLOR = "rgba(168,39,39,0.10)"
AD_MEAN_COLOR = "#a82727"
MAX_COLOR = "#239123"
MAX_OVERLAY_COLOR = "rgba(35,145,35,0.10)"
MAX_MEAN_COLOR = "#239123"


@dataclass(frozen=True)
class BeatRepeatabilityConfig:
    """Represent beat repeatability config."""

    results_dir: Path = Path("analysis_results")
    pre_r_ms: float = 250.0
    post_r_ms: float = 450.0
    max_overlay_beats: int = 1200


@dataclass(frozen=True)
class DeviceSignalSpec:
    """Represent device signal spec."""

    label: str
    column: str
    color: str


@dataclass(frozen=True)
class BeatRepeatabilityResult:
    """Represent beat repeatability result."""

    measurement: str
    bpm: float
    device: str
    beat_count: int
    mean_rmse: float
    median_rmse: float
    std_rmse: float


class BeatMath:
    """Represent beat math."""

    @staticmethod
    def infer_bpm(name: str) -> Optional[float]:
        """Infer bpm."""
        match = re.search(r"(?P<bpm>\d+(?:[.,]\d+)?)\s*_?bpm", name.lower())
        if match:
            return float(match.group("bpm").replace(",", "."))
        return None

    @staticmethod
    def infer_fs(time_s: Sequence[float]) -> float:
        """Infer fs."""
        t = np.asarray(time_s, dtype=float)
        dt = np.nanmedian(np.diff(t))
        if not np.isfinite(dt) or dt <= 0:
            return 250.0
        return float(1.0 / dt)

    @staticmethod
    def normalize(values: Sequence[float]) -> np.ndarray:
        """Normalize the requested operation."""
        arr = np.asarray(values, dtype=float)
        med = np.nanmedian(arr)
        sd = np.nanstd(arr)
        if not np.isfinite(sd) or sd < 1e-12:
            return np.full_like(arr, np.nan)
        return (arr - med) / sd

    @staticmethod
    def detect_r_peaks(signal_norm: np.ndarray, fs: float, bpm: float) -> np.ndarray:
        """Detect r peaks."""
        if find_peaks is None:
            raise ModuleNotFoundError("scipy is required to detect R peaks. Install scipy or use --plot-only.")
        rr_s = 60.0 / bpm
        distance = max(1, int(round(0.55 * rr_s * fs)))
        prominence = max(0.35, 0.30 * np.nanstd(signal_norm))
        height = np.nanpercentile(signal_norm, 75)
        peaks, _ = find_peaks(signal_norm, distance=distance, prominence=prominence, height=height)
        return peaks.astype(int)

    @staticmethod
    def rmse_each_beat(beats: np.ndarray, mean_beat: np.ndarray) -> np.ndarray:
        """Return rmse each beat."""
        diff = beats - mean_beat[None, :]
        return np.sqrt(np.nanmean(diff**2, axis=1))


class ECGBeatMeasurement:
    """Represent e c g beat measurement."""

    DEVICE_SPECS = [
        DeviceSignalSpec("AD", "ad_canonical_uV", AD_OVERLAY_COLOR),
        DeviceSignalSpec("MAX", "max_canonical_aligned_scaled_uV", MAX_OVERLAY_COLOR),
    ]

    def __init__(self, measurement_dir: Path):
        """Initialize the object."""
        self.measurement_dir = measurement_dir
        self.name = measurement_dir.name
        self.stats_path = measurement_dir / "statistics_input_data.csv"
        self.output_dir = measurement_dir / "beat_repeatability"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._data: Optional[pd.DataFrame] = None

    @property
    def bpm(self) -> Optional[float]:
        """Return bpm."""
        return BeatMath.infer_bpm(self.name)

    @property
    def data(self) -> pd.DataFrame:
        """Return data."""
        if self._data is None:
            self._data = pd.read_csv(self.stats_path)
        return self._data

    @property
    def time_col(self) -> str:
        """Return time col."""
        return "stitched_time_s" if "stitched_time_s" in self.data.columns else "time_s"

    @property
    def fs(self) -> float:
        """Return fs."""
        return BeatMath.infer_fs(self.data[self.time_col].to_numpy())

    @property
    def stitch_blocks(self) -> np.ndarray:
        """Return stitch blocks."""
        if "stitch_block_id" in self.data.columns:
            return self.data["stitch_block_id"].to_numpy()
        return np.zeros(len(self.data), dtype=int)


class BeatExtractor:
    """Represent beat extractor."""

    def __init__(self, config: BeatRepeatabilityConfig):
        """Initialize the object."""
        self.config = config

    def extract(self, measurement: ECGBeatMeasurement, spec: DeviceSignalSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return extract."""
        bpm = measurement.bpm
        if bpm is None:
            return np.empty((0, 0)), np.array([]), np.array([], dtype=int)

        y = BeatMath.normalize(measurement.data[spec.column].to_numpy(dtype=float))
        fs = measurement.fs
        pre = int(round(self.config.pre_r_ms / 1000.0 * fs))
        post = int(round(self.config.post_r_ms / 1000.0 * fs))
        win_len = pre + post + 1
        rel_time_ms = (np.arange(win_len) - pre) / fs * 1000.0
        peaks = BeatMath.detect_r_peaks(y, fs, bpm)
        blocks = measurement.stitch_blocks

        beats = []
        kept_peaks = []
        for peak in peaks:
            lo = peak - pre
            hi = peak + post + 1
            if lo < 0 or hi > len(y):
                continue
            if not np.all(blocks[lo:hi] == blocks[peak]):
                continue
            beat = y[lo:hi]
            if len(beat) != win_len or not np.all(np.isfinite(beat)):
                continue
            beats.append(beat)
            kept_peaks.append(peak)

        if not beats:
            return np.empty((0, win_len)), rel_time_ms, np.array([], dtype=int)
        return np.vstack(beats), rel_time_ms, np.asarray(kept_peaks, dtype=int)


class BeatRepeatabilityAnalyzer:
    """Represent beat repeatability analyzer."""

    def __init__(self, config: BeatRepeatabilityConfig):
        """Initialize the object."""
        self.config = config
        self.extractor = BeatExtractor(config)

    def analyze_device(self, measurement: ECGBeatMeasurement, spec: DeviceSignalSpec) -> BeatRepeatabilityResult:
        """Return analyze device."""
        beats, rel_time_ms, peaks = self.extractor.extract(measurement, spec)
        if beats.size == 0:
            result = BeatRepeatabilityResult(measurement.name, float(measurement.bpm or np.nan), spec.label, 0, np.nan, np.nan, np.nan)
            self._save_empty_device(measurement, spec, rel_time_ms)
            return result

        mean_beat = np.nanmean(beats, axis=0)
        rmse = BeatMath.rmse_each_beat(beats, mean_beat)
        device_df = pd.DataFrame(
            {
                "relative_time_ms": rel_time_ms,
                "mean_beat_norm": mean_beat,
            }
        )
        device_df.to_csv(measurement.output_dir / f"{spec.label.lower()}_mean_beat.csv", index=False)
        pd.DataFrame({"peak_index": peaks, "rmse_to_mean": rmse}).to_csv(
            measurement.output_dir / f"{spec.label.lower()}_beat_rmse.csv",
            index=False,
        )
        np.save(measurement.output_dir / f"{spec.label.lower()}_beats.npy", beats)

        return BeatRepeatabilityResult(
            measurement=measurement.name,
            bpm=float(measurement.bpm or np.nan),
            device=spec.label,
            beat_count=int(len(beats)),
            mean_rmse=float(np.nanmean(rmse)),
            median_rmse=float(np.nanmedian(rmse)),
            std_rmse=float(np.nanstd(rmse)),
        )

    def analyze_measurement(self, measurement: ECGBeatMeasurement) -> List[BeatRepeatabilityResult]:
        """Return analyze measurement."""
        results = [self.analyze_device(measurement, spec) for spec in measurement.DEVICE_SPECS]
        pd.DataFrame([r.__dict__ for r in results]).to_csv(
            measurement.output_dir / "beat_repeatability_summary.csv",
            index=False,
        )
        self._plot_measurement_overlay(measurement)
        return results

    def _save_empty_device(self, measurement: ECGBeatMeasurement, spec: DeviceSignalSpec, rel_time_ms: np.ndarray) -> None:
        """Return save empty device."""
        pd.DataFrame({"relative_time_ms": rel_time_ms, "mean_beat_norm": np.nan}).to_csv(
            measurement.output_dir / f"{spec.label.lower()}_mean_beat.csv",
            index=False,
        )
        pd.DataFrame(columns=["peak_index", "rmse_to_mean"]).to_csv(
            measurement.output_dir / f"{spec.label.lower()}_beat_rmse.csv",
            index=False,
        )

    def _plot_measurement_overlay(self, measurement: ECGBeatMeasurement) -> None:
        """Return plot measurement overlay."""
        fig = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=("AD", "MAX"),
            shared_yaxes=True,
            horizontal_spacing=0.08,
        )

        for col_idx, spec in enumerate(measurement.DEVICE_SPECS, start=1):
            beats_path = measurement.output_dir / f"{spec.label.lower()}_beats.npy"
            mean_path = measurement.output_dir / f"{spec.label.lower()}_mean_beat.csv"
            if not beats_path.exists() or not mean_path.exists():
                continue
            beats = np.load(beats_path)
            mean_df = pd.read_csv(mean_path)
            if beats.size == 0 or mean_df.empty:
                continue

            rel_time = mean_df["relative_time_ms"].to_numpy()
            overlay = self._overlay_trace_arrays(beats, rel_time, spec.color, spec.label)
            fig.add_trace(overlay, row=1, col=col_idx)
            fig.add_trace(
                go.Scatter(
                    x=rel_time,
                    y=mean_df["mean_beat_norm"],
                    mode="lines",
                    name=f"{spec.label} mean",
                    line=dict(width=3, color=self._mean_device_color(spec)),
                    opacity=1.0,
                    hovertemplate=(
                        "Time: %{x:.1f} ms<br>"
                        "Mean amplitude: %{y:.4f}<extra></extra>"
                    ),
                ),
                row=1,
                col=col_idx,
            )

        fig.add_vline(x=0, line_width=1, line_dash="dash", line_color="#6B7280", opacity=0.75)
        fig.update_xaxes(
            title_text="Time relative to R [ms]",
            showgrid=True,
            gridcolor="#E8EDF5",
            zeroline=False,
            linecolor="#DCE4EF",
            title_font=dict(size=22),
            tickfont=dict(size=19),
        )
        fig.update_yaxes(
            title_text="Amplitude [z-score]",
            showgrid=True,
            gridcolor="#E8EDF5",
            zeroline=False,
            linecolor="#DCE4EF",
            title_font=dict(size=22),
            tickfont=dict(size=19),
            row=1,
            col=1,
        )
        fig.update_layout(
            title=dict(text=f"Beat repeatability: {measurement.name}", font=dict(size=28)),
            template="plotly_white",
            height=620,
            width=1180,
            showlegend=True,
            legend=dict(
                title=dict(text="Signal", font=dict(size=21)),
                font=dict(size=20),
            ),
            margin=dict(l=105, r=55, t=120, b=100),
            font=dict(family="Arial", size=20, color="#2F3A4A"),
            plot_bgcolor="white",
            paper_bgcolor="white",
        )
        fig.update_annotations(font_size=22)
        fig.write_html(measurement.output_dir / "beat_overlay_mean.html", include_plotlyjs=True)

    @staticmethod
    def _mean_device_color(spec: DeviceSignalSpec) -> str:
        """Return mean device color."""
        if spec.label == "AD":
            return AD_MEAN_COLOR
        if spec.label == "MAX":
            return MAX_MEAN_COLOR
        return "#111111"

    def _overlay_trace_arrays(self, beats: np.ndarray, rel_time_ms: np.ndarray, color: str, label: str) -> go.Scatter:
        """Return overlay trace arrays."""
        if len(beats) > self.config.max_overlay_beats:
            idx = np.linspace(0, len(beats) - 1, self.config.max_overlay_beats).astype(int)
            beats = beats[idx]

        x_parts = []
        y_parts = []
        nan = np.array([np.nan])
        for beat in beats:
            x_parts.extend([rel_time_ms, nan])
            y_parts.extend([beat, nan])
        return go.Scatter(
            x=np.concatenate(x_parts),
            y=np.concatenate(y_parts),
            mode="lines",
            name=f"{label} beats (n={len(beats)})",
            line=dict(width=1, color=color),
            showlegend=True,
            hoverinfo="skip",
        )


class BeatRepeatabilityComparisonPlotter:
    """Represent beat repeatability comparison plotter."""

    DEVICE_COLORS = {
        "AD": AD_COLOR,
        "MAX": MAX_COLOR,
    }

    def __init__(self, config: BeatRepeatabilityConfig):
        """Initialize the object."""
        self.config = config

    def plot(self, summary: pd.DataFrame) -> None:
        """Plot plot."""
        if summary.empty:
            return

        measurement_order = (
            summary[["measurement", "bpm"]]
            .drop_duplicates(subset=["measurement"], keep="first")
            .reset_index(drop=True)
        )
        measurement_order["scenario"] = np.arange(1, len(measurement_order) + 1)
        measurement_order["scenario_label"] = measurement_order["scenario"].map(lambda v: f"[{v}]")
        plot_data = summary.merge(measurement_order[["measurement", "scenario", "scenario_label"]], on="measurement", how="left")

        fig = go.Figure()
        for device, group in plot_data.groupby("device", sort=False):
            group = group.sort_values("scenario")
            fig.add_trace(
                go.Bar(
                    x=group["scenario_label"],
                    y=group["mean_rmse"],
                    name=device,
                    marker=dict(
                        color=self.DEVICE_COLORS.get(device),
                        line=dict(color="black", width=0.8),
                    ),
                    customdata=np.stack(
                        [
                            group["measurement"],
                            group["bpm"].map(lambda v: f"{v:g}"),
                            group["beat_count"].map(lambda v: f"{int(v)}"),
                            group["median_rmse"].map(lambda v: f"{v:.4f}"),
                            group["std_rmse"].map(lambda v: f"{v:.4f}"),
                        ],
                        axis=-1,
                    ),
                    hovertemplate=(
                        "Scenario: %{customdata[0]}<br>"
                        "BPM: %{customdata[1]}<br>"
                        "Device: " + device + "<br>"
                        "Mean RMSE: %{y:.4f}<br>"
                        "Median RMSE: %{customdata[3]}<br>"
                        "Std RMSE: %{customdata[4]}<br>"
                        "Beats: %{customdata[2]}<extra></extra>"
                    ),
                )
            )

        fig.update_layout(
            title=dict(text="Beat Repeatability Mean RMSE", font=dict(size=18, color="black"), x=0.5),
            xaxis_title="Measurement scenario",
            yaxis_title="Mean RMSE to mean beat [z-score]",
            barmode="group",
            template="plotly_white",
            height=650,
            width=1180,
            bargap=0.28,
            bargroupgap=0.08,
            legend=dict(
                title=None,
                font=dict(size=13, color="black"),
                orientation="h",
                x=1,
                xanchor="right",
                y=1.08,
                yanchor="bottom",
            ),
            margin=dict(l=90, r=35, t=95, b=95),
            font=dict(family="Arial", size=13, color="black"),
            plot_bgcolor="white",
            paper_bgcolor="white",
        )
        fig.update_yaxes(
            showgrid=True,
            gridcolor="rgba(0,0,0,0.28)",
            griddash="dash",
            rangemode="tozero",
            zeroline=False,
            linecolor="black",
            mirror=True,
            ticks="outside",
            title_font=dict(size=14, color="black"),
            tickfont=dict(size=12, color="black"),
        )
        fig.update_xaxes(
            showgrid=False,
            linecolor="black",
            mirror=True,
            ticks="outside",
            title_font=dict(size=14, color="black"),
            tickfont=dict(size=12, color="black"),
        )

        output_path = self.config.results_dir / "beat_repeatability_mean_rmse_bar.html"
        fig.write_html(output_path, include_plotlyjs=True)
        fig.write_html(self.config.results_dir / "beat_repeatability_rmse_comparison.html", include_plotlyjs=True)


class BeatRepeatabilityApp:
    """Represent beat repeatability app."""

    def __init__(self, config: BeatRepeatabilityConfig):
        """Initialize the object."""
        self.config = config
        self.analyzer = BeatRepeatabilityAnalyzer(config)
        self.plotter = BeatRepeatabilityComparisonPlotter(config)

    def discover_measurements(self) -> List[ECGBeatMeasurement]:
        """Return discover measurements."""
        measurements = []
        for stats_path in sorted(self.config.results_dir.glob("*/statistics_input_data.csv")):
            measurement = ECGBeatMeasurement(stats_path.parent)
            if measurement.bpm is None:
                continue
            measurements.append(measurement)
        return measurements

    def run(self) -> pd.DataFrame:
        """Run the requested operation."""
        rows: List[Dict[str, float | str | int]] = []
        for measurement in self.discover_measurements():
            print(f"[INFO] Beat repeatability: {measurement.name}")
            rows.extend(r.__dict__ for r in self.analyzer.analyze_measurement(measurement))

        summary = pd.DataFrame(rows)
        summary = summary.sort_values(["bpm", "device"]).reset_index(drop=True)
        summary.to_csv(self.config.results_dir / "beat_repeatability_summary_all_bpm.csv", index=False)
        self.plotter.plot(summary)
        return summary

    def plot_existing(self) -> pd.DataFrame:
        """Plot existing."""
        for measurement in self.discover_measurements():
            print(f"[INFO] Refresh beat repeatability plot: {measurement.name}")
            self.analyzer._plot_measurement_overlay(measurement)

        summary_path = self.config.results_dir / "beat_repeatability_summary_all_bpm.csv"
        if summary_path.exists():
            summary = pd.read_csv(summary_path)
            self.plotter.plot(summary)
            return summary
        return pd.DataFrame()


def parse_args() -> argparse.Namespace:
    """Parse args."""
    parser = argparse.ArgumentParser(description="Beat overlay and repeatability analysis for AD and MAX.")
    parser.add_argument("--results-dir", default="analysis_results", help="Root results directory.")
    parser.add_argument("--pre-r-ms", type=float, default=250.0, help="Window before R peak in milliseconds.")
    parser.add_argument("--post-r-ms", type=float, default=450.0, help="Window after R peak in milliseconds.")
    parser.add_argument("--max-overlay-beats", type=int, default=1200, help="Maximum beats drawn per device overlay.")
    parser.add_argument("--plot-only", action="store_true", help="Refresh plots from existing beat arrays and summaries.")
    return parser.parse_args()


def main() -> None:
    """Run the requested operation."""
    args = parse_args()
    config = BeatRepeatabilityConfig(
        results_dir=Path(args.results_dir),
        pre_r_ms=args.pre_r_ms,
        post_r_ms=args.post_r_ms,
        max_overlay_beats=args.max_overlay_beats,
    )
    app = BeatRepeatabilityApp(config)
    summary = app.plot_existing() if args.plot_only else app.run()
    print(summary.to_string(index=False))
    print(f"Saved summary: {config.results_dir / 'beat_repeatability_summary_all_bpm.csv'}")
    print(f"Saved mean RMSE bar chart: {config.results_dir / 'beat_repeatability_mean_rmse_bar.html'}")
    print(f"Saved comparison plot: {config.results_dir / 'beat_repeatability_rmse_comparison.html'}")


if __name__ == "__main__":
    main()
