#!/usr/bin/env python3
"""Generate object-oriented ECG comparison reports."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.signal import find_peaks, welch
from scipy.stats import pearsonr, t as student_t

from synthetic_ecg_class import SyntheticECG


@dataclass(frozen=True)
class ReportConfig:
    """Represent report config."""

    results_dir: Path = Path("analysis_results")
    max_plot_points: int = 60000
    drift_window_s: float = 2.0
    psd_max_hz: float = 45.0
    synthetic_seed: int = 42


@dataclass(frozen=True)
class SignalMetrics:
    """Represent signal metrics."""

    pearson_r: float
    mae: float
    rmse: float
    nrmse: float


class SignalMath:
    """Represent signal math."""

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
    def metrics(reference: Sequence[float], compared: Sequence[float]) -> SignalMetrics:
        """Return metrics."""
        ref = np.asarray(reference, dtype=float)
        cmp = np.asarray(compared, dtype=float)
        mask = np.isfinite(ref) & np.isfinite(cmp)
        if np.sum(mask) < 3:
            return SignalMetrics(np.nan, np.nan, np.nan, np.nan)
        ref = ref[mask]
        cmp = cmp[mask]
        diff = cmp - ref
        rmse = float(np.sqrt(np.mean(diff**2)))
        scale = float(np.nanmax(ref) - np.nanmin(ref))
        return SignalMetrics(
            pearson_r=float(pearsonr(ref, cmp)[0]),
            mae=float(np.mean(np.abs(diff))),
            rmse=rmse,
            nrmse=float(rmse / scale) if scale > 1e-12 else np.nan,
        )

    @staticmethod
    def distribution_summary(prefix: str, values: Sequence[float]) -> Dict[str, float]:
        """Return distribution summary."""
        arr = np.asarray(values, dtype=float)
        arr = arr[np.isfinite(arr)]
        n = int(arr.size)
        empty = {
            f"{prefix}_window_n": 0,
            f"{prefix}_window_mean": np.nan,
            f"{prefix}_window_std": np.nan,
            f"{prefix}_window_sem": np.nan,
            f"{prefix}_window_ci95_low": np.nan,
            f"{prefix}_window_ci95_high": np.nan,
            f"{prefix}_window_median": np.nan,
            f"{prefix}_window_q1": np.nan,
            f"{prefix}_window_q3": np.nan,
            f"{prefix}_window_iqr": np.nan,
        }
        if n == 0:
            return empty

        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=1)) if n > 1 else np.nan
        sem = float(std / np.sqrt(n)) if n > 1 else np.nan
        ci_delta = float(student_t.ppf(0.975, n - 1) * sem) if n > 1 and np.isfinite(sem) else np.nan
        q1 = float(np.percentile(arr, 25))
        q3 = float(np.percentile(arr, 75))
        return {
            f"{prefix}_window_n": n,
            f"{prefix}_window_mean": mean,
            f"{prefix}_window_std": std,
            f"{prefix}_window_sem": sem,
            f"{prefix}_window_ci95_low": mean - ci_delta if np.isfinite(ci_delta) else np.nan,
            f"{prefix}_window_ci95_high": mean + ci_delta if np.isfinite(ci_delta) else np.nan,
            f"{prefix}_window_median": float(np.median(arr)),
            f"{prefix}_window_q1": q1,
            f"{prefix}_window_q3": q3,
            f"{prefix}_window_iqr": float(q3 - q1),
        }

    @staticmethod
    def downsample(df: pd.DataFrame, max_points: int) -> pd.DataFrame:
        """Downsample the requested operation."""
        if max_points <= 0 or len(df) <= max_points:
            return df
        step = max(1, len(df) // max_points)
        return df.iloc[::step].copy()

    @staticmethod
    def infer_fs(time_s: Sequence[float]) -> float:
        """Infer fs."""
        t = np.asarray(time_s, dtype=float)
        dt = np.nanmedian(np.diff(t))
        if not np.isfinite(dt) or dt <= 0:
            return 250.0
        return float(1.0 / dt)

    @staticmethod
    def infer_bpm_from_name(name: str) -> Optional[float]:
        """Infer bpm from name."""
        match = re.search(r"(?P<bpm>\d+(?:[.,]\d+)?)\s*_?bpm", name.lower())
        if match:
            return float(match.group("bpm").replace(",", "."))
        return None

    @staticmethod
    def detect_r_peaks(time_s: np.ndarray, signal: np.ndarray, bpm: Optional[float]) -> np.ndarray:
        """Detect r peaks."""
        fs = SignalMath.infer_fs(time_s)
        y = SignalMath.normalize(signal)
        if bpm is None or not np.isfinite(bpm) or bpm <= 0:
            distance_s = 0.35
        else:
            distance_s = max(0.25, 0.55 * 60.0 / bpm)
        distance = max(1, int(round(distance_s * fs)))
        prominence = max(0.4, 0.35 * np.nanstd(y))
        height = np.nanpercentile(y, 75)
        peaks, _ = find_peaks(y, distance=distance, prominence=prominence, height=height)
        return peaks.astype(int)


class ECGMeasurement:
    """Represent e c g measurement."""

    def __init__(self, measurement_dir: Path):
        """Initialize the object."""
        self.measurement_dir = measurement_dir
        self.name = measurement_dir.name
        self.stats_path = measurement_dir / "statistics_input_data.csv"
        self.quality_segments_path = measurement_dir / "quality_control_segments.csv"
        self.window_metrics_path = measurement_dir / "window_metrics.csv"
        self.matched_peaks_path = measurement_dir / "matched_peaks.csv"
        self.output_dir = measurement_dir / "oop_report"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._stats: Optional[pd.DataFrame] = None
        self._quality_segments: Optional[pd.DataFrame] = None
        self._window_metrics: Optional[pd.DataFrame] = None

    @property
    def bpm(self) -> Optional[float]:
        """Return bpm."""
        return SignalMath.infer_bpm_from_name(self.name)

    @property
    def stats(self) -> pd.DataFrame:
        """Return stats."""
        if self._stats is None:
            self._stats = pd.read_csv(self.stats_path)
        return self._stats

    @property
    def window_metrics(self) -> pd.DataFrame:
        """Return window metrics."""
        if self._window_metrics is None:
            if self.window_metrics_path.exists():
                self._window_metrics = pd.read_csv(self.window_metrics_path)
            else:
                self._window_metrics = pd.DataFrame()
        return self._window_metrics

    @property
    def quality_segments(self) -> pd.DataFrame:
        """Return quality segments."""
        if self._quality_segments is None:
            if self.quality_segments_path.exists():
                self._quality_segments = pd.read_csv(self.quality_segments_path)
            else:
                self._quality_segments = pd.DataFrame()
        return self._quality_segments

    @property
    def time_col(self) -> str:
        """Return time col."""
        return "stitched_time_s" if "stitched_time_s" in self.stats.columns else "time_s"

    @property
    def fs(self) -> float:
        """Return fs."""
        return SignalMath.infer_fs(self.stats[self.time_col].to_numpy())

    def normalized_pair(self) -> pd.DataFrame:
        """Normalize d pair."""
        cols = [self.time_col, "ad_canonical_uV", "max_canonical_aligned_scaled_uV"]
        if "segment_id" in self.stats.columns:
            cols.append("segment_id")
        df = self.stats[cols].copy()
        df["ad_norm"] = SignalMath.normalize(df["ad_canonical_uV"])
        df["max_norm"] = SignalMath.normalize(df["max_canonical_aligned_scaled_uV"])
        return df


class SyntheticReferenceModel:
    """Represent synthetic reference model."""

    def __init__(self, seed: int = 42):
        """Initialize the object."""
        self.seed = seed

    def _template(self, fs: float, bpm: float) -> Tuple[np.ndarray, np.ndarray]:
        """Return template."""
        rr_s = 60.0 / bpm
        duration_s = max(8.0, 4.0 * rr_s)
        gen = SyntheticECG(
            duration_s=duration_s,
            fs=fs,
            seed=self.seed,
            hr_mean_bpm=bpm,
            hr_std_bpm=0.0,
            measurement_noise_std=0.0,
            baseline_amplitude=0.0,
        )
        out = gen.generate()
        y = SignalMath.normalize(out["ecg"])
        distance = max(1, int(round(0.55 * rr_s * fs)))
        peaks, _ = find_peaks(y, distance=distance, prominence=0.4)
        r_idx = int(peaks[len(peaks) // 2]) if len(peaks) else int(np.nanargmax(y))
        pre = int(round(0.40 * rr_s * fs))
        post = int(round(0.60 * rr_s * fs))
        lo = max(0, r_idx - pre)
        hi = min(len(y), r_idx + post)
        rel_t = (np.arange(lo, hi) - r_idx) / fs
        return rel_t, y[lo:hi]

    def locked_to_peaks(self, time_s: np.ndarray, measured: np.ndarray, bpm: Optional[float], fs: float) -> np.ndarray:
        """Return locked to peaks."""
        if bpm is None or bpm <= 0:
            return np.full(len(time_s), np.nan)
        peaks = SignalMath.detect_r_peaks(time_s, measured, bpm)
        if len(peaks) == 0:
            return np.full(len(time_s), np.nan)
        rel_t, beat = self._template(fs, bpm)
        reference = np.full(len(time_s), np.nan)
        weights = np.zeros(len(time_s))
        for peak_idx in peaks:
            placed = np.interp(time_s, time_s[peak_idx] + rel_t, beat, left=np.nan, right=np.nan)
            mask = np.isfinite(placed)
            reference[mask] = np.nan_to_num(reference[mask], nan=0.0) + placed[mask]
            weights[mask] += 1.0
        mask = weights > 0
        reference[mask] /= weights[mask]
        return SignalMath.normalize(reference)


class RawSignalCharacterization:
    """Represent raw signal characterization."""

    def __init__(self, config: ReportConfig):
        """Initialize the object."""
        self.config = config

    def run(self, measurement: ECGMeasurement) -> pd.DataFrame:
        """Run the requested operation."""
        df = measurement.stats
        rows = []
        for label, col in [("AD", "ad_raw_uV"), ("MAX", "max_raw_uV")]:
            y = df[col].to_numpy(dtype=float)
            win = max(3, int(round(self.config.drift_window_s * measurement.fs)))
            drift = pd.Series(y).rolling(win, center=True, min_periods=1).median().to_numpy()
            noise = y - drift
            rows.append(
                {
                    "signal": label,
                    "samples": int(np.sum(np.isfinite(y))),
                    "mean_uV": float(np.nanmean(y)),
                    "median_uV": float(np.nanmedian(y)),
                    "std_uV": float(np.nanstd(y)),
                    "min_uV": float(np.nanmin(y)),
                    "max_uV": float(np.nanmax(y)),
                    "ptp_uV": float(np.nanmax(y) - np.nanmin(y)),
                    "drift_proxy_ptp_uV": float(np.nanpercentile(drift, 95) - np.nanpercentile(drift, 5)),
                    "noise_proxy_rms_uV": float(np.sqrt(np.nanmean(noise**2))),
                }
            )

        lag_ms = np.nan
        if not measurement.window_metrics.empty and "lag_ms_local" in measurement.window_metrics:
            lag_ms = float(np.nanmedian(measurement.window_metrics["lag_ms_local"]))
        rows.append({"signal": "AD_vs_MAX", "median_delay_ms": lag_ms})

        out = pd.DataFrame(rows)
        out.to_csv(measurement.output_dir / "4_1_raw_characteristics.csv", index=False)
        self._plot(measurement)
        return out

    def _plot(self, measurement: ECGMeasurement) -> None:
        """Return plot."""
        x = "time_s" if "time_s" in measurement.stats.columns else measurement.time_col
        df = measurement.stats[
            [x, "ad_raw_uV", "max_raw_uV", "ad_canonical_uV", "max_canonical_aligned_local_uV", "local_lag_ms"]
        ].copy()
        df["ad_plot_norm"] = SignalMath.normalize(df["ad_canonical_uV"])
        df["max_plot_norm"] = SignalMath.normalize(df["max_canonical_aligned_local_uV"])
        plot_df = SignalMath.downsample(df, self.config.max_plot_points)

        fig = go.Figure()
        fig.add_trace(
            go.Scattergl(
                x=plot_df[x],
                y=plot_df["ad_plot_norm"],
                customdata=plot_df[["ad_raw_uV", "ad_canonical_uV"]].to_numpy(),
                mode="lines",
                name="AD norm",
                hovertemplate=(
                    "time=%{x:.3f}s<br>z=%{y:.3f}<br>"
                    "raw=%{customdata[0]:.3f} uV<br>canonical=%{customdata[1]:.3f} uV<extra>AD</extra>"
                ),
            )
        )
        fig.add_trace(
            go.Scattergl(
                x=plot_df[x],
                y=plot_df["max_plot_norm"],
                customdata=plot_df[["max_raw_uV", "max_canonical_aligned_local_uV", "local_lag_ms"]].to_numpy(),
                mode="lines",
                name="MAX aligned norm",
                hovertemplate=(
                    "time=%{x:.3f}s<br>z=%{y:.3f}<br>"
                    "raw=%{customdata[0]:.3f} uV<br>"
                    "aligned=%{customdata[1]:.3f} uV<br>lag=%{customdata[2]:.3f} ms<extra>MAX</extra>"
                ),
            )
        )
        fig.update_layout(
            title=f"4.1 Normalized polarity-corrected aligned signal characteristics: {measurement.name}",
            xaxis_title="Original time [s]",
            yaxis_title="Amplitude [z-score]",
            template="plotly_white",
            height=650,
        )
        fig.write_html(measurement.output_dir / "4_1_raw_characteristics.html", include_plotlyjs=True)


class NormalizationSynchronizationResults:
    """Represent normalization synchronization results."""

    METRIC_COLUMNS = ("pearson_r", "mae", "rmse", "nrmse")

    def __init__(self, config: ReportConfig):
        """Initialize the object."""
        self.config = config

    def run(self, measurement: ECGMeasurement) -> pd.DataFrame:
        """Run the requested operation."""
        df = measurement.normalized_pair()
        metrics = SignalMath.metrics(df["ad_norm"], df["max_norm"])
        window_metrics = self._window_metrics(measurement, df)
        window_metrics.to_csv(measurement.output_dir / "4_2_normalized_sync_metrics_by_window.csv", index=False)

        row = {
            "comparison": "AD_norm_vs_MAX_norm",
            "pearson_r": metrics.pearson_r,
            "mae": metrics.mae,
            "rmse": metrics.rmse,
            "nrmse": metrics.nrmse,
            "window_count": int(len(window_metrics)),
            "error_basis": "valid_10s_segments_iqr_std_sem_ci95",
        }
        for metric_name in self.METRIC_COLUMNS:
            values = window_metrics[metric_name] if metric_name in window_metrics else []
            row.update(SignalMath.distribution_summary(metric_name, values))

        out = pd.DataFrame(
            [
                row
            ]
        )
        out.to_csv(measurement.output_dir / "4_2_normalized_sync_metrics.csv", index=False)
        self._overlay_plot(measurement, df)
        self._window_boxplot(measurement, window_metrics, metrics)
        self._mean_beat(measurement, df)
        return out

    @staticmethod
    def _valid_segment_mask(series: pd.Series) -> pd.Series:
        """Return valid segment mask."""
        if pd.api.types.is_bool_dtype(series):
            return series
        return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "tak"})

    def _window_metrics(self, measurement: ECGMeasurement, df: pd.DataFrame) -> pd.DataFrame:
        """Return window metrics."""
        if "segment_id" not in df.columns:
            return pd.DataFrame(columns=["segment_id", "start_s", "end_s", "samples", *self.METRIC_COLUMNS])

        work = df.copy()
        qc = measurement.quality_segments
        if not qc.empty and {"segment_id", "valid_final"}.issubset(qc.columns):
            valid_ids = set(qc.loc[self._valid_segment_mask(qc["valid_final"]), "segment_id"].astype(int))
            work = work[work["segment_id"].astype(int).isin(valid_ids)]

        rows = []
        time_col = measurement.time_col
        for segment_id, group in work.groupby("segment_id", sort=True):
            metrics = SignalMath.metrics(group["ad_norm"], group["max_norm"])
            rows.append(
                {
                    "segment_id": int(segment_id),
                    "start_s": float(np.nanmin(group[time_col])),
                    "end_s": float(np.nanmax(group[time_col])),
                    "samples": int(np.isfinite(group["ad_norm"]).sum()),
                    "pearson_r": metrics.pearson_r,
                    "mae": metrics.mae,
                    "rmse": metrics.rmse,
                    "nrmse": metrics.nrmse,
                }
            )
        return pd.DataFrame(rows)

    def _overlay_plot(self, measurement: ECGMeasurement, df: pd.DataFrame) -> None:
        """Return overlay plot."""
        plot_df = SignalMath.downsample(df, self.config.max_plot_points)
        x = measurement.time_col
        fig = go.Figure()
        fig.add_trace(go.Scattergl(x=plot_df[x], y=plot_df["ad_norm"], mode="lines", name="AD norm"))
        fig.add_trace(go.Scattergl(x=plot_df[x], y=plot_df["max_norm"], mode="lines", name="MAX norm"))
        fig.update_layout(
            title=f"4.2 Normalized synchronized overlay: {measurement.name}",
            xaxis_title="Stitched time [s]",
            yaxis_title="Amplitude [z-score]",
            template="plotly_white",
            height=650,
        )
        fig.write_html(measurement.output_dir / "4_2_normalized_overlay.html", include_plotlyjs=True)

    def _window_boxplot(
        self,
        measurement: ECGMeasurement,
        window_metrics: pd.DataFrame,
        full_metrics: SignalMetrics,
    ) -> None:
        """Return window boxplot."""
        if window_metrics.empty:
            return

        labels = {
            "pearson_r": "Pearson r",
            "mae": "MAE",
            "rmse": "RMSE",
            "nrmse": "NRMSE",
        }
        full_values = {
            "pearson_r": full_metrics.pearson_r,
            "mae": full_metrics.mae,
            "rmse": full_metrics.rmse,
            "nrmse": full_metrics.nrmse,
        }
        fig = make_subplots(rows=1, cols=4, subplot_titles=[labels[m] for m in self.METRIC_COLUMNS])
        for col_idx, metric_name in enumerate(self.METRIC_COLUMNS, start=1):
            values = window_metrics[metric_name].dropna()
            fig.add_trace(
                go.Box(
                    y=values,
                    name="segmenty 10 s",
                    boxpoints=False,
                    marker_color="#4C78A8",
                    showlegend=col_idx == 1,
                ),
                row=1,
                col=col_idx,
            )
            if np.isfinite(full_values[metric_name]):
                fig.add_trace(
                    go.Scatter(
                        x=["segmenty 10 s"],
                        y=[full_values[metric_name]],
                        mode="markers",
                        name="cały sygnał",
                        marker=dict(symbol="diamond", size=11, color="#E45756", line=dict(width=1, color="#7A1F1F")),
                        showlegend=col_idx == 1,
                    ),
                    row=1,
                    col=col_idx,
                )

        fig.update_layout(
            title=f"4.2 Normalized sync metrics with segment variability: {measurement.name}",
            template="plotly_white",
            height=600,
            margin=dict(l=70, r=30, t=90, b=80),
        )
        fig.write_html(measurement.output_dir / "4_2_normalized_sync_metrics_boxplot.html", include_plotlyjs=True)

    def _mean_beat(self, measurement: ECGMeasurement, df: pd.DataFrame) -> None:
        """Return mean beat."""
        x = df[measurement.time_col].to_numpy(dtype=float)
        peaks = SignalMath.detect_r_peaks(x, df["ad_norm"].to_numpy(), measurement.bpm)
        if len(peaks) < 3:
            return
        rr_s = 60.0 / measurement.bpm if measurement.bpm else 1.0
        pre = int(round(0.35 * rr_s * measurement.fs))
        post = int(round(0.55 * rr_s * measurement.fs))
        beats = {"ad": [], "max": []}
        for peak in peaks:
            if peak - pre < 0 or peak + post >= len(df):
                continue
            beats["ad"].append(df["ad_norm"].to_numpy()[peak - pre : peak + post])
            beats["max"].append(df["max_norm"].to_numpy()[peak - pre : peak + post])
        if len(beats["ad"]) < 3:
            return
        rel_t = (np.arange(pre + post) - pre) / measurement.fs
        mean_ad = np.nanmean(np.vstack(beats["ad"]), axis=0)
        mean_max = np.nanmean(np.vstack(beats["max"]), axis=0)
        pd.DataFrame({"relative_time_s": rel_t, "mean_ad_norm": mean_ad, "mean_max_norm": mean_max}).to_csv(
            measurement.output_dir / "4_2_mean_beat.csv",
            index=False,
        )
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rel_t, y=mean_ad, mode="lines", name="AD mean beat"))
        fig.add_trace(go.Scatter(x=rel_t, y=mean_max, mode="lines", name="MAX mean beat"))
        fig.update_layout(
            title=f"4.2 Mean beat: {measurement.name}",
            xaxis_title="Time relative to R [s]",
            yaxis_title="Amplitude [z-score]",
            template="plotly_white",
            height=650,
        )
        fig.write_html(measurement.output_dir / "4_2_mean_beat.html", include_plotlyjs=True)


class SyntheticComparison:
    """Represent synthetic comparison."""

    def __init__(self, config: ReportConfig):
        """Initialize the object."""
        self.config = config
        self.reference_model = SyntheticReferenceModel(seed=config.synthetic_seed)

    def run(self, measurement: ECGMeasurement) -> pd.DataFrame:
        """Run the requested operation."""
        df = measurement.normalized_pair()
        x = df[measurement.time_col].to_numpy(dtype=float)
        synthetic = self.reference_model.locked_to_peaks(
            x,
            df["ad_norm"].to_numpy(dtype=float),
            measurement.bpm,
            measurement.fs,
        )
        df["synthetic_norm"] = synthetic
        rows = []
        for label, col in [("AD", "ad_norm"), ("MAX", "max_norm")]:
            metrics = SignalMath.metrics(df["synthetic_norm"], df[col])
            rows.append(
                {
                    "signal": label,
                    "reference": "SyntheticECG_locked_to_AD_R_peaks",
                    "pearson_r": metrics.pearson_r,
                    "mae": metrics.mae,
                    "rmse": metrics.rmse,
                    "nrmse": metrics.nrmse,
                    "peak_amplitude_error_z": self._peak_error(df["synthetic_norm"], df[col]),
                }
            )
        out = pd.DataFrame(rows)
        out.to_csv(measurement.output_dir / "4_3_synthetic_morphology_errors.csv", index=False)
        self._plot(measurement, df)
        return out

    @staticmethod
    def _peak_error(reference: Sequence[float], compared: Sequence[float]) -> float:
        """Return peak error."""
        ref = np.asarray(reference, dtype=float)
        cmp = np.asarray(compared, dtype=float)
        if not np.any(np.isfinite(ref)) or not np.any(np.isfinite(cmp)):
            return np.nan
        return float(np.nanmax(cmp) - np.nanmax(ref))

    def _plot(self, measurement: ECGMeasurement, df: pd.DataFrame) -> None:
        """Return plot."""
        plot_df = SignalMath.downsample(df, self.config.max_plot_points)
        x = measurement.time_col
        fig = go.Figure()
        fig.add_trace(go.Scattergl(x=plot_df[x], y=plot_df["synthetic_norm"], mode="lines", name="Synthetic reference"))
        fig.add_trace(go.Scattergl(x=plot_df[x], y=plot_df["ad_norm"], mode="lines", name="AD norm"))
        fig.add_trace(go.Scattergl(x=plot_df[x], y=plot_df["max_norm"], mode="lines", name="MAX norm"))
        fig.update_layout(
            title=f"4.3 Synthetic reference comparison: {measurement.name}",
            xaxis_title="Stitched time [s]",
            yaxis_title="Amplitude [z-score]",
            template="plotly_white",
            height=650,
        )
        fig.write_html(measurement.output_dir / "4_3_synthetic_overlay.html", include_plotlyjs=True)


class FrequencyAnalysis:
    """Represent frequency analysis."""

    BANDS: Dict[str, Tuple[float, float]] = {
        "drift_0_0.5Hz": (0.0, 0.5),
        "ecg_0.5_5Hz": (0.5, 5.0),
        "qrs_5_15Hz": (5.0, 15.0),
        "noise_15_40Hz": (15.0, 40.0),
    }

    def __init__(self, config: ReportConfig):
        """Initialize the object."""
        self.config = config

    def run(self, measurement: ECGMeasurement) -> pd.DataFrame:
        """Run the requested operation."""
        df = measurement.normalized_pair()
        rows = []
        psd_data = {}
        for label, col in [("AD", "ad_norm"), ("MAX", "max_norm")]:
            y = df[col].to_numpy(dtype=float)
            y = y[np.isfinite(y)]
            if len(y) < 8:
                continue
            f, pxx = welch(y, fs=measurement.fs, nperseg=min(4096, len(y)))
            psd_data[label] = (f, pxx)
            for band, (lo, hi) in self.BANDS.items():
                rows.append({"signal": label, "band": band, "power": self._bandpower(f, pxx, lo, hi)})
        out = pd.DataFrame(rows)
        out.to_csv(measurement.output_dir / "4_4_frequency_bandpower.csv", index=False)
        self._plot(measurement, psd_data)
        return out

    @staticmethod
    def _bandpower(f: np.ndarray, pxx: np.ndarray, lo: float, hi: float) -> float:
        """Return bandpower."""
        mask = (f >= lo) & (f < hi)
        if not np.any(mask):
            return np.nan
        return float(np.trapezoid(pxx[mask], f[mask]))

    def _plot(self, measurement: ECGMeasurement, psd_data: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> None:
        """Return plot."""
        fig = go.Figure()
        for label, (f, pxx) in psd_data.items():
            mask = f <= self.config.psd_max_hz
            fig.add_trace(go.Scatter(x=f[mask], y=pxx[mask], mode="lines", name=label))
        fig.update_layout(
            title=f"4.4 PSD comparison: {measurement.name}",
            xaxis_title="Frequency [Hz]",
            yaxis_title="PSD",
            yaxis_type="log",
            template="plotly_white",
            height=650,
        )
        fig.write_html(measurement.output_dir / "4_4_psd.html", include_plotlyjs=True)


class ECGReportGenerator:
    """Represent e c g report generator."""

    def __init__(self, config: ReportConfig):
        """Initialize the object."""
        self.config = config
        self.sections = [
            RawSignalCharacterization(config),
            NormalizationSynchronizationResults(config),
            SyntheticComparison(config),
            FrequencyAnalysis(config),
        ]

    def discover_measurements(self) -> List[ECGMeasurement]:
        """Return discover measurements."""
        measurements = []
        for stats_path in sorted(self.config.results_dir.glob("*/statistics_input_data.csv")):
            measurements.append(ECGMeasurement(stats_path.parent))
        return measurements

    def run(self) -> pd.DataFrame:
        """Run the requested operation."""
        summary_rows = []
        for measurement in self.discover_measurements():
            print(f"[INFO] OOP report: {measurement.name}")
            for section in self.sections:
                section.run(measurement)
            summary_rows.append(
                {
                    "measurement": measurement.name,
                    "bpm": measurement.bpm,
                    "report_dir": str(measurement.output_dir),
                }
            )
        summary = pd.DataFrame(summary_rows)
        summary.to_csv(self.config.results_dir / "oop_report_index.csv", index=False)
        return summary


def parse_args() -> argparse.Namespace:
    """Parse args."""
    parser = argparse.ArgumentParser(description="Object-oriented ECG report generator for sections 4.1-4.4.")
    parser.add_argument("--results-dir", default="analysis_results", help="Pipeline results directory.")
    parser.add_argument("--max-plot-points", type=int, default=60000, help="Maximum points per interactive plot.")
    return parser.parse_args()


def main() -> None:
    """Run the requested operation."""
    args = parse_args()
    config = ReportConfig(results_dir=Path(args.results_dir), max_plot_points=args.max_plot_points)
    ECGReportGenerator(config).run()


if __name__ == "__main__":
    main()
