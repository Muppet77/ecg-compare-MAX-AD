#!/usr/bin/env python3
"""Run the ECG acquisition comparison pipeline.

Pipeline do porównania dwóch torów akwizycji EKG (AD8232 vs MAX30003)
bez sygnału referencyjnego. Skrypt:
- wczytuje wszystkie pliki CSV z folderu Pomiary_org,
- resampluje sygnały do równomiernej siatki czasowej,
- wykonuje segmentową kontrolę jakości,
- oblicza metryki zgodności czasowej, amplitudowej i beat-to-beat,
- zapisuje wyniki tabelaryczne i wykresy do katalogu analysis_results.

Założenia domyślne (na podstawie próbki użytkownika):
- kolumna czasu: ms
- kanał AD8232: ad_uV
- kanał MAX30003: max_uV
- jednostka amplitudy: mikrovolty
"""
from __future__ import annotations

import argparse
import json
import math
import warnings
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, welch
from scipy.stats import pearsonr

warnings.filterwarnings("ignore", category=RuntimeWarning)


# =========================
# Konfiguracja
# =========================
@dataclass
class Config:
    """Represent config."""

    input_dir: str = "Pomiary_org"
    output_dir: str = "analysis_results"
    qc_segment_sec: float = 10.0
    hr_window_sec: float = 60.0
    overlay_window_s: float = 20.0
    beat_pre_s: float = 0.250
    beat_post_s: float = 0.450
    max_lag_s: float = 0.50
    beat_match_tolerance_ms: float = 80.0
    qrs_refine_window_ms: float = 80.0
    gap_factor_threshold: float = 3.0
    min_valid_windows_for_analysis: int = 3
    bandpass_low_hz: float = 0.5
    bandpass_high_hz: float = 40.0
    baseline_hz: float = 0.5
    qrs_low_hz: float = 5.0
    qrs_high_hz: float = 18.0
    moving_average_s: float = 0.150
    min_peak_distance_s: float = 0.35
    flatline_window_ms: float = 250.0
    rms_percentile: float = 10.0
    ptp_percentile: float = 10.0
    beatcount_tolerance_fraction: float = 0.50
    rr_outlier_factor: float = 1.5
    min_valid_run_beats: int = 3
    make_plots: bool = True
    dpi: int = 150
    trim_start_s_by_file: Dict[str, float] = field(
        default_factory=lambda: {
            "80_bpm_kontrolny_pelny.csv": 15.0,
        }
    )


# =========================
# Narzędzia ogólne
# =========================
def robust_zscore(x: np.ndarray) -> np.ndarray:
    """Return robust zscore."""
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    if mad < 1e-12:
        sd = np.nanstd(x)
        if sd < 1e-12:
            return np.zeros_like(x)
        return (x - np.nanmean(x)) / sd
    return 0.67448975 * (x - med) / mad


def safe_median(x: Sequence[float]) -> float:
    """Return safe median."""
    arr = np.asarray(x, dtype=float)
    return float(np.nanmedian(arr)) if arr.size else float("nan")


def safe_mean(x: Sequence[float]) -> float:
    """Return safe mean."""
    arr = np.asarray(x, dtype=float)
    return float(np.nanmean(arr)) if arr.size else float("nan")


def safe_std(x: Sequence[float], ddof: int = 1) -> float:
    """Return safe std."""
    arr = np.asarray(x, dtype=float)
    if arr.size < max(2, ddof + 1):
        return float("nan")
    return float(np.nanstd(arr, ddof=ddof))


def iqr(x: Sequence[float]) -> float:
    """Return iqr."""
    arr = np.asarray(x, dtype=float)
    if arr.size == 0:
        return float("nan")
    q75, q25 = np.nanpercentile(arr, [75, 25])
    return float(q75 - q25)


def limits_of_agreement(x: Sequence[float]) -> Tuple[float, float, float]:
    """Return limits of agreement."""
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        return float("nan"), float("nan"), float("nan")
    bias = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    return bias, bias - 1.96 * sd, bias + 1.96 * sd


def ensure_dir(path: Path) -> None:
    """Ensure dir."""
    path.mkdir(parents=True, exist_ok=True)


def butter_filter(
    x: np.ndarray,
    fs: float,
    low: Optional[float] = None,
    high: Optional[float] = None,
    order: int = 2,
) -> np.ndarray:
    """Return butter filter."""
    x = np.asarray(x, dtype=float)
    nyq = 0.5 * fs
    if low is None and high is None:
        return x.copy()
    if high is not None:
        high = min(high, nyq * 0.95)
    if low is not None and low <= 0:
        low = None
    if high is not None and high <= 0:
        high = None
    if low is not None and high is not None:
        if low >= high:
            low = None
        else:
            b, a = butter(order, [low / nyq, high / nyq], btype="band")
            return filtfilt(b, a, x, padlen=min(3 * max(len(a), len(b)), len(x) - 1))
    if low is not None and high is None:
        b, a = butter(order, low / nyq, btype="high")
        return filtfilt(b, a, x, padlen=min(3 * max(len(a), len(b)), len(x) - 1))
    if high is not None and low is None:
        b, a = butter(order, high / nyq, btype="low")
        return filtfilt(b, a, x, padlen=min(3 * max(len(a), len(b)), len(x) - 1))
    return x.copy()

def filter_signal_blocks(signal: np.ndarray, block_ids: np.ndarray, fs: float, low: float=None, high: float=None, order: int=2) -> np.ndarray:
    """Filter signal blocks."""
    out = np.full_like(signal, np.nan)
    for b_id in np.unique(block_ids):
        if b_id == -1: continue
        mask = block_ids == b_id
        sig_b = signal[mask]
        if np.sum(~np.isnan(sig_b)) > max(20, 3 * order):
            med = np.nanmedian(sig_b)
            sig_b_filled = np.nan_to_num(sig_b, nan=med) - med
            out[mask] = butter_filter(sig_b_filled, fs, low, high, order)
    return out

def shift_signal_integer(x: np.ndarray, lag_samples: int) -> np.ndarray:
    """Return shift signal integer."""
    x = np.asarray(x, dtype=float)
    y = np.full_like(x, np.nan)
    if lag_samples == 0:
        return x.copy()
    if lag_samples > 0:
        y[:-lag_samples] = x[lag_samples:]
    else:
        y[-lag_samples:] = x[:lag_samples]
    return y

def crosscorr_lag(x: np.ndarray, y: np.ndarray, max_lag_samples: int) -> Tuple[int, float]:
    """Return crosscorr lag."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size < 3 or y.size < 3:
        return 0, float("nan")
    x = robust_zscore(x)
    y = robust_zscore(y)
    c = np.correlate(x, y, mode="full")
    lags = np.arange(-len(y) + 1, len(x))
    keep = np.abs(lags) <= max_lag_samples
    if not np.any(keep):
        return 0, float("nan")
    c = c[keep]
    lags = lags[keep]
    idx = int(np.argmax(c))
    best_lag = int(lags[idx])
    peak_corr = float(c[idx] / max(len(x), 1))
    return best_lag, peak_corr


def concordance_correlation_coefficient(x: np.ndarray, y: np.ndarray) -> float:
    """Return concordance correlation coefficient."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size < 3:
        return float("nan")
    mx, my = np.mean(x), np.mean(y)
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    if vx < 1e-15 and vy < 1e-15:
        return 1.0
    cov = np.cov(x, y, ddof=1)[0, 1]
    denom = vx + vy + (mx - my) ** 2
    if abs(denom) < 1e-15:
        return float("nan")
    return float((2 * cov) / denom)


def linear_regression_stats(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
    """Return linear regression stats."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size < 3:
        return float("nan"), float("nan"), float("nan")
    coeff = np.polyfit(x, y, 1)
    a, b = float(coeff[0]), float(coeff[1])
    yhat = a * x + b
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return a, b, r2


def normalized_rmse(x: np.ndarray, y: np.ndarray, mode: str = "range") -> float:
    """Normalize d rmse."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size < 3:
        return float("nan")
    rmse = float(np.sqrt(np.mean((x - y) ** 2)))
    if mode == "range":
        scale = float(np.nanmax(x) - np.nanmin(x))
    else:
        scale = float(np.sqrt(np.mean(x ** 2)))
    if scale < 1e-12:
        return float("nan")
    return rmse / scale

def check_flatline_s(seg: np.ndarray, fs: float, window_ms: float) -> float:
    """Return check flatline s."""
    win = max(2, int(round(window_ms / 1000.0 * fs)))
    if len(seg) < win: return 0.0
    r_std = pd.Series(seg).rolling(win).std().to_numpy()
    valid = r_std[~np.isnan(r_std)]
    if valid.size == 0: return 0.0
    thr = 0.05 * np.nanstd(seg) if np.nanstd(seg) > 1e-6 else 1e-3
    flat_mask = valid < thr
    max_run = 0
    run = 0
    for val in flat_mask:
        if val:
            run += 1
            max_run = max(max_run, run)
        else:
            run = 0
    return max_run / fs

def bandpower(f: np.ndarray, pxx: np.ndarray, f_lo: float, f_hi: float) -> float:
    """Return bandpower."""
    if f_hi <= f_lo:
        return float("nan")
    mask = (f >= f_lo) & (f < f_hi)
    if not np.any(mask):
        return float("nan")
    return float(np.trapezoid(pxx[mask], f[mask]))


# =========================
# Nowe QC (Dropout, Flatline)
# =========================
def get_run_bounds(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Return get run bounds."""
    if not np.any(mask):
        return []
    padded = np.pad(mask, (1, 1), mode="constant", constant_values=False)
    diff = np.diff(padded.astype(int))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    return list(zip(starts, ends))

def keep_long_runs(mask: np.ndarray, min_len: int) -> np.ndarray:
    """Return keep long runs."""
    out = np.zeros_like(mask)
    for s, e in get_run_bounds(mask):
        if (e - s) >= min_len:
            out[s:e] = True
    return out

def pad_mask(mask: np.ndarray, pad_len: int) -> np.ndarray:
    """Return pad mask."""
    out = np.copy(mask)
    for s, e in get_run_bounds(mask):
        out[max(0, s - pad_len): min(len(mask), e + pad_len)] = True
    return out

def detect_artifacts(sig: np.ndarray, fs: float, prefix: str) -> Tuple[np.ndarray, List[dict]]:
    """Detect artifacts."""
    gap_mask = np.isnan(sig)

    win_rms = max(1, int(round(fs * 1.0)))
    sq = pd.Series(sig**2)
    r_rms = np.sqrt(sq.rolling(win_rms, center=True, min_periods=1).mean()).to_numpy()
    med_rms = np.nanmedian(r_rms)
    if np.isnan(med_rms) or med_rms == 0:
        dropout_mask = np.zeros_like(gap_mask)
    else:
        dropout_mask = (r_rms < 0.25 * med_rms) & ~gap_mask
        dropout_mask = keep_long_runs(dropout_mask, win_rms)

    win_std = max(1, int(round(fs * 0.5)))
    r_std = pd.Series(sig).rolling(win_std, center=True, min_periods=1).std().to_numpy()
    med_std = np.nanmedian(r_std)
    if np.isnan(med_std) or med_std == 0:
        flatline_mask = np.zeros_like(gap_mask)
    else:
        flatline_mask = (r_std < 0.10 * med_std) & ~gap_mask
        flatline_mask = keep_long_runs(flatline_mask, max(1, int(round(fs * 1.0))))

    pad_len = max(1, int(round(fs * 0.5)))
    events = []
    for s, e in get_run_bounds(gap_mask):
        events.append({"channel": prefix, "type": "gap", "start_idx": int(s), "end_idx": int(e), "start_s": float(s/fs), "end_s": float(e/fs)})
    for s, e in get_run_bounds(dropout_mask):
        events.append({"channel": prefix, "type": "rms_drop", "start_idx": int(s), "end_idx": int(e), "start_s": float(s/fs), "end_s": float(e/fs)})
    for s, e in get_run_bounds(flatline_mask):
        events.append({"channel": prefix, "type": "flatline", "start_idx": int(s), "end_idx": int(e), "start_s": float(s/fs), "end_s": float(e/fs)})

    combined_mask = gap_mask | dropout_mask | flatline_mask
    padded_mask = pad_mask(combined_mask, pad_len)
    return padded_mask, events

# =========================
# Wczytywanie danych
# =========================
def read_csv_flexible(path: Path) -> pd.DataFrame:
    """Read csv flexible."""
    for sep in [",", ";", "\t"]:
        try:
            df = pd.read_csv(path, sep=sep)
            if df.shape[1] >= 3:
                return df
        except Exception:
            pass
    return pd.read_csv(path)


def infer_columns(df: pd.DataFrame) -> Tuple[str, str, str]:
    """Infer columns."""
    cols = {c.lower(): c for c in df.columns}

    def find_col(candidates: List[str]) -> Optional[str]:
        """Find col."""
        for cand in candidates:
            for lc, orig in cols.items():
                if cand in lc:
                    return orig
        return None

    time_col = find_col(["ms", "time", "timestamp"])
    ad_col = find_col(["ad_uv", "ad", "ad8232"])
    max_col = find_col(["max_uv", "max", "max30003"])

    if time_col is None or ad_col is None or max_col is None:
        raise ValueError(
            f"Nie udało się rozpoznać kolumn w pliku. Dostępne kolumny: {list(df.columns)}"
        )
    return time_col, ad_col, max_col

def prepare_uniform_signals_with_gaps(df: pd.DataFrame, time_col: str, ad_col: str, max_col: str, cfg: Config) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Return prepare uniform signals with gaps."""
    data = df[[time_col, ad_col, max_col]].copy()
    data = data.dropna()
    data = data.sort_values(time_col)
    data = data.drop_duplicates(subset=time_col)

    t_raw = data[time_col].astype(float).to_numpy()
    ad_raw = data[ad_col].astype(float).to_numpy()
    max_raw = data[max_col].astype(float).to_numpy()

    if np.nanmax(t_raw) > 1e6:
        t_s = t_raw / 1000.0
    else:
        t_s = t_raw / 1000.0 

    dts = np.diff(t_s)
    valid_dts = dts[dts > 0]
    if valid_dts.size == 0:
        raise ValueError("Nie udało się wyznaczyć kroku czasowego.")
    dt = float(np.median(valid_dts))
    fs = 1.0 / dt

    gap_thr = cfg.gap_factor_threshold * dt
    gap_indices = np.where(dts > gap_thr)[0]

    t_start, t_end = t_s[0], t_s[-1]
    t_uniform = np.arange(t_start, t_end + 0.5 * dt, dt)
    n = len(t_uniform)
    
    ad_uniform = np.full(n, np.nan)
    max_uniform = np.full(n, np.nan)
    block_ids = np.full(n, -1, dtype=int)

    start_idx = 0
    block_id = 0
    for g_idx in gap_indices:
        end_idx = g_idx + 1
        t_b = t_s[start_idx:end_idx]
        u_start = int(round((t_b[0] - t_start) / dt))
        u_end = int(round((t_b[-1] - t_start) / dt)) + 1
        ad_uniform[u_start:u_end] = np.interp(t_uniform[u_start:u_end], t_b, ad_raw[start_idx:end_idx])
        max_uniform[u_start:u_end] = np.interp(t_uniform[u_start:u_end], t_b, max_raw[start_idx:end_idx])
        block_ids[u_start:u_end] = block_id
        start_idx = end_idx
        block_id += 1

    t_b = t_s[start_idx:]
    u_start = int(round((t_b[0] - t_start) / dt))
    u_end = min(n, int(round((t_b[-1] - t_start) / dt)) + 1)
    ad_uniform[u_start:u_end] = np.interp(t_uniform[u_start:u_end], t_b, ad_raw[start_idx:])
    max_uniform[u_start:u_end] = np.interp(t_uniform[u_start:u_end], t_b, max_raw[start_idx:])
    block_ids[u_start:u_end] = block_id

    return t_uniform, ad_uniform, max_uniform, block_ids, fs


def trim_initial_seconds(
    t: np.ndarray,
    ad: np.ndarray,
    max_sig: np.ndarray,
    block_ids: np.ndarray,
    trim_start_s: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Trim initial seconds."""
    if trim_start_s <= 0:
        return t, ad, max_sig, block_ids

    keep = t >= (t[0] + trim_start_s)
    if not np.any(keep):
        raise ValueError(f"Trim start {trim_start_s:.3f}s usuwa cały sygnał.")

    t_trim = t[keep].copy()
    t_trim -= t_trim[0]
    return t_trim, ad[keep], max_sig[keep], block_ids[keep]


def get_trim_start_s(path: Path, cfg: Config) -> float:
    """Return get trim start s."""
    return float(
        cfg.trim_start_s_by_file.get(
            path.name,
            cfg.trim_start_s_by_file.get(path.stem, 0.0),
        )
    )


# =========================
# Detekcja R-peaków
# =========================
def detect_r_events(signal_uv: np.ndarray, block_ids: np.ndarray, fs: float, cfg: Config) -> Tuple[np.ndarray, int]:
    """Detect r events."""
    x = np.asarray(signal_uv, dtype=float)
    x_centered = np.full_like(x, np.nan)
    for b_id in np.unique(block_ids):
        if b_id != -1:
            m = block_ids == b_id
            x_centered[m] = x[m] - np.nanmedian(x[m])
            
    x_qrs = filter_signal_blocks(x_centered, block_ids, fs, low=cfg.qrs_low_hz, high=cfg.qrs_high_hz, order=2)
    x_qrs[np.isnan(x_qrs)] = 0.0
    dx = np.diff(x_qrs, prepend=x_qrs[0])
    sq = dx ** 2
    win = max(1, int(round(cfg.moving_average_s * fs)))
    mwa = np.convolve(sq, np.ones(win) / win, mode="same")

    thr = np.median(mwa) + 0.7 * np.std(mwa)
    prominence = max(1e-12, 0.2 * np.std(mwa))
    min_distance = max(1, int(round(cfg.min_peak_distance_s * fs)))
    peaks, _ = find_peaks(mwa, height=thr, prominence=prominence, distance=min_distance)
    
    valid_peaks = [p for p in peaks if block_ids[p] != -1]
    if not valid_peaks:
        return np.array([], dtype=int), 1
        
    refined = np.array(sorted(set(valid_peaks)), dtype=int)
    polarity = 1
    if refined.size:
        med_amp = float(np.nanmedian(x_centered[refined]))
        polarity = -1 if med_amp < 0 else 1
    return refined, polarity

def refine_fiducial_points(signal_uv: np.ndarray, peaks: np.ndarray, block_ids: np.ndarray, fs: float, cfg: Config):
    """Return refine fiducial points."""
    win = int(round(cfg.qrs_refine_window_ms / 1000.0 * fs))
    refined = []
    amps_abs = []
    amps_signed = []
    for p in peaks:
        lo = max(0, p - win)
        hi = min(len(signal_uv), p + win + 1)
        segment = signal_uv[lo:hi]
        if block_ids[p] == -1 or np.all(np.isnan(segment)):
            continue
        idx = np.nanargmax(np.abs(segment))
        f_point = lo + idx
        refined.append(f_point)
        amps_abs.append(np.abs(signal_uv[f_point]))
        amps_signed.append(signal_uv[f_point])
    return np.array(refined, dtype=int), np.array(amps_abs, dtype=float), np.array(amps_signed, dtype=float)

def rr_intervals_ms(peaks: np.ndarray, fs: float) -> np.ndarray:
    """Return rr intervals ms."""
    peaks = np.asarray(peaks, dtype=int)
    if peaks.size < 2:
        return np.array([], dtype=float)
    return np.diff(peaks) / fs * 1000.0


def pair_peaks(ref_peaks: np.ndarray, test_peaks: np.ndarray, tol_samples: int) -> Tuple[np.ndarray, np.ndarray]:
    """Pair peaks."""
    ref_peaks = np.asarray(ref_peaks, dtype=int)
    test_peaks = np.asarray(test_peaks, dtype=int)
    if ref_peaks.size == 0 or test_peaks.size == 0:
        return np.array([], dtype=int), np.array([], dtype=int)

    paired_ref = []
    paired_test = []
    j = 0
    used = set()
    for rp in ref_peaks:
        while j < len(test_peaks) and test_peaks[j] < rp - tol_samples:
            j += 1
        candidates = []
        for k in [j - 1, j, j + 1]:
            if 0 <= k < len(test_peaks) and k not in used:
                diff = abs(test_peaks[k] - rp)
                if diff <= tol_samples:
                    candidates.append((diff, k))
        if candidates:
            _, best_k = min(candidates, key=lambda z: z[0])
            paired_ref.append(rp)
            paired_test.append(test_peaks[best_k])
            used.add(best_k)
    return np.array(paired_ref, dtype=int), np.array(paired_test, dtype=int)


# =========================
# Segmentacja i QC
# =========================
def compute_segment_metrics(signal_uv: np.ndarray, peaks: np.ndarray, block_ids: np.ndarray, invalid_mask: np.ndarray, fs: float, cfg: Config) -> pd.DataFrame:
    """Compute segment metrics."""
    seg_n = max(1, int(round(cfg.qc_segment_sec * fs)))
    n = len(signal_uv)
    nseg = int(math.ceil(n / seg_n))
    rows = []
    
    centered = np.full_like(signal_uv, np.nan)
    for b_id in np.unique(block_ids):
        if b_id != -1:
            m = block_ids == b_id
            centered[m] = signal_uv[m] - np.nanmedian(signal_uv[m])
            
    baseline = filter_signal_blocks(centered, block_ids, fs, high=min(cfg.baseline_hz, 0.45 * fs), order=2)
    highfreq_lo = min(35.0, 0.25 * fs)
    highfreq_hi = min(45.0, 0.45 * fs)
    if highfreq_hi <= highfreq_lo + 1e-6:
        highfreq_lo = min(20.0, 0.15 * fs)
        highfreq_hi = min(0.45 * fs, highfreq_lo + 10.0)
    hf = filter_signal_blocks(centered, block_ids, fs, low=highfreq_lo, high=highfreq_hi, order=2)

    for i in range(nseg):
        lo = i * seg_n
        hi = min(n, (i + 1) * seg_n)
        seg = centered[lo:hi]
        seg_base = baseline[lo:hi]
        seg_hf = hf[lo:hi]
        b_ids = block_ids[lo:hi]
        u_blocks = np.unique(b_ids)
        is_continuous = len(u_blocks) == 1 and u_blocks[0] != -1
        pk_count = int(((peaks >= lo) & (peaks < hi)).sum())
        clipping = float(np.sum(np.abs(np.diff(seg)) < 1e-6) / len(seg)) if len(seg)>1 else 1.0
        invalid_ratio = float(np.mean(invalid_mask[lo:hi]))
        rows.append(
            {
                "segment_id": i,
                "start_s": lo / fs,
                "end_s": hi / fs,
                "duration_s": (hi - lo) / fs,
                "is_continuous": bool(is_continuous),
                "invalid_ratio": invalid_ratio,
                "rms": float(np.sqrt(np.nanmean(seg ** 2))) if seg.size and not np.all(np.isnan(seg)) else np.nan,
                "ptp": float(np.nanmax(seg) - np.nanmin(seg)) if seg.size and not np.all(np.isnan(seg)) else np.nan,
                "baseline_rms": float(np.sqrt(np.nanmean(seg_base ** 2))) if seg_base.size and not np.all(np.isnan(seg_base)) else np.nan,
                "hf_noise_rms": float(np.sqrt(np.nanmean(seg_hf ** 2))) if seg_hf.size and not np.all(np.isnan(seg_hf)) else np.nan,
                "beat_count": pk_count,
                "clipping_ratio": clipping,
                "flat_run_s": check_flatline_s(seg, fs, cfg.flatline_window_ms) if seg.size else np.nan,
            }
        )
    return pd.DataFrame(rows)


def quality_control_segments(ad_seg: pd.DataFrame, max_seg: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Return quality control segments."""
    joint = ad_seg[["segment_id", "start_s", "end_s", "duration_s", "is_continuous"]].copy()
    joint["invalid_ratio_ad"] = ad_seg["invalid_ratio"]
    joint["invalid_ratio_max"] = max_seg["invalid_ratio"]
    joint["invalid_ratio_max_of_both"] = np.maximum(joint["invalid_ratio_ad"], joint["invalid_ratio_max"])

    for prefix, src in [("ad", ad_seg), ("max", max_seg)]:
        for c in ["rms", "ptp", "baseline_rms", "hf_noise_rms", "beat_count", "clipping_ratio", "flat_run_s"]:
            joint[f"{prefix}_{c}"] = src[c].to_numpy()

    joint["avg_beat_count"] = 0.5 * (joint["ad_beat_count"] + joint["max_beat_count"])

    reasons = []
    valid_final = []
    for _, row in joint.iterrows():
        reason = []
        if row["invalid_ratio_max_of_both"] > 0.3:
            reason.append("high_invalid_ratio")
            
        valid = len(reason) == 0
        valid_final.append(valid)
        reasons.append("|".join(reason) if reason else "OK")
        
    joint["valid_final"] = valid_final
    joint["invalid_reason"] = reasons

    prelim = joint[joint["invalid_ratio_max_of_both"] <= 0.3].copy()
    beat_expected = safe_median(prelim.loc[prelim["avg_beat_count"] > 0, "avg_beat_count"])

    ad_rms_thr = np.nanpercentile(joint["ad_rms"].dropna(), cfg.rms_percentile) if not joint["ad_rms"].dropna().empty else 0
    max_rms_thr = np.nanpercentile(joint["max_rms"].dropna(), cfg.rms_percentile) if not joint["max_rms"].dropna().empty else 0
    ad_ptp_thr = np.nanpercentile(joint["ad_ptp"].dropna(), cfg.ptp_percentile) if not joint["ad_ptp"].dropna().empty else 0
    max_ptp_thr = np.nanpercentile(joint["max_ptp"].dropna(), cfg.ptp_percentile) if not joint["max_ptp"].dropna().empty else 0

    joint.attrs["thresholds"] = {
        "ad_rms_thr_info": float(ad_rms_thr),
        "max_rms_thr_info": float(max_rms_thr),
        "ad_ptp_thr_info": float(ad_ptp_thr),
        "max_ptp_thr_info": float(max_ptp_thr),
        "expected_beats_per_segment": float(beat_expected) if np.isfinite(beat_expected) else float("nan"),
    }
    return joint


# =========================
# Analiza pliku
# =========================
def make_ba_plot(x: np.ndarray, y: np.ndarray, title: str, ylabel: str, save_path: Path, dpi: int = 150) -> None:
    """Make ba plot."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size < 2:
        return
    mean_xy = 0.5 * (x + y)
    diff_xy = y - x
    bias, loa_lo, loa_hi = limits_of_agreement(diff_xy)

    plt.figure(figsize=(7.5, 5.0))
    plt.scatter(mean_xy, diff_xy, s=10, alpha=0.65)
    plt.axhline(bias, linestyle="--", label=f"bias = {bias:.3f}")
    plt.axhline(loa_lo, linestyle=":", label=f"LOA low = {loa_lo:.3f}")
    plt.axhline(loa_hi, linestyle=":", label=f"LOA high = {loa_hi:.3f}")
    plt.xlabel("Średnia z obu torów")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close()


def expand_removed_runs_to_r_peaks(base_keep: np.ndarray, peaks: np.ndarray, block_ids: np.ndarray) -> np.ndarray:
    """Return expand removed runs to r peaks."""
    keep = np.asarray(base_keep, dtype=bool).copy()
    peaks = np.asarray(peaks, dtype=int)

    for b_id in np.unique(block_ids):
        if b_id == -1:
            continue

        block_idx = np.where(block_ids == b_id)[0]
        if block_idx.size == 0:
            continue

        block_start = int(block_idx[0])
        block_end = int(block_idx[-1]) + 1
        block_peaks = peaks[(peaks >= block_start) & (peaks < block_end)]
        missing = ~keep[block_start:block_end]

        for rel_start, rel_end in get_run_bounds(missing):
            run_start = block_start + rel_start
            run_end = block_start + rel_end

            prev_peaks = block_peaks[block_peaks <= run_start]
            next_peaks = block_peaks[block_peaks >= run_end]
            cut_start = int(prev_peaks[-1]) if prev_peaks.size else run_start
            cut_end = int(next_peaks[0]) if next_peaks.size else run_end

            if cut_end <= cut_start:
                continue
            keep[cut_start:cut_end] = False

    return keep


def make_stitched_time(keep: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    """Make stitched time."""
    stitched_time = np.full(len(keep), np.nan)
    stitched_block_id = np.full(len(keep), -1, dtype=int)

    sample_counter = 0
    stitch_id = 0
    for start, end in get_run_bounds(keep):
        length = end - start
        stitched_time[start:end] = np.arange(sample_counter, sample_counter + length) / fs
        stitched_block_id[start:end] = stitch_id
        sample_counter += length
        stitch_id += 1

    return stitched_time, stitched_block_id


def build_statistics_input_data(
    t: np.ndarray,
    fs: float,
    block_ids: np.ndarray,
    valid_mask: np.ndarray,
    qc: pd.DataFrame,
    win_df: pd.DataFrame,
    ad_raw: np.ndarray,
    max_raw: np.ndarray,
    ad_bc: np.ndarray,
    max_bc: np.ndarray,
    ad_can: np.ndarray,
    max_can: np.ndarray,
    ad_peaks: np.ndarray,
    global_lag_samples: int,
) -> pd.DataFrame:
    """Return sample-level data kept after QC, with artifact holes cut to R peaks."""
    n = len(t)
    keep = np.zeros(n, dtype=bool)
    segment_ids = np.full(n, -1, dtype=int)
    local_lags = np.full(n, global_lag_samples, dtype=int)

    lag_by_segment = {}
    slope_by_segment = {}
    intercept_by_segment = {}
    if not win_df.empty and "segment_id" in win_df:
        lag_by_segment = {
            int(row["segment_id"]): int(row["lag_samples_local"])
            for _, row in win_df.iterrows()
            if np.isfinite(row.get("lag_samples_local", np.nan))
        }
        slope_by_segment = {
            int(row["segment_id"]): float(row["slope"])
            for _, row in win_df.iterrows()
            if np.isfinite(row.get("slope", np.nan)) and abs(float(row["slope"])) > 1e-9
        }
        intercept_by_segment = {
            int(row["segment_id"]): float(row["intercept"])
            for _, row in win_df.iterrows()
            if np.isfinite(row.get("intercept", np.nan))
        }

    for _, row in qc.loc[qc["valid_final"]].iterrows():
        seg_id = int(row["segment_id"])
        lo = max(0, int(round(float(row["start_s"]) * fs)))
        hi = min(n, int(round(float(row["end_s"]) * fs)))
        if hi <= lo:
            continue
        keep[lo:hi] = True
        segment_ids[lo:hi] = seg_id
        local_lags[lo:hi] = lag_by_segment.get(seg_id, global_lag_samples)

    keep &= valid_mask
    keep &= block_ids != -1
    keep &= np.isfinite(ad_bc) & np.isfinite(max_bc)
    keep = expand_removed_runs_to_r_peaks(keep, ad_peaks, block_ids)
    stitched_time, stitched_block_ids = make_stitched_time(keep, fs)

    max_can_aligned_local = np.full(n, np.nan)
    max_can_aligned_scaled = np.full(n, np.nan)
    for lag in np.unique(local_lags[keep]):
        lag = int(lag)
        lag_mask = keep & (local_lags == lag)
        shifted = shift_signal_integer(max_can, -lag)
        max_can_aligned_local[lag_mask] = shifted[lag_mask]

    for seg_id in np.unique(segment_ids[keep]):
        seg_id = int(seg_id)
        if seg_id not in slope_by_segment:
            continue
        seg_mask = keep & (segment_ids == seg_id)
        slope = slope_by_segment[seg_id]
        intercept = intercept_by_segment.get(seg_id, 0.0)
        max_can_aligned_scaled[seg_mask] = (max_can_aligned_local[seg_mask] - intercept) / slope

    out = pd.DataFrame(
        {
            "sample_idx": np.arange(n, dtype=int),
            "time_s": t,
            "time_ms": t * 1000.0,
            "stitched_time_s": stitched_time,
            "stitched_time_ms": stitched_time * 1000.0,
            "stitch_block_id": stitched_block_ids,
            "segment_id": segment_ids,
            "continuous_block_id": block_ids,
            "local_lag_samples": local_lags,
            "local_lag_ms": local_lags / fs * 1000.0,
            "ad_raw_uV": ad_raw,
            "max_raw_uV": max_raw,
            "ad_baseline_corrected_uV": ad_bc,
            "max_baseline_corrected_uV": max_bc,
            "ad_canonical_uV": ad_can,
            "max_canonical_uV": max_can,
            "max_canonical_aligned_local_uV": max_can_aligned_local,
            "max_canonical_aligned_scaled_uV": max_can_aligned_scaled,
            "ad_preprocessed_unscaled_uV": ad_can,
            "max_preprocessed_unscaled_uV": max_can_aligned_local,
        }
    )

    return out.loc[keep].reset_index(drop=True)


def analyze_file(path: Path, cfg: Config, out_dir: Path) -> Dict[str, float]:
    """Return analyze file."""
    df = read_csv_flexible(path)
    time_col, ad_col, max_col = infer_columns(df)
    t, ad_raw, max_raw, block_ids, fs = prepare_uniform_signals_with_gaps(df, time_col, ad_col, max_col, cfg)
    trim_start_s = get_trim_start_s(path, cfg)
    t, ad_raw, max_raw, block_ids = trim_initial_seconds(t, ad_raw, max_raw, block_ids, trim_start_s)
    n = len(t)

    ad_base = filter_signal_blocks(ad_raw - np.nanmedian(ad_raw), block_ids, fs, high=min(cfg.baseline_hz, 0.45 * fs), order=2)
    max_base = filter_signal_blocks(max_raw - np.nanmedian(max_raw), block_ids, fs, high=min(cfg.baseline_hz, 0.45 * fs), order=2)
    
    ad_bc = np.full_like(ad_raw, np.nan)
    max_bc = np.full_like(max_raw, np.nan)
    mask_valid_data = block_ids != -1
    ad_bc[mask_valid_data] = ad_raw[mask_valid_data] - np.nanmedian(ad_raw[mask_valid_data]) - ad_base[mask_valid_data]
    max_bc[mask_valid_data] = max_raw[mask_valid_data] - np.nanmedian(max_raw[mask_valid_data]) - max_base[mask_valid_data]

    ad_peaks_raw, ad_polarity = detect_r_events(ad_raw, block_ids, fs, cfg)
    max_peaks_raw, max_polarity = detect_r_events(max_raw, block_ids, fs, cfg)
    
    ad_peaks, r_amp_abs_ad_all, r_amp_signed_ad_all = refine_fiducial_points(ad_bc * ad_polarity, ad_peaks_raw, block_ids, fs, cfg)
    max_peaks, r_amp_abs_max_all, r_amp_signed_max_all = refine_fiducial_points(max_bc * max_polarity, max_peaks_raw, block_ids, fs, cfg)

    ad_can = ad_bc * ad_polarity
    max_can = max_bc * max_polarity

    ad_invalid, ad_events = detect_artifacts(ad_raw, fs, "AD")
    max_invalid, max_events = detect_artifacts(max_raw, fs, "MAX")
    global_invalid_mask = ad_invalid | max_invalid
    valid_mask = ~global_invalid_mask
    events_df = pd.DataFrame(ad_events + max_events)

    ad_seg = compute_segment_metrics(ad_raw, ad_peaks, block_ids, ad_invalid, fs, cfg)
    max_seg = compute_segment_metrics(max_raw, max_peaks, block_ids, max_invalid, fs, cfg)
    qc = quality_control_segments(ad_seg, max_seg, cfg)
    valid_segment_count = int(qc["valid_final"].sum())

    # LAG lokalny w oknach poprawnych
    max_lag_samples = int(round(cfg.max_lag_s * fs))
    local_lags = []
    local_corrscores = []
    window_metrics = []
    for _, row in qc.loc[qc["valid_final"]].iterrows():
        lo = int(round(row["start_s"] * fs))
        hi = int(round(row["end_s"] * fs))
        xa = ad_can[lo:hi]
        xm = max_can[lo:hi]
        if np.sum(~np.isnan(xa)) < 0.5 * len(xa):
            continue
        lag_samp, corrscore = crosscorr_lag(xa, xm, max_lag_samples)
        local_lags.append(lag_samp)
        local_corrscores.append(corrscore)
        xm_al = shift_signal_integer(xm, -lag_samp)
        mask = np.isfinite(xa) & np.isfinite(xm_al)
        if np.sum(mask) >= 3:
            try:
                r = pearsonr(xa[mask], xm_al[mask])[0]
            except Exception:
                r = np.nan
            a, b, r2 = linear_regression_stats(xa[mask], xm_al[mask])
            ccc = concordance_correlation_coefficient(xa[mask], xm_al[mask])
            nrmse = normalized_rmse(xa[mask], xm_al[mask], mode="range")
            window_metrics.append(
                {
                    "segment_id": int(row["segment_id"]),
                    "continuous_block_id": block_ids[lo],
                    "lag_samples_local": lag_samp,
                    "lag_ms_local": lag_samp / fs * 1000.0,
                    "pearson_r": r,
                    "slope": a,
                    "intercept": b,
                    "r2": r2,
                    "ccc": ccc,
                    "nrmse": nrmse,
                }
            )

    win_df = pd.DataFrame(window_metrics)
    global_lag_samples = int(round(safe_median(win_df["lag_samples_local"])) if not win_df.empty else 0)
    global_lag_ms = global_lag_samples / fs * 1000.0
    
    lag_slope_ms = np.nan
    if not win_df.empty and len(win_df) >= 3:
        win_t = win_df["segment_id"].to_numpy() * cfg.qc_segment_sec
        try:
            lag_slope_ms = float(np.polyfit(win_t, win_df["lag_ms_local"].to_numpy(), 1)[0])
        except Exception:
            pass

    # Lokalne parowanie z local lag
    tol_samples = int(round(cfg.beat_match_tolerance_ms / 1000.0 * fs))
    matched_rows = []
    rr_ad_valid, rr_max_valid = [], []
    last_pa, last_pm = -1, -1
    
    for pa in ad_peaks:
        if not valid_mask[pa] or block_ids[pa] == -1:
            continue
        seg_idx = int((pa / fs) // cfg.qc_segment_sec)
        win_local = win_df[win_df["segment_id"] == seg_idx]
        local_lag = int(win_local["lag_samples_local"].iloc[0]) if not win_local.empty else global_lag_samples
        
        pm_candidates = max_peaks[np.abs((max_peaks + local_lag) - pa) <= tol_samples]
        if len(pm_candidates) == 0: continue
        pm = pm_candidates[0]
        if not valid_mask[pm] or block_ids[pa] != block_ids[pm]: continue
        
        idx_ad = np.where(ad_peaks == pa)[0][0]
        idx_max = np.where(max_peaks == pm)[0][0]
        
        matched_rows.append({
            "continuous_block_id": block_ids[pa],
            "segment_id": seg_idx,
            "fiducial_idx_ad": pa,
            "fiducial_idx_max": pm,
            "fiducial_time_ms_ad": pa / fs * 1000.0,
            "fiducial_time_ms_max": pm / fs * 1000.0,
            "r_amp_abs_ad": r_amp_abs_ad_all[idx_ad],
            "r_amp_abs_max": r_amp_abs_max_all[idx_max],
            "r_amp_signed_ad": r_amp_signed_ad_all[idx_ad],
            "r_amp_signed_max": r_amp_signed_max_all[idx_max],
            "local_lag_ms_used": local_lag / fs * 1000.0,
            "match_valid": True,
            "crosses_invalid_gap": False
        })
        
        if last_pa != -1 and block_ids[pa] == block_ids[last_pa]:
            # check if there's any invalid segment between them
            if np.all(valid_mask[last_pa:pa]):
                rr_ad_val = (pa - last_pa) / fs * 1000.0
                rr_max_val = (pm - last_pm) / fs * 1000.0
                if rr_ad_val > 0 and rr_max_val > 0:
                    rr_ad_valid.append(rr_ad_val)
                    rr_max_valid.append(rr_max_val)
        last_pa, last_pm = pa, pm

    matched_df = pd.DataFrame(matched_rows)
    ad_match = matched_df["fiducial_idx_ad"].to_numpy() if not matched_df.empty else np.array([], dtype=int)
    max_match = matched_df["fiducial_idx_max"].to_numpy() if not matched_df.empty else np.array([], dtype=int)
    
    rr_ad_valid = np.array(rr_ad_valid)
    rr_max_valid = np.array(rr_max_valid)
    med_rr = np.nanmedian(rr_ad_valid) if len(rr_ad_valid) > 0 else np.nan
    if np.isfinite(med_rr):
        valid_rr_mask = (rr_ad_valid <= cfg.rr_outlier_factor * med_rr) & (rr_max_valid <= cfg.rr_outlier_factor * med_rr)
        rr_ad = rr_ad_valid[valid_rr_mask]
        rr_max = rr_max_valid[valid_rr_mask]
    else:
        rr_ad, rr_max = rr_ad_valid, rr_max_valid
        
    rr_diff = rr_max - rr_ad if len(rr_ad) else np.array([], dtype=float)
    peak_time_diff_ms = matched_df["fiducial_time_ms_max"] - matched_df["fiducial_time_ms_ad"] if not matched_df.empty else np.array([])

    hr_rows = []
    hr_win_samples = int(round(cfg.hr_window_sec * fs))
    for w_start in range(0, n, hr_win_samples):
        w_end = min(n, w_start + hr_win_samples)
        w_ad_peaks = ad_match[(ad_match >= w_start) & (ad_match < w_end)]
        w_max_peaks = max_match[(max_match >= w_start) & (max_match < w_end)]
        if len(w_ad_peaks) > cfg.min_valid_run_beats and np.mean(valid_mask[w_start:w_end]) > 0.8:
            hr_ad = len(w_ad_peaks) / (hr_win_samples / fs) * 60.0
            hr_max = len(w_max_peaks) / (hr_win_samples / fs) * 60.0
            hr_rows.append({"window_start_s": w_start/fs, "hr_ad": hr_ad, "hr_max": hr_max, "hr_diff": hr_max - hr_ad})
    hr_df = pd.DataFrame(hr_rows)

    r_amp_ad = matched_df["r_amp_abs_ad"].to_numpy() if not matched_df.empty else np.array([])
    r_amp_max = matched_df["r_amp_abs_max"].to_numpy() if not matched_df.empty else np.array([])
    amp_diff = r_amp_max - r_amp_ad if ad_match.size else np.array([], dtype=float)

    pre = int(round(cfg.beat_pre_s * fs))
    post = int(round(cfg.beat_post_s * fs))
    beat_ad_list = []
    beat_max_list = []
    for pa, pm in zip(ad_match, max_match):
        if pa - pre < 0 or pa + post >= n or pm - pre < 0 or pm + post >= n:
            continue
        beat_ad = ad_can[pa - pre : pa + post]
        beat_max = max_can[pm - pre : pm + post]
        if len(beat_ad) == pre + post and len(beat_max) == pre + post and not np.any(np.isnan(beat_ad)) and not np.any(np.isnan(beat_max)):
            beat_ad_list.append(beat_ad)
            beat_max_list.append(beat_max)
    meanbeat_corr = np.nan
    meanbeat_nrmse = np.nan
    meanbeat_norm_corr = np.nan
    meanbeat_norm_nrmse = np.nan
    meanbeat_ad = None
    meanbeat_max = None
    meanbeat_ad_norm = None
    meanbeat_max_norm = None
    if len(beat_ad_list) >= 3 and len(beat_max_list) >= 3:
        meanbeat_ad = np.mean(np.vstack(beat_ad_list), axis=0)
        meanbeat_max = np.mean(np.vstack(beat_max_list), axis=0)
        meanbeat_ad_norm = (meanbeat_ad - np.median(meanbeat_ad)) / (np.ptp(meanbeat_ad) + 1e-6)
        meanbeat_max_norm = (meanbeat_max - np.median(meanbeat_max)) / (np.ptp(meanbeat_max) + 1e-6)
        try:
            meanbeat_corr = pearsonr(meanbeat_ad, meanbeat_max)[0]
            meanbeat_norm_corr = pearsonr(meanbeat_ad_norm, meanbeat_max_norm)[0]
        except Exception:
            meanbeat_corr = np.nan
        meanbeat_nrmse = normalized_rmse(meanbeat_ad, meanbeat_max, mode="range")
        meanbeat_norm_nrmse = normalized_rmse(meanbeat_ad_norm, meanbeat_max_norm, mode="range")

    # Widmo / bandpower na valid samples
    ad_valid = ad_bc[valid_mask]
    max_valid = max_bc[valid_mask]
    
    if ad_valid.size >= 8:
        nperseg = min(4096, len(ad_valid))
        f_ad, pxx_ad = welch(ad_valid[~np.isnan(ad_valid)], fs=fs, nperseg=nperseg)
        f_max, pxx_max = welch(max_valid[~np.isnan(max_valid)], fs=fs, nperseg=nperseg)
        
        ad_norm_val = robust_zscore(ad_valid[~np.isnan(ad_valid)])
        max_norm_val = robust_zscore(max_valid[~np.isnan(max_valid)])
        f_ad_n, pxx_ad_n = welch(ad_norm_val, fs=fs, nperseg=nperseg)
        f_max_n, pxx_max_n = welch(max_norm_val, fs=fs, nperseg=nperseg)
        
        low_bp_ad = bandpower(f_ad, pxx_ad, 0.0, min(0.5, 0.45 * fs))
        low_bp_max = bandpower(f_max, pxx_max, 0.0, min(0.5, 0.45 * fs))
        ecg_bp_ad = bandpower(f_ad, pxx_ad, 0.5, 5.0)
        ecg_bp_max = bandpower(f_max, pxx_max, 0.5, 5.0)
        ecg2_bp_ad = bandpower(f_ad, pxx_ad, 5.0, 15.0)
        ecg2_bp_max = bandpower(f_max, pxx_max, 5.0, 15.0)
        hf_bp_ad = bandpower(f_ad, pxx_ad, 15.0, 40.0)
        hf_bp_max = bandpower(f_max, pxx_max, 15.0, 40.0)
    else:
        f_ad = pxx_ad = f_max = pxx_max = np.array([])
        low_bp_ad = low_bp_max = ecg_bp_ad = ecg_bp_max = ecg2_bp_ad = ecg2_bp_max = hf_bp_ad = hf_bp_max = np.nan

    # Zapis danych pomocniczych
    per_file_dir = out_dir / path.stem
    ensure_dir(per_file_dir)
    stats_input_df = build_statistics_input_data(
        t=t,
        fs=fs,
        block_ids=block_ids,
        valid_mask=valid_mask,
        qc=qc,
        win_df=win_df,
        ad_raw=ad_raw,
        max_raw=max_raw,
        ad_bc=ad_bc,
        max_bc=max_bc,
        ad_can=ad_can,
        max_can=max_can,
        ad_peaks=ad_peaks,
        global_lag_samples=global_lag_samples,
    )
    stats_input_df.to_csv(per_file_dir / "statistics_input_data.csv", index=False)
    qc.to_csv(per_file_dir / "quality_control_segments.csv", index=False)
    win_df.to_csv(per_file_dir / "window_metrics.csv", index=False)
    matched_df.to_csv(per_file_dir / "matched_peaks.csv", index=False)
    
    if not events_df.empty:
        events_df.to_csv(per_file_dir / "invalid_events.csv", index=False)
    else:
        pd.DataFrame(columns=["channel", "type", "start_idx", "end_idx", "start_s", "end_s"]).to_csv(per_file_dir / "invalid_events.csv", index=False)

    with open(per_file_dir / "qc_thresholds.json", "w", encoding="utf-8") as f:
        json.dump(qc.attrs.get("thresholds", {}), f, ensure_ascii=False, indent=2)

    # Wykresy
    if cfg.make_plots:
        plt.figure(figsize=(10, 4))
        plt.plot(qc["start_s"], qc["ad_rms"], label="AD RMS", alpha=0.8)
        plt.plot(qc["start_s"], qc["max_rms"], label="MAX RMS", alpha=0.8)
        bad_segs = qc[~qc["valid_final"]]
        if not bad_segs.empty:
            plt.scatter(bad_segs["start_s"], bad_segs["ad_rms"].fillna(0), color='red', label="Awarie (invalid > 30%)", zorder=5)
        plt.xlabel("Czas [s]")
        plt.ylabel("RMS [uV]")
        plt.title(f"QC timeline: {path.stem} (Czerwone punkty = awarie)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(per_file_dir / "qc_timeline.png", dpi=cfg.dpi, bbox_inches="tight")
        plt.close()

        for _, row in qc.loc[qc["valid_final"]].iterrows():
            lo = int(round(row["start_s"] * fs))
            hi = min(n, lo + int(round(cfg.overlay_window_s * fs)))
            if hi - lo < int(round(5 * fs)) or np.all(np.isnan(ad_can[lo:hi])):
                continue
            lag_local = int(win_df.loc[win_df["segment_id"] == row["segment_id"], "lag_samples_local"].iloc[0]) if not win_df.empty and np.any(win_df["segment_id"] == row["segment_id"]) else global_lag_samples
            x1 = ad_can[lo:hi]
            x2 = shift_signal_integer(max_can[lo:hi], -lag_local)
            tt = np.arange(len(x1)) / fs
            plt.figure(figsize=(10, 4))
            plt.plot(tt, x1, label="AD8232")
            plt.plot(tt, x2, label="MAX30003 (aligned)")
            plt.xlabel("Czas w oknie [s]")
            plt.ylabel("Amplituda [uV]")
            plt.title(f"Overlay: {path.stem} | segment {int(row['segment_id'])}")
            plt.legend()
            plt.tight_layout()
            plt.savefig(per_file_dir / "overlay_representative.png", dpi=cfg.dpi, bbox_inches="tight")
            plt.close()
            
            plt.figure(figsize=(10, 4))
            plt.plot(tt, robust_zscore(x1), label="AD8232 norm")
            plt.plot(tt, robust_zscore(x2), label="MAX30003 norm")
            plt.xlabel("Czas w oknie [s]")
            plt.ylabel("Amplituda [z-score]")
            plt.title(f"Normalized Overlay: {path.stem} | segment {int(row['segment_id'])}")
            plt.legend()
            plt.tight_layout()
            plt.savefig(per_file_dir / "overlay_normalized.png", dpi=cfg.dpi, bbox_inches="tight")
            plt.close()
            break

        if f_ad.size:
            plt.figure(figsize=(8, 5))
            plt.semilogy(f_ad, pxx_ad, label="AD8232")
            plt.semilogy(f_max, pxx_max, label="MAX30003")
            plt.xlim(0, min(50, 0.5 * fs))
            plt.xlabel("Częstotliwość [Hz]")
            plt.ylabel("PSD [raw]")
            plt.title(f"PSD (valid samples): {path.stem}")
            plt.legend()
            plt.tight_layout()
            plt.savefig(per_file_dir / "psd.png", dpi=cfg.dpi, bbox_inches="tight")
            plt.close()

        if len(rr_ad) >= 2:
            make_ba_plot(rr_ad, rr_max, f"Bland–Altman RR: {path.stem}", "Różnica RR [ms] (MAX - AD)", per_file_dir / "ba_rr.png", dpi=cfg.dpi)
        if not hr_df.empty:
            make_ba_plot(hr_df["hr_ad"].to_numpy(), hr_df["hr_max"].to_numpy(), f"Bland–Altman HR: {path.stem}", "Różnica HR [bpm] (MAX - AD)", per_file_dir / "ba_hr.png", dpi=cfg.dpi)
        if len(r_amp_ad) >= 2:
            make_ba_plot(r_amp_ad, r_amp_max, f"Bland–Altman |R|: {path.stem}", "Różnica |R| [uV] (MAX - AD)", per_file_dir / "ba_r_amp.png", dpi=cfg.dpi)
        if meanbeat_ad is not None and meanbeat_max is not None:
            beat_t = (np.arange(len(meanbeat_ad)) - pre) / fs * 1000.0
            plt.figure(figsize=(8, 4))
            plt.plot(beat_t, meanbeat_ad, label="AD8232 mean beat")
            plt.plot(beat_t, meanbeat_max, label="MAX30003 mean beat")
            plt.xlabel("Czas względem R [ms]")
            plt.ylabel("Amplituda [uV]")
            plt.title(f"Średni beat (N={len(beat_ad_list)}): {path.stem}")
            plt.legend()
            plt.tight_layout()
            plt.savefig(per_file_dir / "mean_beat.png", dpi=cfg.dpi, bbox_inches="tight")
            plt.close()
            
            plt.figure(figsize=(8, 4))
            plt.plot(beat_t, meanbeat_ad_norm, label="AD8232 norm mean beat")
            plt.plot(beat_t, meanbeat_max_norm, label="MAX30003 norm mean beat")
            plt.xlabel("Czas względem R [ms]")
            plt.ylabel("Amplituda [znormalizowana]")
            plt.title(f"Znormalizowany Średni beat: {path.stem}")
            plt.legend()
            plt.tight_layout()
            plt.savefig(per_file_dir / "mean_beat_norm.png", dpi=cfg.dpi, bbox_inches="tight")
            plt.close()

    # Statystyki końcowe
    rr_bias, rr_loa_lo, rr_loa_hi = limits_of_agreement(rr_diff)
    hr_bias, hr_loa_lo, hr_loa_hi = limits_of_agreement(hr_df["hr_diff"].to_numpy() if not hr_df.empty else np.array([]))
    amp_bias, amp_loa_lo, amp_loa_hi = limits_of_agreement(amp_diff)

    slope_med = safe_median(win_df["slope"]) if not win_df.empty else np.nan
    intercept_med = safe_median(win_df["intercept"]) if not win_df.empty else np.nan
    r2_med = safe_median(win_df["r2"]) if not win_df.empty else np.nan
    pearson_med = safe_median(win_df["pearson_r"]) if not win_df.empty else np.nan
    ccc_med = safe_median(win_df["ccc"]) if not win_df.empty else np.nan
    nrmse_med = safe_median(win_df["nrmse"]) if not win_df.empty else np.nan
    lag_iqr_ms = iqr(win_df["lag_ms_local"]) if not win_df.empty else np.nan
    
    r_amp_slope, r_amp_intercept, r_amp_r2 = linear_regression_stats(r_amp_ad, r_amp_max)

    result = {
        "file": path.name,
        "trimmed_start_s": float(trim_start_s),
        "samples": int(n),
        "duration_s": float(n / fs),
        "fs_hz": float(fs),
        "valid_segments": int(valid_segment_count),
        "total_segments": int(len(qc)),
        "valid_duration_s": float(qc.loc[qc["valid_final"], "duration_s"].sum()),
        "valid_fraction": float(qc["valid_final"].mean()) if len(qc) else np.nan,
        "continuous_blocks": len(np.unique(block_ids[block_ids != -1])),
        "expected_beats_per_segment": float(qc.attrs["thresholds"].get("expected_beats_per_segment", np.nan)),
        "global_lag_samples": int(global_lag_samples),
        "global_lag_ms": float(global_lag_ms),
        "local_lag_median_ms": float(safe_median(win_df["lag_ms_local"])) if not win_df.empty else np.nan,
        "local_lag_iqr_ms": float(lag_iqr_ms),
        "lag_drift_slope_ms_per_s": float(lag_slope_ms),
        "pearson_median": float(pearson_med),
        "ccc_median": float(ccc_med),
        "nrmse_median": float(nrmse_med),
        "slope_median": float(slope_med),
        "intercept_median": float(intercept_med),
        "r2_median": float(r2_med),
        "ad_baseline_rms_median_uV": float(safe_median(qc.loc[qc["valid_final"], "ad_baseline_rms"])),
        "max_baseline_rms_median_uV": float(safe_median(qc.loc[qc["valid_final"], "max_baseline_rms"])),
        "ad_hf_noise_rms_median_uV": float(safe_median(qc.loc[qc["valid_final"], "ad_hf_noise_rms"])),
        "max_hf_noise_rms_median_uV": float(safe_median(qc.loc[qc["valid_final"], "max_hf_noise_rms"])),
        "ad_low_bandpower": float(low_bp_ad),
        "max_low_bandpower": float(low_bp_max),
        "ad_0.5_5_bandpower": float(ecg_bp_ad),
        "max_0.5_5_bandpower": float(ecg_bp_max),
        "ad_5_15_bandpower": float(ecg2_bp_ad),
        "max_5_15_bandpower": float(ecg2_bp_max),
        "ad_hf_bandpower": float(hf_bp_ad),
        "max_hf_bandpower": float(hf_bp_max),
        "ad_peaks_total": int(len(ad_peaks)),
        "max_peaks_total": int(len(max_peaks)),
        "ad_peak_polarity": int(ad_polarity),
        "max_peak_polarity": int(max_polarity),
        "matched_peaks": int(len(ad_match)),
        "matched_peak_time_bias_ms": float(safe_mean(peak_time_diff_ms)) if len(peak_time_diff_ms) else np.nan,
        "matched_peak_time_sd_ms": float(safe_std(peak_time_diff_ms, ddof=1)) if len(peak_time_diff_ms) > 1 else np.nan,
        "rr_pairs": int(len(rr_ad)),
        "rr_bias_ms": float(rr_bias),
        "rr_loa_low_ms": float(rr_loa_lo),
        "rr_loa_high_ms": float(rr_loa_hi),
        "hr_segments": int(len(hr_df)),
        "hr_bias_bpm": float(hr_bias),
        "hr_loa_low_bpm": float(hr_loa_lo),
        "hr_loa_high_bpm": float(hr_loa_hi),
        "r_amp_pairs": int(len(r_amp_ad)),
        "r_amp_bias_uV": float(amp_bias),
        "r_amp_loa_low_uV": float(amp_loa_lo),
        "r_amp_loa_high_uV": float(amp_loa_hi),
        "r_amp_slope": float(r_amp_slope),
        "r_amp_intercept": float(r_amp_intercept),
        "r_amp_r2": float(r_amp_r2),
        "meanbeat_corr": float(meanbeat_corr),
        "meanbeat_nrmse": float(meanbeat_nrmse),
        "meanbeat_norm_corr": float(meanbeat_norm_corr),
        "meanbeat_norm_nrmse": float(meanbeat_norm_nrmse),
    }
    return result


# =========================
# Główna procedura
# =========================
def find_csv_files(input_dir: Path) -> List[Path]:
    """Find csv files."""
    return sorted([p for p in input_dir.glob("*.csv") if p.is_file()])


def parse_args() -> argparse.Namespace:
    """Parse args."""
    parser = argparse.ArgumentParser(description="Porównanie sygnałów EKG z torów AD8232 i MAX30003.")
    parser.add_argument("--input-dir", default="Pomiary_org", help="Folder z plikami CSV")
    parser.add_argument("--output-dir", default="analysis_results", help="Folder na wyniki")
    parser.add_argument("--no-plots", action="store_true", help="Nie zapisuj wykresów")
    return parser.parse_args()


def main() -> None:
    """Run the requested operation."""
    args = parse_args()
    cfg = Config(input_dir=args.input_dir, output_dir=args.output_dir, make_plots=not args.no_plots)

    base_dir = Path.cwd()
    input_dir = (base_dir / cfg.input_dir).resolve()
    output_dir = (base_dir / cfg.output_dir).resolve()
    ensure_dir(output_dir)

    if not input_dir.exists():
        raise FileNotFoundError(
            f"Nie znaleziono folderu wejściowego: {input_dir}\n"
            f"Umieść skrypt w katalogu nadrzędnym zawierającym folder '{cfg.input_dir}',\n"
            f"albo uruchom go z opcją --input-dir."
        )

    files = find_csv_files(input_dir)
    if not files:
        raise FileNotFoundError(f"W folderze {input_dir} nie znaleziono plików CSV.")

    results = []
    errors = []
    for file_path in files:
        try:
            print(f"[INFO] Analiza: {file_path.name}")
            res = analyze_file(file_path, cfg, output_dir)
            results.append(res)
            print(f"       OK | valid_fraction = {res['valid_fraction']:.3f} | matched_peaks = {res['matched_peaks']}")
        except Exception as exc:
            errors.append({"file": file_path.name, "error": str(exc)})
            print(f"[ERROR] {file_path.name}: {exc}")

    results_df = pd.DataFrame(results)
    results_df.to_csv(output_dir / "metrics_per_file.csv", index=False)

    if not results_df.empty:
        # podsumowanie zbiorcze jako mediany metryk liczbowych
        numeric_cols = results_df.select_dtypes(include=[np.number]).columns
        summary = {
            col: {
                "median": float(np.nanmedian(results_df[col])),
                "iqr": float(iqr(results_df[col])),
                "mean": float(np.nanmean(results_df[col])),
            }
            for col in numeric_cols
        }
        with open(output_dir / "summary_metrics.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    with open(output_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)

    if errors:
        pd.DataFrame(errors).to_csv(output_dir / "errors.csv", index=False)
        print(f"[WARN] Część plików nie została przetworzona. Zobacz: {output_dir / 'errors.csv'}")
    else:
        print("[INFO] Wszystkie pliki zostały przetworzone poprawnie.")

    print(f"[INFO] Wyniki zapisano w: {output_dir}")


if __name__ == "__main__":
    main()
