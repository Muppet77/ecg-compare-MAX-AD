#!/usr/bin/env python3
"""Welch PSD and bandpower analysis for paired ECG acquisition paths."""

import argparse
import csv
import math
import re
from pathlib import Path


DEFAULT_FILES = ("30bpm.csv", "60bpm.csv", "80bpm.csv", "100bpm.csv")

BANDS = {
    "P_LF": (0.00, 0.30),
    "P_ECG": (0.50, 40.00),
    "P_50Hz": (49.00, 51.00),
    "P_HF": (40.00, 60.00),
}

def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Welch bandpower ECG analysis for AD and MAX tracks."
    )
    parser.add_argument(
        "input_csv",
        nargs="*",
        help="Input CSV files. Default: 30bpm.csv 60bpm.csv 80bpm.csv 100bpm.csv.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default="ecg_bandpower_welch_final",
        help="Output directory. Default: ecg_bandpower_welch_final.",
    )
    parser.add_argument(
        "--ad-col",
        default="ad_baseline_corrected_uV",
        help="AD signal column. Default: ad_baseline_corrected_uV.",
    )
    parser.add_argument(
        "--max-col",
        default="max_baseline_corrected_uV",
        help="MAX signal column. Default: max_baseline_corrected_uV.",
    )
    parser.add_argument(
        "--time-col",
        default="stitched_time_s",
        help="Time column used only for validation. Default: stitched_time_s.",
    )
    parser.add_argument(
        "--fs",
        type=float,
        default=125.0,
        help="Nominal sampling frequency in Hz. Default: 125.",
    )
    parser.add_argument(
        "--nperseg",
        type=int,
        default=4096,
        help="Welch segment length. Default: 4096 samples.",
    )
    parser.add_argument(
        "--overlap",
        type=float,
        default=0.5,
        help="Welch overlap fraction, from 0 to <1. Default: 0.5.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Read only first N valid samples, useful for debugging.",
    )
    parser.add_argument(
        "--skip-self-check",
        action="store_true",
        help="Skip PSD scaling check on a synthetic sine wave.",
    )
    return parser.parse_args()


def infer_bpm(path):
    """Read BPM value from the input file name."""
    match = re.search(r"(\d+)\s*bpm", path.stem, flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"Nie moge odczytac BPM z nazwy pliku: {path.name}")
    return int(match.group(1))


def read_ecg_pair(path, ad_col, max_col, time_col, limit=None):
    """Read paired AD/MAX samples and keep continuous finite blocks."""
    ad_values = []
    max_values = []
    times = []
    ad_blocks = []
    max_blocks = []
    time_blocks = []
    current_ad = []
    current_max = []
    current_times = []
    skipped_rows = 0

    def close_current_block():
        """Return close current block."""
        if current_ad:
            ad_blocks.append(list(current_ad))
            max_blocks.append(list(current_max))
            time_blocks.append(list(current_times))
            current_ad.clear()
            current_max.clear()
            current_times.clear()

    with open(path, "r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        required = [ad_col, max_col, time_col]
        missing = [name for name in required if name not in fieldnames]
        if missing:
            raise ValueError(
                f"{path.name}: brakuje kolumn {', '.join(missing)}. "
                f"Dostepne: {', '.join(fieldnames)}"
            )

        for row in reader:
            if limit is not None and len(ad_values) >= limit:
                break
            try:
                ad_value = float(row[ad_col])
                max_value = float(row[max_col])
                time_value = float(row[time_col])
            except (TypeError, ValueError):
                skipped_rows += 1
                close_current_block()
                continue

            if not (
                math.isfinite(ad_value)
                and math.isfinite(max_value)
                and math.isfinite(time_value)
            ):
                skipped_rows += 1
                close_current_block()
                continue

            ad_values.append(ad_value)
            max_values.append(max_value)
            times.append(time_value)
            current_ad.append(ad_value)
            current_max.append(max_value)
            current_times.append(time_value)

    close_current_block()

    if len(ad_values) < 16:
        raise ValueError(f"{path.name}: za malo poprawnych probek do analizy PSD.")

    return ad_values, max_values, times, skipped_rows, ad_blocks, max_blocks, time_blocks


def validate_time_axis(times, nominal_fs):
    """Summarize time-axis consistency against the configured sampling rate."""
    nominal_dt = 1.0 / nominal_fs
    diffs = []
    non_positive = 0

    for idx in range(1, len(times)):
        dt = times[idx] - times[idx - 1]
        if dt <= 0:
            non_positive += 1
        else:
            diffs.append(dt)

    if not diffs:
        return {
            "median_dt_s": "",
            "estimated_fs_hz": "",
            "min_dt_s": "",
            "max_dt_s": "",
            "non_positive_dt_count": non_positive,
            "large_dt_error_count": "",
            "max_abs_dt_error_s": "",
        }

    ordered = sorted(diffs)
    median_dt = ordered[len(ordered) // 2]
    max_abs_error = max(abs(dt - nominal_dt) for dt in diffs)
    tolerance = nominal_dt * 0.01
    large_errors = sum(1 for dt in diffs if abs(dt - nominal_dt) > tolerance)

    return {
        "median_dt_s": median_dt,
        "estimated_fs_hz": 1.0 / median_dt,
        "min_dt_s": min(diffs),
        "max_dt_s": max(diffs),
        "non_positive_dt_count": non_positive,
        "large_dt_error_count": large_errors,
        "max_abs_dt_error_s": max_abs_error,
    }


def next_power_of_two(value):
    """Return the smallest power of two greater than or equal to value."""
    power = 1
    while power < value:
        power <<= 1
    return power


def fft_radix2(values):
    """Compute an iterative Cooley-Tukey FFT for power-of-two lengths."""
    n = len(values)
    if n <= 1:
        return [complex(value) for value in values]
    if n & (n - 1):
        raise ValueError("FFT length must be a power of two.")

    result = [complex(value) for value in values]

    # Bit-reversal permutation.
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            result[i], result[j] = result[j], result[i]

    # Cooley-Tukey butterfly stages.
    size = 2
    while size <= n:
        half = size // 2
        angle = -2.0 * math.pi / size
        phase_step = complex(math.cos(angle), math.sin(angle))
        for start in range(0, n, size):
            phase = 1.0 + 0.0j
            for offset in range(half):
                even = result[start + offset]
                odd = phase * result[start + offset + half]
                result[start + offset] = even + odd
                result[start + offset + half] = even - odd
                phase *= phase_step
        size <<= 1

    return result


def hann_window(n):
    """Return a symmetric Hann window."""
    if n == 1:
        return [1.0]
    return [0.5 - 0.5 * math.cos(2.0 * math.pi * idx / (n - 1)) for idx in range(n)]


def welch_psd(values, fs, nperseg, overlap):
    """
    Estimate one-sided Welch PSD with density scaling.

    Each segment is mean-centered, windowed with Hann, transformed, and averaged.
    """
    if not 0.0 <= overlap < 1.0:
        raise ValueError("overlap must be in [0, 1).")
    if fs <= 0:
        raise ValueError("fs must be positive.")
    if nperseg < 8:
        raise ValueError("nperseg must be at least 8.")

    nperseg = min(nperseg, len(values))
    nfft = next_power_of_two(nperseg)
    step = max(1, int(round(nperseg * (1.0 - overlap))))
    window = hann_window(nperseg)
    window_power = sum(value * value for value in window)
    density_scale = 1.0 / (fs * window_power)

    one_sided_bins = nfft // 2 + 1
    psd_accum = [0.0] * one_sided_bins
    segment_count = 0

    for start in range(0, len(values) - nperseg + 1, step):
        segment = values[start : start + nperseg]
        segment_mean = sum(segment) / len(segment)

        # Constant detrend and Hann taper.
        tapered = [
            (sample - segment_mean) * window[idx]
            for idx, sample in enumerate(segment)
        ]
        if nfft > nperseg:
            tapered.extend([0.0] * (nfft - nperseg))

        spectrum = fft_radix2(tapered)
        for bin_idx in range(one_sided_bins):
            value = spectrum[bin_idx]
            power = value.real * value.real + value.imag * value.imag
            density = power * density_scale

            # One-sided correction for real-valued input.
            if bin_idx != 0 and bin_idx != one_sided_bins - 1:
                density *= 2.0
            psd_accum[bin_idx] += density

        segment_count += 1

    if segment_count == 0:
        raise ValueError("No Welch segments could be created.")

    freqs = [bin_idx * fs / nfft for bin_idx in range(one_sided_bins)]
    psd = [value / segment_count for value in psd_accum]
    return freqs, psd, segment_count, nfft


def welch_psd_blocks(blocks, fs, nperseg, overlap):
    """
    Estimate Welch PSD over continuous valid blocks.

    Welch segments are created inside blocks only, so no segment crosses a gap.
    """
    if not 0.0 <= overlap < 1.0:
        raise ValueError("overlap must be in [0, 1).")
    if fs <= 0:
        raise ValueError("fs must be positive.")
    if nperseg < 8:
        raise ValueError("nperseg must be at least 8.")

    longest_block = max((len(block) for block in blocks), default=0)
    if longest_block < 8:
        raise ValueError("No sufficiently long valid block for Welch PSD.")

    effective_nperseg = min(nperseg, longest_block)
    nfft = next_power_of_two(effective_nperseg)
    step = max(1, int(round(effective_nperseg * (1.0 - overlap))))
    window = hann_window(effective_nperseg)
    window_power = sum(value * value for value in window)
    density_scale = 1.0 / (fs * window_power)

    one_sided_bins = nfft // 2 + 1
    psd_accum = [0.0] * one_sided_bins
    segment_count = 0

    for block in blocks:
        if len(block) < effective_nperseg:
            continue
        for start in range(0, len(block) - effective_nperseg + 1, step):
            segment = block[start : start + effective_nperseg]
            segment_mean = sum(segment) / len(segment)
            tapered = [
                (sample - segment_mean) * window[idx]
                for idx, sample in enumerate(segment)
            ]
            if nfft > effective_nperseg:
                tapered.extend([0.0] * (nfft - effective_nperseg))

            spectrum = fft_radix2(tapered)
            for bin_idx in range(one_sided_bins):
                value = spectrum[bin_idx]
                power = value.real * value.real + value.imag * value.imag
                density = power * density_scale
                if bin_idx != 0 and bin_idx != one_sided_bins - 1:
                    density *= 2.0
                psd_accum[bin_idx] += density
            segment_count += 1

    if segment_count == 0:
        raise ValueError("No Welch segments could be created from valid blocks.")

    freqs = [bin_idx * fs / nfft for bin_idx in range(one_sided_bins)]
    psd = [value / segment_count for value in psd_accum]
    return freqs, psd, segment_count, nfft, effective_nperseg


def interpolate_regular_grid(freqs, values, frequency):
    """Linearly interpolate PSD on the regular FFT frequency grid."""
    if frequency <= freqs[0]:
        return values[0]
    if frequency >= freqs[-1]:
        return values[-1]

    df = freqs[1] - freqs[0]
    idx = int((frequency - freqs[0]) / df)
    if idx >= len(freqs) - 1:
        return values[-1]

    f0 = freqs[idx]
    f1 = freqs[idx + 1]
    v0 = values[idx]
    v1 = values[idx + 1]
    fraction = (frequency - f0) / (f1 - f0)
    return v0 * (1.0 - fraction) + v1 * fraction


def integrate_band(freqs, psd, low_hz, high_hz):
    """
    Integrate PSD in a frequency band using trapezoids.

    Band edges are interpolated when they fall between FFT bins.
    """
    low_hz = max(low_hz, freqs[0])
    high_hz = min(high_hz, freqs[-1])
    if high_hz <= low_hz:
        return 0.0

    points = [(low_hz, interpolate_regular_grid(freqs, psd, low_hz))]
    for freq, value in zip(freqs, psd):
        if low_hz < freq < high_hz:
            points.append((freq, value))
    points.append((high_hz, interpolate_regular_grid(freqs, psd, high_hz)))

    area = 0.0
    for idx in range(1, len(points)):
        f0, p0 = points[idx - 1]
        f1, p1 = points[idx]
        area += (f1 - f0) * (p0 + p1) / 2.0
    return area


def sample_variance(values):
    """Return population variance used as a PSD consistency check."""
    mean = sum(values) / len(values)
    return sum((value - mean) ** 2 for value in values) / len(values)


def compute_bandpower_row(bpm, signal_label, values, fs, nperseg, overlap):
    """Compute PSD, bandpower, and bandpower ratios for one signal."""
    freqs, psd, segments, nfft = welch_psd(values, fs, nperseg, overlap)
    powers = {
        name: integrate_band(freqs, psd, low, high)
        for name, (low, high) in BANDS.items()
    }
    p_ecg = powers["P_ECG"]
    full_psd_power = integrate_band(freqs, psd, 0.0, freqs[-1])

    row = {
        "BPM": bpm,
        "Tor": signal_label,
        "P_LF": powers["P_LF"],
        "P_ECG": p_ecg,
        "P_50Hz": powers["P_50Hz"],
        "P_HF": powers["P_HF"],
        "LF_ratio": powers["P_LF"] / p_ecg if p_ecg > 0 else "",
        "PLI_ratio": powers["P_50Hz"] / p_ecg if p_ecg > 0 else "",
        "HF_ratio": powers["P_HF"] / p_ecg if p_ecg > 0 else "",
        "welch_segments": segments,
        "nperseg": min(nperseg, len(values)),
        "nfft": nfft,
        "frequency_resolution_hz": freqs[1] - freqs[0],
        "variance_uV2": sample_variance(values),
        "integrated_psd_0_nyquist_uV2": full_psd_power,
    }
    return row, freqs, psd


def run_self_check(fs, nperseg, overlap):
    """Check PSD scaling using a sinusoid with known mean power."""
    amplitude = 10.0
    n_samples = max(nperseg * 8, 32768)
    nfft = next_power_of_two(nperseg)
    bin_index = max(2, int(round(10.0 * nfft / fs)))
    frequency = bin_index * fs / nfft
    values = [
        amplitude * math.sin(2.0 * math.pi * frequency * idx / fs)
        for idx in range(n_samples)
    ]
    freqs, psd, _, _ = welch_psd(values, fs, nperseg, overlap)
    measured_power = integrate_band(freqs, psd, frequency - 2.0, frequency + 2.0)
    expected_power = amplitude * amplitude / 2.0
    relative_error = abs(measured_power - expected_power) / expected_power
    return {
        "self_check_frequency_hz": frequency,
        "self_check_expected_power_uV2": expected_power,
        "self_check_measured_power_uV2": measured_power,
        "self_check_relative_error": relative_error,
        "self_check_pass": relative_error < 0.05,
    }


def format_value(value):
    """Format numeric values for CSV output."""
    if value == "":
        return ""
    if isinstance(value, float):
        return f"{value:.10g}"
    return value


def write_csv(path, rows, fieldnames):
    """Write rows to CSV."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: format_value(row.get(name, "")) for name in fieldnames})


def write_psd_csv(path, freqs, ad_psd, max_psd):
    """Write AD and MAX PSD on a shared frequency grid."""
    rows = []
    for idx, freq in enumerate(freqs):
        rows.append(
            {
                "frequency_hz": freq,
                "AD_psd_uV2_per_Hz": ad_psd[idx],
                "MAX_psd_uV2_per_Hz": max_psd[idx],
            }
        )
    write_csv(
        path,
        rows,
        ["frequency_hz", "AD_psd_uV2_per_Hz", "MAX_psd_uV2_per_Hz"],
    )


def write_methodology_md(path, args, self_check):
    """Write a short method summary next to numeric outputs."""
    self_check_line = "nie uruchomiono"
    if self_check:
        status = "PASS" if self_check["self_check_pass"] else "FAIL"
        self_check_line = (
            f"{status}; expected power {self_check['self_check_expected_power_uV2']:.6g} uV^2, "
            f"measured power {self_check['self_check_measured_power_uV2']:.6g} uV^2, "
            f"relative error {self_check['self_check_relative_error']:.3%}"
        )

    content = f"""# ECG bandpower method

Welch power spectral density was computed separately for AD (`{args.ad_col}`) and MAX (`{args.max_col}`). Input signals are expressed in microvolts, PSD in `uV^2/Hz`, and integrated bandpower in `uV^2`.

## Welch parameters

- Sampling frequency: `{args.fs:g} Hz`
- Segment length: `{args.nperseg}` samples
- Overlap: `{args.overlap * 100:.0f}%`
- Window: Hann
- Detrending: segment mean removal
- PSD scaling: density
- PSD scaling check: {self_check_line}

## Frequency bands

- `P_LF`: 0.00-0.30 Hz
- `P_ECG`: 0.50-40.00 Hz
- `P_50Hz`: 49.00-51.00 Hz
- `P_HF`: 40.00-60.00 Hz

The `0.00-0.30 Hz` band is treated as a technical proxy for slow components and drift. Relative indices are normalized to power in the useful ECG band:

- `LF_ratio = P_LF / P_ECG`
- `PLI_ratio = P_50Hz / P_ECG`
- `HF_ratio = P_HF / P_ECG`
"""
    path.write_text(content, encoding="utf-8")


def main():
    """Run the requested operation."""
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    input_files = [Path(name) for name in (args.input_csv or DEFAULT_FILES)]
    input_files = sorted(input_files, key=infer_bpm)

    self_check = None
    if not args.skip_self_check:
        self_check = run_self_check(args.fs, args.nperseg, args.overlap)
        if not self_check["self_check_pass"]:
            raise RuntimeError("PSD self-check failed.")

    summary_rows = []
    detailed_rows = []
    quality_rows = []

    for input_file in input_files:
        bpm = infer_bpm(input_file)
        measurement_dir = output_dir / f"{bpm}bpm"
        measurement_dir.mkdir(parents=True, exist_ok=True)

        ad_values, max_values, times, skipped_rows = read_ecg_pair(
            input_file, args.ad_col, args.max_col, args.time_col, args.limit
        )
        time_quality = validate_time_axis(times, args.fs)

        ad_row, freqs, ad_psd = compute_bandpower_row(
            bpm, "AD", ad_values, args.fs, args.nperseg, args.overlap
        )
        max_row, max_freqs, max_psd = compute_bandpower_row(
            bpm, "MAX", max_values, args.fs, args.nperseg, args.overlap
        )
        if freqs != max_freqs:
            raise ValueError(f"{input_file.name}: AD/MAX PSD grids differ.")

        per_measurement_rows = [ad_row, max_row]
        summary_rows.extend(
            {
                "BPM": row["BPM"],
                "Tor": row["Tor"],
                "P_LF": row["P_LF"],
                "P_ECG": row["P_ECG"],
                "P_50Hz": row["P_50Hz"],
                "P_HF": row["P_HF"],
                "LF_ratio": row["LF_ratio"],
                "PLI_ratio": row["PLI_ratio"],
                "HF_ratio": row["HF_ratio"],
            }
            for row in per_measurement_rows
        )
        detailed_rows.extend(per_measurement_rows)

        quality_rows.append(
            {
                "BPM": bpm,
                "file": input_file.name,
                "valid_samples": len(ad_values),
                "skipped_rows": skipped_rows,
                "time_col": args.time_col,
                **time_quality,
                "welch_segments": ad_row["welch_segments"],
                "nperseg": ad_row["nperseg"],
                "nfft": ad_row["nfft"],
                "frequency_resolution_hz": ad_row["frequency_resolution_hz"],
            }
        )

        write_csv(
            measurement_dir / f"bandpower_{bpm}bpm.csv",
            per_measurement_rows,
            [
                "BPM",
                "Tor",
                "P_LF",
                "P_ECG",
                "P_50Hz",
                "P_HF",
                "LF_ratio",
                "PLI_ratio",
                "HF_ratio",
                "welch_segments",
                "nperseg",
                "nfft",
                "frequency_resolution_hz",
                "variance_uV2",
                "integrated_psd_0_nyquist_uV2",
            ],
        )
        write_psd_csv(measurement_dir / f"welch_psd_{bpm}bpm.csv", freqs, ad_psd, max_psd)

    write_csv(
        output_dir / "bandpower_summary.csv",
        summary_rows,
        ["BPM", "Tor", "P_LF", "P_ECG", "P_50Hz", "P_HF", "LF_ratio", "PLI_ratio", "HF_ratio"],
    )
    write_csv(
        output_dir / "bandpower_summary_detailed.csv",
        detailed_rows,
        [
            "BPM",
            "Tor",
            "P_LF",
            "P_ECG",
            "P_50Hz",
            "P_HF",
            "LF_ratio",
            "PLI_ratio",
            "HF_ratio",
            "welch_segments",
            "nperseg",
            "nfft",
            "frequency_resolution_hz",
            "variance_uV2",
            "integrated_psd_0_nyquist_uV2",
        ],
    )
    write_csv(
        output_dir / "quality_report.csv",
        quality_rows,
        [
            "BPM",
            "file",
            "valid_samples",
            "skipped_rows",
            "time_col",
            "median_dt_s",
            "estimated_fs_hz",
            "min_dt_s",
            "max_dt_s",
            "non_positive_dt_count",
            "large_dt_error_count",
            "max_abs_dt_error_s",
            "welch_segments",
            "nperseg",
            "nfft",
            "frequency_resolution_hz",
        ],
    )

    write_methodology_md(output_dir / "methodology.md", args, self_check)

    if self_check:
        write_csv(
            output_dir / "self_check.csv",
            [self_check],
            [
                "self_check_frequency_hz",
                "self_check_expected_power_uV2",
                "self_check_measured_power_uV2",
                "self_check_relative_error",
                "self_check_pass",
            ],
        )

    print(f"Output directory: {output_dir}")
    print(f"Measurements: {', '.join(str(infer_bpm(path)) + 'bpm' for path in input_files)}")
    print(f"Rows in summary: {len(summary_rows)}")
    print("Saved:")
    print(f"  {output_dir / 'bandpower_summary.csv'}")
    print(f"  {output_dir / 'bandpower_summary_detailed.csv'}")
    print(f"  {output_dir / 'quality_report.csv'}")
    print(f"  {output_dir / 'methodology.md'}")


if __name__ == "__main__":
    main()
