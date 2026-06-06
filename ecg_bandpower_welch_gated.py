#!/usr/bin/env python3
"""Gated Welch PSD and bandpower analysis for paired ECG recordings."""

import argparse
import csv
import math
from pathlib import Path

import ecg_bandpower_welch_analysis as core


def parse_args():
    """Parse args."""
    parser = argparse.ArgumentParser(description="Gated ECG Welch bandpower analysis.")
    parser.add_argument("input_csv", nargs="*", help="Input CSV files.")
    parser.add_argument("-o", "--output-dir", default="ecg_bandpower_welch_gated")
    parser.add_argument("--ad-col", default="ad_baseline_corrected_uV")
    parser.add_argument("--max-col", default="max_canonical_aligned_local_uV")
    parser.add_argument("--time-col", default="stitched_time_s")
    parser.add_argument("--segment-col", default="segment_id")
    parser.add_argument("--fs", type=float, default=125.0)
    parser.add_argument("--nperseg", type=int, default=4096)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--min-ad-ptp-uV", type=float, default=200.0)
    parser.add_argument("--min-max-ptp-uV", type=float, default=30.0)
    parser.add_argument("--min-peak-fraction", type=float, default=0.35)
    parser.add_argument("--max-peak-factor", type=float, default=2.5)
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def percentile(values, pct):
    """Return percentile."""
    ordered = sorted(values)
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * pct / 100.0
    low = int(math.floor(pos))
    high = int(math.ceil(pos))
    if low == high:
        return ordered[low]
    frac = pos - low
    return ordered[low] * (1.0 - frac) + ordered[high] * frac


def moving_average(values, window):
    """Return moving average."""
    window = max(1, min(window, len(values)))
    radius = window // 2
    prefix = [0.0]
    for value in values:
        prefix.append(prefix[-1] + value)
    result = []
    for idx in range(len(values)):
        left = max(0, idx - radius)
        right = min(len(values), idx + radius + 1)
        result.append((prefix[right] - prefix[left]) / (right - left))
    return result


def count_r_peaks(values, fs, bpm):
    """Count R-like peaks for segment gating only."""
    if len(values) < int(fs * 2):
        return 0
    baseline = moving_average(values, int(round(0.6 * fs)))
    residual = [value - base for value, base in zip(values, baseline)]
    pos = percentile(residual, 99.0)
    neg = abs(percentile(residual, 1.0))
    polarity = 1.0 if pos >= neg else -1.0
    score = [polarity * value for value in residual]
    threshold = max(percentile(score, 90.0), 0.25 * max(score))
    min_distance = max(1, int(round(fs * 60.0 / bpm * 0.45)))

    peaks = []
    last_peak = -10**9
    for idx in range(1, len(score) - 1):
        if idx - last_peak < min_distance:
            continue
        if score[idx] >= threshold and score[idx] >= score[idx - 1] and score[idx] > score[idx + 1]:
            peaks.append(idx)
            last_peak = idx
    return len(peaks)


def read_segments(path, args):
    """Read segments."""
    segments = []
    current_id = None
    current = None
    skipped_rows = 0
    total_rows = 0

    with open(path, "r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        required = [args.ad_col, args.max_col, args.time_col, args.segment_col]
        missing = [name for name in required if name not in fieldnames]
        if missing:
            raise ValueError(f"{path.name}: missing columns: {', '.join(missing)}")

        for row in reader:
            if args.limit is not None and total_rows >= args.limit:
                break
            total_rows += 1
            segment_id = row[args.segment_col]
            if segment_id != current_id:
                if current is not None:
                    segments.append(current)
                current_id = segment_id
                current = {"segment_id": segment_id, "ad": [], "max": [], "time": [], "skipped": 0}
            try:
                ad_value = float(row[args.ad_col])
                max_value = float(row[args.max_col])
                time_value = float(row[args.time_col])
            except (TypeError, ValueError):
                skipped_rows += 1
                current["skipped"] += 1
                continue
            if not (math.isfinite(ad_value) and math.isfinite(max_value) and math.isfinite(time_value)):
                skipped_rows += 1
                current["skipped"] += 1
                continue
            current["ad"].append(ad_value)
            current["max"].append(max_value)
            current["time"].append(time_value)

    if current is not None:
        segments.append(current)
    return segments, skipped_rows, total_rows


def segment_is_ecg(segment, bpm, args):
    """Return segment is ecg."""
    ad = segment["ad"]
    mx = segment["max"]
    if len(ad) < int(args.fs * 5):
        return False, "too_short"

    ad_ptp = max(ad) - min(ad)
    max_ptp = max(mx) - min(mx)
    duration_s = len(ad) / args.fs
    expected_peaks = bpm * duration_s / 60.0
    min_peaks = max(1, int(math.floor(expected_peaks * args.min_peak_fraction)))
    max_peaks = max(min_peaks + 1, int(math.ceil(expected_peaks * args.max_peak_factor)))
    ad_peaks = count_r_peaks(ad, args.fs, bpm)
    max_peaks_count = count_r_peaks(mx, args.fs, bpm)

    amplitude_ok = ad_ptp >= args.min_ad_ptp_uV or max_ptp >= args.min_max_ptp_uV
    peaks_ok = (
        min_peaks <= ad_peaks <= max_peaks
        or min_peaks <= max_peaks_count <= max_peaks
    )
    if amplitude_ok and peaks_ok:
        return True, "accepted"
    return False, f"rejected_amp_{amplitude_ok}_peaks_{ad_peaks}_{max_peaks_count}_expected_{expected_peaks:.2f}"


def build_gated_blocks(segments, bpm, args):
    """Build gated blocks."""
    ad_blocks = []
    max_blocks = []
    current_ad = []
    current_max = []
    segment_rows = []
    accepted = 0
    rejected = 0
    previous_id = None

    def close_block():
        """Return close block."""
        if current_ad:
            ad_blocks.append(list(current_ad))
            max_blocks.append(list(current_max))
            current_ad.clear()
            current_max.clear()

    for segment in segments:
        try:
            segment_num = int(segment["segment_id"])
        except ValueError:
            segment_num = None
        ok, reason = segment_is_ecg(segment, bpm, args)
        if previous_id is not None and segment_num is not None and segment_num != previous_id + 1:
            close_block()
        previous_id = segment_num

        if ok:
            current_ad.extend(segment["ad"])
            current_max.extend(segment["max"])
            accepted += 1
        else:
            # Rejected segments terminate the current Welch block.
            close_block()
            rejected += 1

        segment_rows.append(
            {
                "segment_id": segment["segment_id"],
                "valid_samples": len(segment["ad"]),
                "skipped_samples": segment["skipped"],
                "accepted_for_psd": ok,
                "reason": reason,
                "ad_ptp_uV": max(segment["ad"]) - min(segment["ad"]) if segment["ad"] else "",
                "max_ptp_uV": max(segment["max"]) - min(segment["max"]) if segment["max"] else "",
            }
        )
    close_block()
    return ad_blocks, max_blocks, segment_rows, accepted, rejected


def compute_row_from_blocks(bpm, signal, blocks, all_values, args):
    """Compute row from blocks."""
    freqs, psd, segments, nfft, effective_nperseg = core.welch_psd_blocks(
        blocks, args.fs, args.nperseg, args.overlap
    )
    powers = {
        name: core.integrate_band(freqs, psd, low, high)
        for name, (low, high) in core.BANDS.items()
    }
    p_ecg = powers["P_ECG"]
    row = {
        "BPM": bpm,
        "Tor": signal,
        "P_LF": powers["P_LF"],
        "P_ECG": p_ecg,
        "P_50Hz": powers["P_50Hz"],
        "P_HF": powers["P_HF"],
        "LF_ratio": powers["P_LF"] / p_ecg if p_ecg > 0 else "",
        "PLI_ratio": powers["P_50Hz"] / p_ecg if p_ecg > 0 else "",
        "HF_ratio": powers["P_HF"] / p_ecg if p_ecg > 0 else "",
        "welch_segments": segments,
        "nperseg": effective_nperseg,
        "nfft": nfft,
        "frequency_resolution_hz": freqs[1] - freqs[0],
        "variance_uV2": core.sample_variance(all_values),
        "integrated_psd_0_nyquist_uV2": core.integrate_band(freqs, psd, 0.0, freqs[-1]),
    }
    return row, freqs, psd


def main():
    """Run the requested operation."""
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    input_files = [Path(name) for name in (args.input_csv or core.DEFAULT_FILES)]
    input_files = sorted(input_files, key=core.infer_bpm)

    summary_rows = []
    detailed_rows = []
    gate_rows = []

    self_check = core.run_self_check(args.fs, args.nperseg, args.overlap)
    if not self_check["self_check_pass"]:
        raise RuntimeError("PSD self-check failed.")

    for input_file in input_files:
        bpm = core.infer_bpm(input_file)
        measurement_dir = output_dir / f"{bpm}bpm"
        measurement_dir.mkdir(parents=True, exist_ok=True)

        segments, skipped_rows, total_rows = read_segments(input_file, args)
        ad_blocks, max_blocks, segment_rows, accepted, rejected = build_gated_blocks(segments, bpm, args)
        all_ad = [value for block in ad_blocks for value in block]
        all_max = [value for block in max_blocks for value in block]
        if not all_ad or not all_max:
            raise ValueError(f"{input_file.name}: no accepted ECG samples.")

        ad_row, freqs, ad_psd = compute_row_from_blocks(bpm, "AD", ad_blocks, all_ad, args)
        max_row, max_freqs, max_psd = compute_row_from_blocks(bpm, "MAX", max_blocks, all_max, args)
        if freqs != max_freqs:
            raise ValueError(f"{input_file.name}: AD/MAX PSD grids differ.")

        per_rows = [ad_row, max_row]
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
            for row in per_rows
        )
        detailed_rows.extend(per_rows)

        for row in segment_rows:
            row["BPM"] = bpm
            row["file"] = input_file.name
        gate_rows.extend(segment_rows)

        core.write_csv(
            measurement_dir / f"segment_gate_report_{bpm}bpm.csv",
            segment_rows,
            ["BPM", "file", "segment_id", "valid_samples", "skipped_samples", "accepted_for_psd", "reason", "ad_ptp_uV", "max_ptp_uV"],
        )
        core.write_csv(
            measurement_dir / f"bandpower_{bpm}bpm.csv",
            per_rows,
            ["BPM", "Tor", "P_LF", "P_ECG", "P_50Hz", "P_HF", "LF_ratio", "PLI_ratio", "HF_ratio", "welch_segments", "nperseg", "nfft", "frequency_resolution_hz", "variance_uV2", "integrated_psd_0_nyquist_uV2"],
        )
        core.write_psd_csv(measurement_dir / f"welch_psd_{bpm}bpm.csv", freqs, ad_psd, max_psd)

        print(f"{input_file.name}: accepted_segments={accepted}, rejected_segments={rejected}, skipped_rows={skipped_rows}, total_rows={total_rows}")

    core.write_csv(output_dir / "bandpower_summary.csv", summary_rows, ["BPM", "Tor", "P_LF", "P_ECG", "P_50Hz", "P_HF", "LF_ratio", "PLI_ratio", "HF_ratio"])
    core.write_csv(output_dir / "bandpower_summary_detailed.csv", detailed_rows, ["BPM", "Tor", "P_LF", "P_ECG", "P_50Hz", "P_HF", "LF_ratio", "PLI_ratio", "HF_ratio", "welch_segments", "nperseg", "nfft", "frequency_resolution_hz", "variance_uV2", "integrated_psd_0_nyquist_uV2"])
    core.write_csv(output_dir / "segment_gate_report_all.csv", gate_rows, ["BPM", "file", "segment_id", "valid_samples", "skipped_samples", "accepted_for_psd", "reason", "ad_ptp_uV", "max_ptp_uV"])
    core.write_csv(output_dir / "self_check.csv", [self_check], ["self_check_frequency_hz", "self_check_expected_power_uV2", "self_check_measured_power_uV2", "self_check_relative_error", "self_check_pass"])
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
