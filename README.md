# ECG acquisition comparison pipeline

This repository contains Python code for reproducing the ECG acquisition comparison workflow between the AD and MAX signal paths. Measurement data and generated artifacts are intentionally excluded from version control.

## Contents

- `ecg_pipeline_compare.py` runs the main preprocessing, quality control, synchronization, and metric extraction pipeline.
- `ecg_report_oop.py` generates derived comparison tables and report outputs from pipeline results.
- `ecg_beat_repeatability.py` computes beat repeatability metrics.
- `ecg_bandpower_welch_analysis.py` and `ecg_bandpower_welch_gated.py` compute Welch PSD bandpower metrics.
- `synthetic_ecg_class.py` provides the synthetic ECG reference model used by report scripts.

Legacy exploratory scripts and figure-only helpers are intentionally excluded from the clean repository.

## Reproduce Locally

1. Create a virtual environment and install dependencies:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

2. Put raw measurement CSV files in a local `Pomiary_org/` directory. This directory is ignored by git.

3. Run the main pipeline:

```powershell
python ecg_pipeline_compare.py --input-dir Pomiary_org --output-dir analysis_results
```

4. Run optional derived analyses:

```powershell
python ecg_report_oop.py --results-dir analysis_results
python ecg_beat_repeatability.py --results-dir analysis_results
python ecg_bandpower_welch_gated.py <prepared_input_csv_files>
```

Generated CSV, HTML, image, JSON, and NumPy output files are ignored so the GitHub repository stays code-only.

## Documentation Style

The codebase uses PEP 257-style docstrings for modules, classes, functions, and methods. A local check can be run with:

```powershell
$files = Get-ChildItem -File -Filter *.py | ForEach-Object { $_.FullName }
python -m pydocstyle @files
```
