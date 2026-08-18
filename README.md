# Microfluidic EIS-QC Workbench

A local browser workbench for microfluidic cell-barrier electrochemical impedance spectroscopy (EIS). The app parses repeated EIS spectra from CSV, fits a cell-layer equivalent circuit, reports TEER and cell-layer capacitance, and adds QC/model-selection flags for beginner-friendly interpretation.

## Privacy Notice

This public repository is code-only.

It intentionally does **not** include:

- raw experimental CSV/XLSX data
- private impedance datasets
- generated analysis reports or plots
- paper drafts, manuscripts, PDFs, or LaTeX files
- notebooks containing exploratory/private analysis
- API keys, tokens, credentials, or environment files

Use the upload controls in the app to analyze your own local data.

## Features

- Parses local impedance-analyzer CSV format:
  - first row: frequency values
  - each following 4-row block: `|Z|`, `Re(Z)`, `|Im(Z)|`, phase
- Fits the barrier circuit:

```text
Z(f) = Z_CPE(f) + Rbulk + Z_cell(f)
Z_cell(f) = CLER / (1 + j * 2*pi*f * CLEC * CLER)
```

- Calculates:
  - TEER
  - cell-layer capacitance, `Ccl`
  - `Rbulk`
  - `A_CPE`, `n_CPE`
  - fit residuals
  - AIC-based model selection
  - 0-100 QC quality score
- Provides:
  - beginner variable guide
  - colored QC monitoring grid
  - Bode/Nyquist plots
  - upload-based analysis

## Installation

Use Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python3 qc_workbench_server.py
```

Open:

```text
http://127.0.0.1:8501
```

No example data is bundled. Upload your own CSV in the **Barrier QC** tab.

## CSV Input Format

```text
row 0: frequency values in Hz
row 1: |Z| magnitude for time point 0
row 2: Re(Z) for time point 0
row 3: |Im(Z)| for time point 0
row 4: phase for time point 0
row 5: |Z| magnitude for time point 1
row 6: Re(Z) for time point 1
row 7: |Im(Z)| for time point 1
row 8: phase for time point 1
...
```

The app reconstructs capacitive imaginary impedance as:

```text
Im(Z) = -|Im(Z)|
```

## Main Files

- `microfluidic_eis_qc.py` - parsing, fitting, model selection, derived variables, and QC rules
- `qc_workbench_server.py` - local HTTP API server
- `qc_workbench.html` - browser frontend
- `requirements.txt` - Python dependencies

## Notes

The **Plot Summary** tab is code-ready but does not include generated plots in this public release. Generated plots and reports should be created locally from user-supplied data and kept out of Git unless they are intentionally public.
