# Gearbox Health Monitoring and LSTM-Based Forecasting

## Overview

This project analyzes gearbox vibration data stored in `.mat` files. A One-Class SVM assigns a decision/health score to each data window. The window scores are averaged for each file, smoothed with a centered rolling mean of 11 files, and used by an LSTM to forecast health-score trends.

The forecasting workflow trains on the first 500 files and forecasts files 501–1006. The dataset is excluded from this repository because of its size. See [`data/README.md`](data/README.md) for instructions on acquiring and placing the data.

## Pipeline

1. Load vibration data from MATLAB `.mat` files.
2. Divide the data into windows and compute One-Class SVM decision/health scores for the windows.
3. Aggregate window scores by taking the mean for each file.
4. Smooth the per-file series with a centered rolling mean using a window of 11.
5. Train an LSTM using the first 500 files and forecast the trend for files 501–1006.

One-Class SVM configuration: `kernel="rbf"`, `gamma="scale"`, and `nu=0.05`.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── data/
│   ├── README.md
│   ├── <DATA_SUBFOLDER_1>/   # TODO: replace with actual folder name
│   ├── <DATA_SUBFOLDER_2>/   # TODO: replace with actual folder name
│   └── <DATA_SUBFOLDER_3>/   # TODO: replace with actual folder name
└── <SOURCE_ENTRYPOINT>.py    # TODO: replace with actual source filename
```

The three dataset subfolders are placed directly inside `data/`; there is no `raw/` directory in this layout. The folder names and source entrypoint filename are not specified here.

## Requirements and setup

Python dependencies are listed in [`requirements.txt`](requirements.txt): `numpy<2`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, and `tensorflow`. The Python standard library modules `re`, `os`, and `pathlib` do not need installation.

Create and activate a virtual environment, then install the listed dependencies:

```bash
python -m venv .venv
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install requirements:

```bash
python -m pip install -r requirements.txt
```

## Dataset setup

The dataset is not included in this repository because of its size. Follow [`data/README.md`](data/README.md) for dataset acquisition and placement guidance. Place the three dataset subfolders directly under `data/` and use their actual names; the names and an official download URL are not specified here.

> **TODO:** Confirm the dataset source and the exact three folder names, then update `data/README.md` and this section as appropriate.

## Running

The exact script filename and invocation are not specified. After identifying the project entrypoint and its expected arguments, replace the placeholders below before running:

```bash
# Replace before use: set the actual entrypoint and any required arguments.
python <SOURCE_ENTRYPOINT>.py <TODO_ARGUMENTS>
```

This command contains placeholders and is not executable until they are replaced with the project's actual entrypoint and arguments.

## Outputs

The workflow produces per-file mean health scores, a centered rolling-mean series, and LSTM trend forecasts. Exact output filenames, formats, and destination paths are not specified.

> **TODO:** Document the actual output names and paths after confirming them from the implementation.

## Configuration

The confirmed One-Class SVM settings are:

| Parameter | Value |
|---|---|
| `kernel` | `rbf` |
| `gamma` | `scale` |
| `nu` | `0.05` |

The per-file aggregation is the mean of window scores. Smoothing uses a centered rolling mean with a window size of 11. The LSTM training range is files 1–500, and the forecast range is files 501–1006. Other model, windowing, preprocessing, and training parameters are not specified here.

## Citation and license

No dataset citation, dataset license, or project license information has been provided.

> **TODO:** Add the appropriate project license and dataset citation/license details once confirmed. Do not assume the dataset license is the same as the project license.

## Troubleshooting

- **No `.mat` files are found:** Check that the dataset has been acquired and that its three subfolders are directly inside `data/`, following `data/README.md`.
- **Dependency installation fails:** Confirm that the virtual environment is active and that `python -m pip install -r requirements.txt` is using the intended Python installation.
- **The run command fails:** Replace `<SOURCE_ENTRYPOINT>` and `<TODO_ARGUMENTS>` with the actual entrypoint and arguments. The command above is an explicit placeholder, not a confirmed project command.
- **Forecast or output locations are unclear:** Check the project implementation; output names and paths have not been confirmed in this README.
