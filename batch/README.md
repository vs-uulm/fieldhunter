# Batches

Batch evaluation run configurations for FieldHunter literal, FieldHunter relaxed, and trace statistics.

FieldHunter requires IP + TCP/UDP encapsulation (FieldHunter paper, Section 6.6), so all configurations target transport-layer PCAP traces under `contrib/nemesys/data/`.

## Usage

Run the batch evaluation scripts from the project root directory:

### Literal FieldHunter Evaluation
```bash
# Run with default configuration (batch/configs/default.env)
batch/eval-fh.sh

# Or specify a specific experiment configuration:
batch/eval-fh.sh batch/configs/woot2018-maxdiff100.env
batch/eval-fh.sh batch/configs/woot2018-maxdiff1000.env
batch/eval-fh.sh batch/configs/fieldhunter-all.env
batch/eval-fh.sh batch/configs/test-ntp-single.env

# Preview execution matrix without executing (dry-run):
batch/eval-fh.sh -n batch/configs/woot2018-maxdiff100.env

# Set concurrency limit explicitly:
batch/eval-fh.sh -j 4 batch/configs/woot2018-maxdiff100.env
```

### Relaxed FieldHunter Evaluation
```bash
batch/eval-fh-relaxed.sh
batch/eval-fh-relaxed.sh batch/configs/fieldhunter-all.env
batch/eval-fh-relaxed.sh -n batch/configs/test-ntp-single.env
```

### Trace Statistics
```bash
batch/eval-traces.sh
batch/eval-traces.sh batch/configs/fieldhunter-all.env
batch/eval-traces.sh -n batch/configs/test-ntp-single.env
```

## CLI Options

- `-n`, `--dry-run`: Preview planned execution matrix and target log paths without running jobs.
- `-j <N>`, `--jobs <N>`: Set maximum concurrent background jobs (defaults to `nproc` or 4; `eval-traces.sh` defaults to 1 to avoid concurrent appends to `flows.csv` and `typeAndLengthEntropies.csv`).
- `-c <FILE>`, `--config <FILE>`: Path to `.env` configuration file.
- `-h`, `--help`: Display usage information and list available `.env` profiles.

## Available Configurations (`batch/configs/`)

- [`default.env`](configs/default.env): Default FieldHunter evaluation on WOOT maxdiff-100 traces.
- [`woot2018-maxdiff100.env`](configs/woot2018-maxdiff100.env): WOOT 2018 dataset maxdiff-100 traces.
- [`woot2018-maxdiff1000.env`](configs/woot2018-maxdiff1000.env): WOOT 2018 dataset maxdiff-1000 traces.
- [`woot2018-maxdiff-all.env`](configs/woot2018-maxdiff-all.env): All WOOT 2018 maxdiff traces (`*-100` and `*-1000`).
- [`deduped-orig-100.env`](configs/deduped-orig-100.env): Deduplicated original 100-message traces.
- [`fieldhunter-all.env`](configs/fieldhunter-all.env): Combined `maxdiff-fromOrig` and `deduped-orig` traces.
- [`test-ntp-single.env`](configs/test-ntp-single.env): Fast single-trace NTP test configuration.

## Provenance, Consolidation & Interactive Overview (`reports/index.html`)

- **Reproducibility**: Batch scripts copy the active `.env` file into the report directory as `experiment.env` and record provenance in `run-metadata.md`.
- **Per-Trace Directory Layout**: Matching `contrib/nemesys`, `eval-fh.sh` and `eval-fh-relaxed.sh` write into `reports/<batch>/<trace>/<run>/` (e.g., `reports/fieldhunter-001-relaxed-<commit>/<trace>/fieldhunter-relaxed_<timestamp>/`) and automatically run `contrib/nemesys/batch/combine-reports.py nemesys-fms` to generate `ScoreStatistics-combined.xls`.
- **Interactive HTML Dashboard**: Batch runs automatically refresh `reports/index.html` via [`batch/report-overview.py`](report-overview.py) (which delegates to `contrib/nemesys/batch/report-overview.py`). You can also regenerate or serve it manually:
  ```bash
  uv run python batch/report-overview.py
  uv run python batch/report-overview.py --serve --open
  ```
