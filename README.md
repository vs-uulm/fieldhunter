# FieldHunter

Re-implementation of parts of the protocol reverse engineering approach FieldHunter (FH) as proposed in:

> Bermudez, Ignacio, Alok Tongaonkar, Marios Iliofotou, Marco Mellia, and Maurizio M. Munafò.
> "Towards Automatic Protocol Field Inference". Computer Communications 84 (15 June 2016).
> https://doi.org/10.1016/j.comcom.2016.02.015.

Written by Stephan Kleber <stephan.kleber@uni-ulm.de>, who also proposed improvements for the field heuristics in
`src/fieldhunter/inference/fieldtypesRelaxed.py` used by `scripts/fh_relaxed.py` (batch runner: `batch/eval-fh-relaxed.sh`).

The original FieldHunter heuristics are run via `scripts/fh.py` (batch runner: `batch/eval-fh.sh`).

It implements FieldHunter's binary message handling using n-grams (not textual protocols using delimiters).

Statistics about traces can be generated with `scripts/trace_statistics.py` (batch runner: `batch/eval-traces.sh`).

## Installation

Clone the repository including the `contrib/nemesys` submodule and sync the `uv` environment:

```bash
git clone --recurse-submodules git@github.com:vs-uulm/fieldhunter.git
cd fieldhunter
uv sync
```

System prerequisites on Linux: `tshark` (from Wireshark) for ground-truth dissection.

## Usage

Run individual traces (use `-o <dir>` to customize report destination):

```bash
uv run scripts/fh.py contrib/nemesys/data/maxdiff-fromOrig/ntp_SMIA-20111010_maxdiff-100.pcap
uv run scripts/fh_relaxed.py contrib/nemesys/data/maxdiff-fromOrig/ntp_SMIA-20111010_maxdiff-100.pcap
uv run scripts/trace_statistics.py contrib/nemesys/data/maxdiff-fromOrig/ntp_SMIA-20111010_maxdiff-100.pcap
```

Run batch evaluations (see [`batch/README.md`](batch/README.md) for all configurations and options):

```bash
batch/eval-fh.sh batch/configs/woot2018-maxdiff100.env
batch/eval-fh-relaxed.sh batch/configs/woot2018-maxdiff100.env
batch/eval-traces.sh batch/configs/woot2018-maxdiff100.env
```

Run the test suite (including live doctests):

```bash
uv run pytest
```

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
