#!/usr/bin/env bash
# Reproduce every table in the README (about 1-2 hours on an Apple M-series laptop).
set -euo pipefail
python -m experiments.active_learning
python -m experiments.ood_detection
python -m experiments.label_noise_tracin
python -m experiments.continual
python -m experiments.curriculum
python -m experiments.summarize
