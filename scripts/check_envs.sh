#!/usr/bin/env bash
set -e
echo "Checking Environment for Zindi_BiasBounty..."
which python3
python3 --version
.venv/bin/python scripts/check_env.py
