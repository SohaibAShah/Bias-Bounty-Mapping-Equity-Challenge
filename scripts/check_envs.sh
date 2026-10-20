#!/usr/bin/env bash
set -e
echo "Checking Environment for Zindigi_BiasBounty..."
which python3
python3 --version
.venv/bin/python scripts/check_env.py
