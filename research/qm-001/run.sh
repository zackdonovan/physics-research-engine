#!/bin/sh
set -eu
cd "$(dirname "$0")"
python3 -B certify.py
python3 -B validate.py
