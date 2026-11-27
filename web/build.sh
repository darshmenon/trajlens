#!/bin/sh
# Copy the pure-Python package and the example data next to the page, so it can be hosted as static files.
set -e
cd "$(dirname "$0")"
rm -rf trajlens examples && mkdir -p trajlens examples
for f in __init__ io metrics findings plot cli; do cp ../trajlens/$f.py trajlens/; done
cp ../examples/data/ur3_smooth.csv ../examples/data/ur3_jerky.csv ../examples/ur3_limits.urdf examples/
