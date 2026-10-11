#!/bin/bash
set -e
echo "Building DuiZhang package..."
python -m build
echo "Uploading to PyPI..."
python -m twine upload dist/*
echo "Done!"
