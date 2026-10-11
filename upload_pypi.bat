@echo off
echo Building DuiZhang package...
python -m build
echo Uploading to PyPI...
python -m twine upload dist/*
echo Done!
pause
