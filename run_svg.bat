@echo off
setlocal
set "PROJ=%~dp0"
"%PROJ%.venv\Scripts\python.exe" "%PROJ%infer_svg.py" %*
