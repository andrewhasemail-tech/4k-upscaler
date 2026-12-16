@echo off
rem Builds dist\Upscale4K.exe (the tray app). Run from the repository root
rem on Windows with Python 3.11+ installed.
python -m venv .venv-build || exit /b 1
call .venv-build\Scripts\activate.bat
pip install -q requests pystray pillow pyinstaller || exit /b 1
pyinstaller --noconfirm --onefile --windowed --name Upscale4K ^
  --paths . --hidden-import pystray._win32 ^
  deploy\tray_entry.py || exit /b 1
echo Built dist\Upscale4K.exe
