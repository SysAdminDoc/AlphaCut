# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
import os
import sys
from PyInstaller.utils.hooks import collect_dynamic_libs

sys.path.insert(0, str(Path(SPECPATH) / 'packaging' / 'windows'))
from build_environment import isolated_path, verify_binary_origins

# Dependency discovery must not collect similarly named DLLs from other tools.
os.environ['PATH'] = isolated_path()

datas = [('models.json', '.'), ('locale_template.json', '.'),
         ('assets/brand/alphacut.ico', 'assets/brand'), ('assets/ui', 'assets/ui'),
         ('docs/distribution', 'docs/distribution'), ('LICENSE', '.')]
binaries = collect_dynamic_libs('onnxruntime')
hiddenimports = ['onnxruntime.capi.onnxruntime_pybind11_state']

# Windows signing and SHA-256 checksum emission are handled by
# packaging/windows/build-release.ps1 after this spec creates the portable EXE.

a = Analysis(
    ['AlphaCut.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=['packaging/pyinstaller_runtime_hook.py'],
    excludes=['pytest', 'pip_audit', 'PyQt6.QtPdf', 'PyQt6.QtPdfWidgets'],
    noarchive=False,
    optimize=0,
)
# AlphaCut does not accept PDF input. Do not ship Qt's unused PDF plugin.
a.binaries = [item for item in a.binaries
              if Path(item[0]).name.lower() not in {'qpdf.dll', 'qt6pdf.dll', 'opengl32sw.dll'}]
verify_binary_origins(a.binaries)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='AlphaCut-windows',
    icon='assets/brand/alphacut.ico',
    version='packaging/windows/version.txt',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
