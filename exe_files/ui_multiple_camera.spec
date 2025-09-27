# -*- mode: python ; coding: utf-8 -*-

from PyInstaller.utils.hooks import collect_submodules
import os

# Collect all dynamic imports
hiddenimports = []
hiddenimports += collect_submodules('cv2')
hiddenimports += collect_submodules('PyQt5')
hiddenimports += collect_submodules('numpy')
hiddenimports += collect_submodules('ultralytics')

# Add entire data folder to the bundle
datas = [
    ('data', 'data'),
]

a = Analysis(
    ['ui_multiple_camera.py'],   
    pathex=[],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='ui_multiple_camera',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,  # False = no console window
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,3
    codesign_identity=None,
    entitlements_file=None,
)
