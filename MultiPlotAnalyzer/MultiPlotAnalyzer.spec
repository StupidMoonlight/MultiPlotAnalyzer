# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller打包配置文件 - v2.3.0
"""

block_cipher = None

a = Analysis(
    ['main.py'],
    pathex=['.', 'MultiPlotAnalyzer'],
    binaries=[],
    datas=[('icon.ico', '.')],
    hiddenimports=['config', 'ui', 'data_processor', '__init__',
                   'PyQt5', 'PyQt5.QtWidgets', 'PyQt5.QtCore', 'PyQt5.QtGui',
                   'matplotlib', 'matplotlib.backends.backend_qt5agg',
                   'numpy', 'pandas', 'openpyxl'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name='MultiPlotAnalyzer_v2.3.0',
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
    icon='icon.ico',
)