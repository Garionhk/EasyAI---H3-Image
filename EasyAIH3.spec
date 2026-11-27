# -*- mode: python ; coding: utf-8 -*-
"""EasyAI - H3 Image - the program itself.

Built by "Build EXE.bat". A spec rather than a command line because the unused
Qt libraries can only be dropped after PyInstaller has finished collecting
them - see build_common.py for what is left out and why.
"""
import os
import sys

sys.path.insert(0, SPECPATH)
from app import __version__ as VERSION
from build_common import EXCLUDES, strip_unused, version_file

APP_NAME = 'EasyAI - H3 Image'

a = Analysis(
    ['EasyAIH3.py'],
    pathex=[],
    binaries=[],
    # The workflows ship inside the exe and are copied to the data folder on
    # every start (app/config.py copy_shipped_workflows), so a moved or
    # re-downloaded exe always has them.
    datas=[('workflows', 'workflows'), ('assets/icons', 'assets/icons'),
           ('lang', 'lang')],
    hiddenimports=['PIL.Image', 'PIL.PngImagePlugin', 'PIL.ImageDraw',
                   'PIL.ImageFont', 'PIL.ImageOps'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=EXCLUDES + ['py7zr', 'psutil'],
    noarchive=False,
    optimize=0,
)
a.binaries = strip_unused(a.binaries)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name=APP_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['assets/icons/EasyAIH3.ico'],
    version=version_file(os.path.join(SPECPATH, 'build'), APP_NAME,
                         'EasyAI for the MiniMax H3 Image workflows', VERSION),
)
