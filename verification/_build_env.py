"""Compiler set-up for pyximport on Windows machines without Visual Studio.

If no MSVC compiler is found but MinGW gcc (e.g. MSYS2) is on PATH, point distutils at it through a
config file passed in DIST_EXTRA_CONFIG, and add numpy's headers (the cluster script does the same
with CFLAGS). Nothing happens on Linux/macOS or when DIST_EXTRA_CONFIG is already set.
"""
import os
import shutil
import tempfile


def _have_msvc():
    if shutil.which("cl"):
        return True
    vswhere = os.path.join(os.environ.get("ProgramFiles(x86)", ""), "Microsoft Visual Studio",
                           "Installer", "vswhere.exe")
    if not os.path.exists(vswhere):
        return False
    import subprocess
    out = subprocess.run([vswhere, "-latest", "-products", "*", "-property", "installationPath"],
                         capture_output=True, text=True).stdout.strip()
    return bool(out)


def configure_compiler():
    if os.name != "nt" or os.environ.get("DIST_EXTRA_CONFIG"):
        return
    if _have_msvc() or not shutil.which("gcc"):
        return
    import numpy
    cfg = os.path.join(tempfile.gettempdir(), "pyximport_mingw_build.cfg")
    with open(cfg, "w", encoding="utf-8") as fh:
        fh.write("[build_ext]\ncompiler = mingw32\n")
        fh.write(f"include_dirs = {numpy.get_include()}\n")
    os.environ["DIST_EXTRA_CONFIG"] = cfg
    os.environ.setdefault("CC", "gcc -static-libgcc")
