"""Build the two MSVC builds of the C++ port that the CUDA version is compared with (Windows).

  field_fluid_msvc.exe        cpp/src unchanged ("cpp_msvc" runs of compare_benchmarks.py)
  field_fluid_msvc_recip.exe  cpp/src with the factor pow(1 + dt eta gamma/2, -1) of update_phidot
                              written as 1 / (1 + dt eta gamma/2) ("cpp_msvc_recip" runs)

The host part of the CUDA build is compiled by MSVC as well, so these builds use the same host
compiler and C library. The GPU evaluates pow(x, -1) correctly rounded, i.e. as 1/x; the host's
pow(x, -1) differs from 1/x by one ulp for about 0.05% of arguments. With 1/x the C++ time step and
the GPU time step do the same arithmetic on the polynomial benchmarks, which is what the
cpp_msvc_recip runs test (bit for bit). Same flags as the MSVC build in docs/cpp_comparison.tex:
cl /std:c++17 /O2 /EHsc /openmp /fp:precise /W3.

Usage: python build_msvc_reference.py [--out DIR] [--vcvars PATH\\vcvars64.bat]
       (default DIR: cuda/validation/msvc_build)
"""
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
CPP_SRC = os.path.join(PROJECT, "cpp", "src")
FLAGS = "/nologo /std:c++17 /O2 /EHsc /openmp /fp:precise /W3"
RECIP = re.compile(r"std::pow\(1 \+ 0\.5 \* dt \* eta \* gam\(v\[(0|j|N - 1)\]\), -1\)")


def find_vcvars():
    vswhere = os.path.join(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
                           "Microsoft Visual Studio", "Installer", "vswhere.exe")
    if os.path.exists(vswhere):
        out = subprocess.run([vswhere, "-latest", "-products", "*", "-requires",
                              "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
                             capture_output=True, text=True).stdout.strip()
        if out:
            path = os.path.join(out, "VC", "Auxiliary", "Build", "vcvars64.bat")
            if os.path.exists(path):
                return path
    return None


def build(vcvars, src_dir, exe):
    bat = os.path.join(src_dir, "build.bat")   # a batch file: cmd /c mangles nested quotes
    with open(bat, "w", encoding="utf-8") as fh:
        fh.write("\n".join(["@echo off", f'call "{vcvars}" >nul 2>&1', f'cd /d "{src_dir}"',
                            f'cl {FLAGS} *.cpp /Fe:"{exe}"', ""]))
    r = subprocess.run(["cmd", "/c", bat], capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(exe):
        sys.stdout.write(r.stdout[-4000:] + r.stderr[-2000:])
        raise SystemExit(f"cl failed for {exe}")
    print("built", exe)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(HERE, "msvc_build"))
    ap.add_argument("--vcvars", help="path to vcvars64.bat (default: found with vswhere)")
    args = ap.parse_args()
    vcvars = args.vcvars or find_vcvars()
    if not vcvars:
        raise SystemExit("vcvars64.bat not found: install Visual Studio (Build Tools) with the C++ workload or pass --vcvars")
    os.makedirs(args.out, exist_ok=True)
    work = tempfile.mkdtemp(prefix="ff_msvc_")
    try:
        for name, patch in (("field_fluid_msvc.exe", False), ("field_fluid_msvc_recip.exe", True)):
            src = os.path.join(work, name.replace(".exe", ""))
            os.makedirs(src)
            for f in glob.glob(os.path.join(CPP_SRC, "*.[ch]pp")):
                shutil.copy(f, src)
            if patch:
                path = os.path.join(src, "evolution.cpp")
                text = open(path, encoding="utf-8").read()
                text, n = RECIP.subn(lambda m: f"(1 / (1 + 0.5 * dt * eta * gam(v[{m.group(1)}])))", text)
                if n != 3:
                    raise SystemExit(f"expected 3 pow(.., -1) factors in evolution.cpp, found {n}")
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(text)
            build(vcvars, src, os.path.abspath(os.path.join(args.out, name)))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
