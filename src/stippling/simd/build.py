"""Compile avx2_assign.cpp into avx2_assign.dll if missing or stale."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
SRC = HERE / "avx2_assign.cpp"
DLL = HERE / "avx2_assign.dll"


def ensure_built() -> Path:
    if DLL.exists() and DLL.stat().st_mtime > SRC.stat().st_mtime:
        return DLL

    cmd = [
        "g++", "-O3", "-mavx2", "-mfma", "-shared",
        "-static", "-static-libgcc", "-static-libstdc++",
        "-o", str(DLL), str(SRC),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            "Failed to compile AVX2 kernel with g++ (need a g++ with AVX2 "
            f"support on PATH, e.g. MSYS2/MinGW-w64):\n{result.stderr}"
        )
    return DLL


if __name__ == "__main__":
    path = ensure_built()
    print(f"Built {path}")
    sys.exit(0)
