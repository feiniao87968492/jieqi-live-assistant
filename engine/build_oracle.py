"""Build runtime/rules_oracle.exe from the bundled AB-JChess C++ sources."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "engine" / "abjchess" / "src"
ORACLE_CPP = ROOT / "engine" / "rules_oracle.cpp"
OUTPUT = ROOT / "runtime" / "rules_oracle.exe"
DEFAULT_COMPILER = Path(r"C:\msys64\ucrt64\bin\g++.exe")

FLAGS = [
    "-std=c++17",
    "-O3",
    "-funroll-loops",
    "-DNDEBUG",
    "-DABJCHESS_V11",
    "-DIS_64BIT",
    "-DNO_PREFETCH",
    "-DUSE_POPCNT",
    "-DUSE_PEXT",
    "-DUSE_SSE2",
    "-DUSE_SSSE3",
    "-DUSE_SSE41",
    "-DUSE_AVX2",
    "-DABJNNUE_RUNTIME_REFRESH_CACHE",
    "-m64",
    "-mavx2",
    "-mbmi",
    "-mbmi2",
    "-mpopcnt",
    "-flto",
    "-flto-partition=one",
    "-Wall",
    "-Wextra",
    "-mprefer-vector-width=128",
    "-DABJNNUE_RUNTIME_SIMD_TRANSFORM",
    f"-I{SRC}",
]


def _compiler() -> str:
    if DEFAULT_COMPILER.is_file():
        return str(DEFAULT_COMPILER)
    found = shutil.which("g++")
    if found:
        return found
    raise FileNotFoundError("g++ compiler not found; install MSYS2 UCRT64 g++ to rebuild rules_oracle.exe")


def build_oracle(force: bool = False) -> Path:
    if OUTPUT.is_file() and not force:
        return OUTPUT
    sources = sorted(
        path for path in SRC.rglob("*.cpp")
        if path.name != "main.cpp" and "test" not in path.stem.lower()
    )
    if not sources:
        raise FileNotFoundError(f"No AB-JChess C++ sources found in {SRC}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    command = [
        _compiler(),
        *FLAGS,
        "-static",
        "-Wl,--stack,16777216",
        str(ORACLE_CPP),
        *[str(path) for path in sources],
        "-o",
        str(OUTPUT),
        "-lpthread",
    ]
    completed = subprocess.run(command, text=True, encoding="utf-8", errors="replace", capture_output=True)
    if completed.returncode != 0:
        raise RuntimeError(completed.stdout + completed.stderr)
    return OUTPUT


if __name__ == "__main__":
    print(build_oracle(force=True))
