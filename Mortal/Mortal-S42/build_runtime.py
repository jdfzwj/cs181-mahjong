# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build the bundled libriichi extension for the active Python interpreter."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

ROOT = Path(__file__).resolve().parent


def main():
    runtime = ROOT / "runtime"
    env = dict(os.environ)
    env["PYO3_PYTHON"] = sys.executable
    env["CARGO_TARGET_DIR"] = str(runtime / "target")
    subprocess.run(
        ["cargo", "build", "--release", "--locked", "-p", "libriichi", "--lib"],
        cwd=runtime,
        env=env,
        check=True,
    )
    name = (
        "riichi.dll"
        if sys.platform == "win32"
        else ("libriichi.dylib" if sys.platform == "darwin" else "libriichi.so")
    )
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or (
        ".pyd" if sys.platform == "win32" else ".so"
    )
    destination = runtime / "mortal" / ("libriichi" + suffix)
    shutil.copy2(runtime / "target" / "release" / name, destination)
    print(f"Built {destination.name}")


if __name__ == "__main__":
    main()
