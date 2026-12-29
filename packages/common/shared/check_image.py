"""Load everything a job image's commands need, before CI publishes it (each Dockerfile's `test` stage).

    python check_image.py PACKAGE [MODULE | MODULE:NAME | LIBRARY.so.N | HEADER.h ...]

It imports every module of PACKAGE, then the modules and names that the package imports only inside its jobs,
and opens the shared libraries that an engine opens at run time. A header is compiled with gcc, as Triton does
when an engine starts. A GitHub runner has no GPU: this shows that the libraries load, not that a model runs.
"""

import ctypes
import importlib
import pkgutil
import subprocess
import sys
import sysconfig


def load(target: str) -> None:
    """Import a module (or a name of it, after a colon), open a shared library or compile a header."""
    if "so" in target.split("."):  # libz.so or libz.so.1, not the module shop.sources
        ctypes.CDLL(target)
        return
    if target.endswith(".h"):
        command = [
            "gcc",
            "-shared",
            "-fPIC",
            "-I",
            sysconfig.get_path("include"),
            "-x",
            "c",
            "-",
            "-o",
            "/dev/null",
        ]
        subprocess.run(command, input=f"#include <{target}>\n", text=True, check=True, timeout=60)  # noqa: S603  our own target
        return
    module, _, name = target.partition(":")
    loaded = importlib.import_module(module)
    if name:
        getattr(loaded, name)


def main(package: str, *targets: str) -> int:
    """Load PACKAGE's modules and the targets, print each failure, and return how many there are."""
    root = importlib.import_module(package)
    # onerror: a subpackage that does not import is listed all the same, and fails below.
    found = pkgutil.walk_packages(root.__path__, f"{package}.", onerror=lambda _: None)
    modules = [module.name for module in found if not module.name.endswith("__main__")]
    checks = [package, *modules, *targets]
    failures = 0
    for target in checks:
        try:
            load(target)
        except Exception as error:  # noqa: BLE001 (every failure is reported, whatever a library raises)
            failures += 1
            print(f"FAIL {target}: {type(error).__name__}: {error}")
    print(f"{package}: {len(checks)} checks, {failures} failures")
    return failures


if __name__ == "__main__":
    sys.exit(min(main(*sys.argv[1:]), 1))
