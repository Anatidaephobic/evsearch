"""Entry point of the compiled engine (see build_engine.py).

evsearch starts workers of itself as ``sys.executable -m evsearch.<module>``. A compiled
program has no ``-m``, so this answers it for the two modules that are started that way.
"""

import multiprocessing
import os
import sys


def main() -> int:
    if sys.platform.startswith("linux"):
        # The bundle's library path is for this program. llama-server, ffmpeg and the system
        # tools it starts must load their own libraries.
        original = os.environ.pop("LD_LIBRARY_PATH_ORIG", None)
        if original is None:
            os.environ.pop("LD_LIBRARY_PATH", None)
        else:
            os.environ["LD_LIBRARY_PATH"] = original
    argv = sys.argv[1:]
    if argv[:2] == ["-m", "evsearch.runtime_pick"]:
        from evsearch.runtime_pick import _main

        return _main(argv[2:])
    if argv[:2] == ["-m", "evsearch.cli"]:
        argv = argv[2:]
    from evsearch.cli import main as cli

    return cli(argv)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
