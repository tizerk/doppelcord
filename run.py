"""Direct script entrypoint for Doppelcord."""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> None:
    src_dir = str(Path(__file__).resolve().parent / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    from doppelcord.main import cli

    cli()


if __name__ == "__main__":
    main()
