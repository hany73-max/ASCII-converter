"""Module execution entry point for ``python -m ascii_converter``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
