"""Позволяет запускать ``python -m mlops`` как сокращение для CLI."""

from mlops.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
