"""`python -m webfinder` (or the `webfinderai` command) opens the WebFinderAI console as WebFinderAI.exe."""

from webfinder.console import main
from webfinder.process import run_named


def cli() -> int:
    """Entry point of the `webfinderai` command."""
    return run_named("webfinder", main)


if __name__ == "__main__":
    raise SystemExit(cli())
