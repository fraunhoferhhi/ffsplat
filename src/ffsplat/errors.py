"""Errors that the user fixes on the command line."""


class UsageError(ValueError):
    """A wrong option, or an input that does not fit: `ffsplat` prints `ffsplat <command>: error: <message>` and exits
    with status 2, without a traceback."""
