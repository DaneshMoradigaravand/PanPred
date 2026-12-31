"""Exception types raised by PanPred."""


class PanPredError(Exception):
    """Base class for every error PanPred raises on purpose.

    The CLI turns these into a one-line message instead of a traceback, and the
    web API turns them into a 400 response, so the text should be readable by a
    user who has never seen the source.
    """


class InputError(PanPredError):
    """The user supplied a file or value PanPred cannot use."""


class ModelError(PanPredError):
    """A model bundle is missing, unreadable, or incompatible."""


class DependencyError(PanPredError):
    """An optional dependency needed for this operation is not installed."""
