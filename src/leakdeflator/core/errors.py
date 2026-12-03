class LeakDeflatorError(Exception):
    """Base class for errors whose message is shown to the user."""


class InputError(LeakDeflatorError, ValueError):
    """The data, split or settings cannot be audited."""


class AuditCancelled(LeakDeflatorError):
    """The user cancelled a long-running step."""
