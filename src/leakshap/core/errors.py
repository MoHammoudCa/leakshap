class LeakshapError(Exception):
    """Base class for errors whose message is shown to the user."""


class InputError(LeakshapError, ValueError):
    """The data, split or settings cannot be audited."""


class AuditCancelled(LeakshapError):
    """The user cancelled a long-running step."""
