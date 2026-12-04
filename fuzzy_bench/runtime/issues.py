"""How a problem is reported.

When the code finds something wrong (a bad config, a bad value), it does not stop
right away. It records a `ValidationIssue`, so every problem can be collected first
and reported together.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class ValidationIssue:
    """One problem that was found."""

    # What went wrong, in words.
    message: str
    # Where it went wrong. For example "factors[3].type". Empty if unknown.
    path: str = ""
    # A short label for the kind of problem. For example "range_error".
    code: str = "invalid"
    # How bad it is. "error" means it must be fixed. Other values are warnings.
    severity: str = "error"

    @property
    def is_error(self) -> bool:
        """True if this problem is an error, not just a warning."""
        return self.severity == "error"

    def __str__(self) -> str:
        # Example: "factors[3].type: unknown factor type 'foo'"
        prefix = f"{self.path}: " if self.path else ""
        return f"{prefix}{self.message}"


class ValidationError(ValueError):
    """An exception that holds a list of problems.

    Its message lists every problem, one per line.
    """

    def __init__(self, issues: Iterable[ValidationIssue]):
        self.issues = tuple(issues)
        super().__init__("\n".join(str(issue) for issue in self.issues))


def issue(
    message: str,
    *,
    path: str = "",
    code: str = "invalid",
    severity: str = "error",
) -> ValidationIssue:
    """A short way to make a `ValidationIssue`."""
    return ValidationIssue(message=message, path=path, code=code, severity=severity)


def has_errors(issues: Iterable[ValidationIssue]) -> bool:
    """True if any of the problems is an error. Warnings do not count."""
    return any(item.is_error for item in issues)
