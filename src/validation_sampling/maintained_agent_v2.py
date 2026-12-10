"""Submission-output compatibility adapter for the frozen maintained-agent run."""

from types import FunctionType

from validation_sampling import maintained_agent as _frozen
from validation_sampling.agent_evidence import SUBMISSION_MARKER
from validation_sampling.maintained_agent import (
    DEFAULT_MAX_TURNS, HARNESS_VERSION, HARNESS_WHEEL_SHA256, MODEL, MaintainedAgentError, verify_runtime,
)


def submission_payload(stdout: str) -> str | None:
    """Recognize a marker at the end of a diagnostic line and reuse the frozen JSON scan."""
    lines = []
    for line in stdout.splitlines():
        stripped = line.rstrip()
        if stripped.endswith(SUBMISSION_MARKER):
            prefix = stripped[:-len(SUBMISSION_MARKER)]
            if not prefix or prefix[-1].isspace() or prefix[-1] == ":":
                line = SUBMISSION_MARKER
        lines.append(line)
    return _frozen._Workspace._submission_payload("\n".join(lines))


class _PrefixedWorkspace(_frozen._Workspace):
    _submission_payload = staticmethod(submission_payload)


# The frozen runner has no environment factory argument. Bind the same function
# to a private namespace with the new workspace type. This keeps the frozen
# module, its live runs, and the upstream mini-SWE-agent loop untouched.
run_selection = FunctionType(
    _frozen.run_selection.__code__,
    vars(_frozen) | {"__name__": __name__, "_Workspace": _PrefixedWorkspace},
    name="run_selection",
    argdefs=_frozen.run_selection.__defaults__,
    closure=_frozen.run_selection.__closure__,
)
run_selection.__kwdefaults__ = dict(_frozen.run_selection.__kwdefaults__)
