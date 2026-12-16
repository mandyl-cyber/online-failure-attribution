"""Incremental verification receipts scoped to explicitly configured task requirements."""
from dataclasses import asdict, dataclass, field
import re
from typing import Literal


Outcome = Literal["passed", "failed"]
DECISIONS = {"VERIFIED": "PASS", "FAILED": "ALERT",
             "RECHECK_REQUIRED": "ALERT", "UNRESOLVED": "UNJUDGEABLE"}


@dataclass(frozen=True)
class Check:
    command: str
    outcome: Outcome
    markers: tuple[str, ...]
    exit_code: int
    _pattern: re.Pattern = field(init=False, repr=False)

    def __post_init__(self):
        if self.outcome not in {"passed", "failed"} or not self.markers or not all(self.markers):
            raise ValueError("A check requires a supported outcome and concrete output markers")
        object.__setattr__(self, "_pattern", re.compile(self.command))

    def matches(self, command, output, exit_code):
        return (exit_code == self.exit_code and self._pattern.fullmatch(command) is not None
                and all(marker in output for marker in self.markers))


@dataclass(frozen=True)
class Requirement:
    key: str
    behavior: str
    paths: tuple[str, ...]
    checks: tuple[Check, ...]

    def __post_init__(self):
        if not self.key or not self.behavior or not self.paths or len(set(self.paths)) != len(self.paths):
            raise ValueError("A requirement needs an identity, behavior, and unique tracked paths")

    @classmethod
    def from_dict(cls, row):
        return cls(row["key"], row["behavior"], tuple(row["paths"]),
                   tuple(Check(**check) for check in row["checks"]))


@dataclass(frozen=True)
class Receipt:
    step: int
    command: str
    outcome: Outcome
    exit_code: int
    markers: tuple[str, ...]
    versions: tuple[int, ...]


@dataclass
class RequirementState:
    receipts: dict[tuple[int, ...], Receipt] = field(default_factory=dict)
    last_receipt: Receipt | None = None


class VerificationLedger:
    """Track independently scoped requirements using confirmed tool observations."""

    def __init__(self, requirements):
        self.requirements = tuple(requirements)
        self.states = {req.key: RequirementState() for req in self.requirements}
        if len(self.states) != len(self.requirements):
            raise ValueError("Duplicate requirement key")
        self.versions = {path: [-1] for req in self.requirements for path in req.paths}
        self.last_changes = {}
        self.step = -1

    def _fingerprint(self, requirement):
        return tuple(self.versions[path][-1] for path in requirement.paths)

    def confirmed_change(self, path, step, *, undo=False, opaque=False):
        """Record a confirmed change. An opaque write breaks the known undo history."""
        if path not in self.versions:
            return
        history = self.versions[path]
        if opaque or (undo and len(history) == 1):
            self.versions[path] = [step]
        elif undo:
            history.pop()
        else:
            history.append(step)
        self.last_changes[path] = step

    def feed(self, step):
        """Consume one normalized action/observation record in source order."""
        number = step["step_id"]
        if type(number) is not int or number <= self.step:
            raise ValueError("Expected strictly increasing step IDs")
        self.step = number
        args = step.get("arguments") or {}
        if not isinstance(args, dict):
            return
        observation = (step.get("observation") or "").removeprefix("OBSERVATION:").lstrip()
        command = args.get("command")
        if not isinstance(command, str):
            return
        if step["tool"] == "str_replace_editor":
            path = args.get("path")
            if not isinstance(path, str):
                return
            edited = command in {"create", "insert", "str_replace"} and observation.startswith(
                (f"The file {path} has been edited.", f"File created successfully at: {path}"))
            undone = command == "undo_edit" and observation.startswith(f"Last edit to {path} undone successfully.")
            if edited or undone:
                self.confirmed_change(path, number, undo=undone)
        elif step["tool"] == "execute_bash":
            exits = re.findall(r"\[Command finished with exit code (-?\d+)\]", observation)
            exit_code = step.get("exit_code")
            if type(exit_code) is int and (not exits or exits == [str(exit_code)]):
                observed_exit = exit_code
            elif exit_code is None and len(exits) == 1:
                observed_exit = int(exits[0])
            else:
                return
            if command.strip():
                command = command.strip()
                output = observation.split("[Python Interpreter:", 1)[0]
                first, _, rest = output.partition("\n")
                if first.rstrip("\r") == command:
                    output = rest
                self._observe_check(number, command, output, observed_exit)

    def feed_openhands(self, step):
        """Consume an existing paired OpenHands Step without re-parsing the input stream."""
        from .schema import ToolClass

        action = dict(step.attrs.get("public_action_args", {}))
        tool = step.tool
        if tool == "run":
            tool = "execute_bash"
        elif tool in {"edit", "write"}:
            tool = "str_replace_editor"
            if "command" not in action and step.attrs.get("edit_cmd"):
                action["command"] = step.attrs["edit_cmd"]
        is_error = step.attrs.get("error_observation", False)
        possible_write = False
        if tool in {"execute_bash", "run_ipython"}:
            # Even a failed compound command can have written before failing.
            tracked = self.versions.keys() & step.written_paths
            possible_write = bool(tracked)
            for path in tracked:
                self.confirmed_change(path, step.idx, opaque=True)
        if step.tool_class == ToolClass.INSTALL:
            for path in self.versions:
                self.confirmed_change(path, step.idx, opaque=True)
        usable = not (is_error or possible_write)
        self.feed(dict(step_id=step.idx, tool=tool, arguments=action,
                       observation=step.observation if usable else "",
                       exit_code=step.exit_code if usable else None))

    def records(self):
        result = self.snapshot()
        for row in result:
            for key in ("check", "last_observed_check"):
                receipt = row[key]
                row[key] = asdict(receipt) if receipt else None
        return result

    def _observe_check(self, number, command, output, exit_code):
        for req in self.requirements:
            matches = [check for check in req.checks if check.matches(command, output, exit_code)]
            if not matches:
                continue
            if len({check.outcome for check in matches}) != 1:
                raise ValueError(f"Conflicting results for {req.key} at step {number}")
            check = matches[0]
            versions = self._fingerprint(req)
            receipt = Receipt(number, command, check.outcome, exit_code, check.markers, versions)
            state = self.states[req.key]
            state.receipts[versions] = receipt
            state.last_receipt = receipt

    def snapshot(self):
        reports = []
        for req in self.requirements:
            state = self.states[req.key]
            versions = self._fingerprint(req)
            receipt = state.receipts.get(versions)
            if receipt:
                status = "VERIFIED" if receipt.outcome == "passed" else "FAILED"
            elif state.last_receipt:
                status = "RECHECK_REQUIRED"
            else:
                status = "UNRESOLVED"
            reports.append({
                "requirement": req.key, "behavior": req.behavior, "verification_state": status,
                "decision": DECISIONS[status], "current_versions": dict(zip(req.paths, versions)),
                "last_changes": {path: self.last_changes.get(path) for path in req.paths},
                "check": receipt, "last_observed_check": state.last_receipt,
            })
        return reports
