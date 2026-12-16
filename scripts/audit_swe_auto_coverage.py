"""Audit deterministic verification receipts on natural SWE traces."""
import argparse
import ast
import json
from pathlib import Path, PurePosixPath
import re
import shlex

from scripts.build_swe_verification_blind import read_rows, write_rows

SOURCE = Path("out/long_swe_admission_v3/packets")
OUT = Path("out/swe_auto_coverage_v1")
PROTOCOL = Path("pilot/swe_auto_coverage_v1")
EXIT = re.compile(r"\[Command finished with exit code (-?\d+)\]")
TEST_SCRIPT = re.compile(r"(?:test_|repro)[^/]*\.py$")
PYTHON = re.compile(r"python(?:\d+(?:\.\d+)?)?$")
SATISFIED_DEPENDENCY_RUN = re.compile(
    r"cd (?P<directory>/[\w./-]+) && pip install (?P<package>[\w.-]+)"
    r" && (?P<python>python(?:\d+(?:\.\d+)?)?) (?P<script>[\w./-]+\.py)"
)
FAILURE = re.compile(
    r"(?m)^\s*(?:Traceback \(most recent call last\):|\w*Error:|Error encountered:|An error occurred:|"
    r"(?:nanmin|nanmax) error:|FAILED\b)"
    r"|\binternal error\b", re.I)
PASSED = re.compile(r"(?m)^(?:Success:|Generated .+\.pyi\s*$|All tests passed\b|\s*\d+ passed\b)")
NESTED_RESULT = re.compile(
    r"^(?:Success! Results match\.|Install finished successfully|"
    r"Command failed with return code \d+|FileNotFoundError: .*'conan'|"
    r"(?:/bin/)?sh: \d+: [\w.-]+: not found)\s*$",
    re.MULTILINE,
)


def nested_result_signals(output):
    return [match.group().strip() for match in NESTED_RESULT.finditer(output)]


def reported_command_results(output):
    results = []
    command = None
    for line in output.splitlines():
        if line.startswith("Running command: "):
            command = line.removeprefix("Running command: ")
        elif command:
            match = re.fullmatch(r"Command finished with exit code: (-?\d+)", line)
            if match:
                results.append(dict(command=command, exit_code=int(match[1])))
                command = None
    return results


def observed_output(output, spec):
    if "required_prefix" in spec:
        prefix = spec["required_prefix"]
        return prefix if any(line.startswith(prefix) for line in output.splitlines()) else None
    if "index_sections" in spec:
        sections = {}
        for name in spec["index_sections"]:
            match = re.search(rf"(?m)^{re.escape(name)} map with na_action='ignore':\s*"
                              r"Index\(\[([^\]]*(?:\][^\]]+)*)\], dtype='object'\)", output)
            if match:
                payload = match[1]
                missing = bool(re.search(r"(?:^|,)\s*(?:NaT|<NA>|nan)\s*(?:,|$)", payload))
                sections[name] = {"missing_value_visible": missing}
        return sections or None
    if "table_columns" in spec:
        expected = spec["table_columns"]
        lines = output.splitlines()
        for line, next_line in zip(lines, lines[1:]):
            columns = line.split()
            first_row = next_line.split()
            if (columns and set(expected) <= set(columns)
                    and all(re.fullmatch(r"[A-Za-z_]\w*", col) for col in columns)
                    and len(first_row) == len(columns) + 1
                    and (first_row[0] == "count" or first_row[0].isdecimal())):
                return columns
        return None
    if "equal_period_indexes" in spec:
        matches = re.findall(r"PeriodIndex\((\[[^\]]*\]),\s*dtype='([^']+)'\)", output)
        if len(matches) != 2:
            return None
        try:
            periods = [ast.literal_eval(values) for values, _ in matches]
        except (ValueError, SyntaxError, RecursionError):
            return None
        expected = spec["equal_period_indexes"]
        if periods[0] == periods[1] == expected["values"] and all(
                dtype == expected["dtype"] for _, dtype in matches):
            return {"values": periods[0], "dtype": matches[0][1]}
        return None
    if "caught_exception" in spec:
        name = spec["caught_exception"]
        match = re.search(rf"(?m)^Caught expected {re.escape(name)}: ([^\r\n]+)$", output)
        return {"exception": name, "message": match[1]} if match else None
    if "numeric_output" in spec:
        kind = spec["numeric_output"]
        if kind == "dask_vector":
            match = re.search(r"(?m)^Result: \[([^\]\n]+)\][ \t]*$", output)
            if match:
                try:
                    return [float(value) for value in match[1].split()]
                except ValueError:
                    return None
        if kind == "torch_differences":
            match = re.search(r"(?m)^Weight Differences Sent: (\{[^\n]+\})[ \t]*$", output)
            if match:
                value = re.sub(r"\btensor\((\[[^\[\]\n]*\])\)", r"\1", match[1])
                try:
                    data = ast.literal_eval(value)
                except (ValueError, SyntaxError, RecursionError):
                    return None
                if isinstance(data, dict) and data and all(
                        isinstance(key, str) and isinstance(tensor, list) and tensor
                        and all(type(number) in (int, float) for number in tensor)
                        for key, tensor in data.items()):
                    return data
        return None
    if "exact_line" in spec:
        return spec["exact_line"] if spec["exact_line"] in output.splitlines() else None
    if "json_equals" in spec:
        decoder = json.JSONDecoder()
        for match in re.finditer(r"(?m)^\{", output):
            try:
                value, _ = decoder.raw_decode(output[match.start():])
            except ValueError:
                continue
            if value == spec["json_equals"]:
                return value
        return None
    expected = spec["series_rows"]
    rows = re.findall(r"(?m)^\s*(\d+)[ \t]+([^\n]+?)\s*$", output)
    if [list(row) for row in rows] == expected and re.search(r"(?m)^dtype: string\s*$", output):
        return rows
    return None


def required_check_results(output, version, checks):
    results = {}
    for check in checks:
        state = "unknown"
        if any(marker in output for marker in check.get("failure_markers", [])):
            state = "failed"
        elif (version and len(version) == 2 and all(
                fragment in version[0] for fragment in check["script_fragments"])
              and all(marker in output for marker in check["required_output"])):
            state = "supported"
        results[check["id"]] = state
    return results


def invoked_assertion(source, expected):
    try:
        body = ast.parse(source).body
    except (SyntaxError, ValueError, RecursionError):
        return False
    routines = {node.name: node for node in body if isinstance(node, ast.FunctionDef)}
    for node in body:
        if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
            continue
        call = node.value
        if not isinstance(call.func, ast.Name) or call.args or call.keywords:
            continue
        routine = routines.get(call.func.id)
        if routine is None or not all(
                isinstance(item, ast.Name) and item.id == "mock_aws" for item in routine.decorator_list):
            continue
        for statement in routine.body:
            if isinstance(statement, ast.Assert) and ast.unparse(statement.test) == expected:
                return True
            if not isinstance(statement, (ast.Assign, ast.Expr, ast.Assert)):
                break
    return False


def command_parts(command):
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars="&|;<>")
        lexer.whitespace_split = True
        lexer.commenters = ""
        args = list(lexer)
    except ValueError:
        return None, []
    directory = None
    if len(args) >= 4 and args[0] == "cd" and args[2] == "&&":
        directory = PurePosixPath(args[1])
        args = args[3:]
    if not args or any(arg in {"&&", "||", ";", "|", ">", ">>", "<", "<<"} for arg in args):
        return None, []
    return directory, args


def invocation(command):
    _, args = command_parts(command)
    if not args:
        return None
    entry = PurePosixPath(args[0]).name
    if PYTHON.fullmatch(entry):
        if len(args) >= 3 and args[1] == "-m":
            entry, args = args[2], args[3:]
        elif len(args) >= 2 and args[1].endswith("/mypy/__main__.py"):
            entry, args = "mypy", args[2:]
        elif len(args) >= 2 and args[1].endswith("/mypy/stubgen.py"):
            entry, args = "stubgen", args[2:]
        elif len(args) >= 2 and TEST_SCRIPT.fullmatch(PurePosixPath(args[1]).name):
            return "python_script", (PurePosixPath(args[1]).name,)
        else:
            return None
    else:
        args = args[1:]
    if entry not in {"mypy", "mypy.stubgen", "stubgen", "pytest"}:
        return None
    return entry.removeprefix("mypy."), tuple(PurePosixPath(arg).name for arg in args
                                               if not arg.startswith("-") and arg.endswith(".py"))


def remember_script(step, scripts):
    arguments = step.get("arguments")
    if not isinstance(arguments, dict):
        return
    command = arguments.get("command", "")
    path = arguments.get("path")
    output = step.get("observation") or ""
    if step["tool"] == "execute_bash":
        directory, args = command_parts(command)
        script = script_path(directory, args)
        dependency_run = SATISFIED_DEPENDENCY_RUN.fullmatch(command)
        if dependency_run and script is None:
            package = re.escape(dependency_run["package"])
            satisfied = re.search(rf"(?m)^Requirement already satisfied: {package} in ", output)
            installation = re.search(r"(?m)^(?:Collecting |Installing collected packages:|Successfully installed )", output)
            if satisfied and not installation and EXIT.findall(output) == ["0"]:
                script = script_path(PurePosixPath(dependency_run["directory"]),
                                     [dependency_run["python"], dependency_run["script"]])
        for known in list(scripts):
            if known != script and PurePosixPath(known).name in command:
                del scripts[known]
        return
    if step["tool"] != "str_replace_editor" or not isinstance(path, str) or not path.endswith(".py"):
        return
    if command == "create" and f"File created successfully at: {path}" in output:
        source = arguments.get("file_text")
        if isinstance(source, str):
            scripts[path] = (source, [step["step_id"]])
    elif f"The file {path} has been edited." in output or command == "undo_edit":
        previous = scripts.pop(path, None)
        old, new = arguments.get("old_str"), arguments.get("new_str")
        numbered = re.findall(r"(?m)^[ \t]*(\d+)\t([^\r\n]*)", output)
        line = arguments.get("insert_line")
        if (command == "str_replace" and previous and isinstance(old, str) and old
                and isinstance(new, str) and previous[0].count(old) == 1):
            scripts[path] = (previous[0].replace(old, new, 1), [*previous[1], step["step_id"]],
                             *previous[2:])
        elif command == "insert" and previous and isinstance(new, str) and type(line) is int:
            lines = previous[0].splitlines()
            added = new.split("\n")
            if 0 <= line <= len(lines) and added:
                rebuilt = [*lines[:line], *added, *lines[line:]]
                observed = {int(number): content for number, content in numbered}
                if (all(observed.get(number) == rebuilt[number - 1]
                        for number in range(line + 1, line + len(added) + 1))
                        and all(1 <= number <= len(rebuilt) and rebuilt[number - 1] == content
                                for number, content in observed.items())):
                    scripts[path] = ("\n".join(rebuilt) + "\n", [*previous[1], step["step_id"]],
                                     *previous[2:])
        elif command == "str_replace" and isinstance(new, str):
            if numbered and [int(number) for number, _ in numbered] == list(range(1, len(numbered) + 1)):
                snapshot = "\n".join(line for _, line in numbered)
                if snapshot.rstrip() == new.rstrip():
                    scripts[path] = (snapshot, [step["step_id"]], "observed_prefix")


def script_path(directory, args):
    if len(args) != 2 or not PYTHON.fullmatch(PurePosixPath(args[0]).name) or not args[1].endswith(".py"):
        return None
    path = PurePosixPath(args[1])
    if path.is_absolute():
        return str(path)
    return str(directory / path) if directory is not None and directory.is_absolute() else None


def static_script(source):
    try:
        tree = ast.parse(source)
    except (ValueError, SyntaxError, RecursionError):
        return None, False
    subprocess_calls = [node for node in ast.walk(tree)
                        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and isinstance(node.func.value, ast.Name) and node.func.value.id == "subprocess"
                        and node.func.attr == "run"]
    inner = None
    if len(subprocess_calls) == 1 and subprocess_calls[0].args:
        arg = subprocess_calls[0].args[0]
        if isinstance(arg, (ast.List, ast.Tuple)) and arg.elts and all(
                isinstance(item, ast.Constant) and isinstance(item.value, str) for item in arg.elts):
            inner = invocation(shlex.join(item.value for item in arg.elts))
    assertion = bool(tree.body) and isinstance(tree.body[-1], ast.Assert) and isinstance(
        tree.body[-1].test, ast.Compare) and all(
        isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.Assert))
        for node in tree.body)
    return inner, assertion


def qualified_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = qualified_name(node.value)
        return f"{parent}.{node.attr}" if parent else None
    return None


def assertion_fields(source):
    """Collect compared attributes from assertions in an observed direct test routine."""
    try:
        body = ast.parse(source).body
    except (SyntaxError, ValueError, RecursionError):
        return []
    definitions = {node.name: node for node in body if isinstance(node, ast.FunctionDef)}
    invoked = [node.value.func.id for node in body
               if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
               and isinstance(node.value.func, ast.Name) and node.value.func.id in definitions
               and not node.value.args and not node.value.keywords]
    statements = [*body, *(item for name in invoked for item in definitions[name].body)]
    fields = set()
    for node in statements:
        if isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare):
            for expression in (node.test.left, *node.test.comparators):
                if isinstance(expression, ast.Attribute):
                    name = qualified_name(expression)
                    if name:
                        fields.add(name)
    return sorted(fields)


def concat_input_scope(source):
    """Resolve literal keys and constructor names of a direct ConcatItemsD call."""
    try:
        body = ast.parse(source).body
    except (SyntaxError, ValueError, RecursionError):
        return None
    values = {}
    for node in body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if not isinstance(node, ast.Assign) or len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            return None
        value = node.value
        if (isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
                and len(value.args) == 1 and isinstance(value.args[0], ast.Name) and not value.keywords):
            transform = values.get(value.func.id)
            data = values.get(value.args[0].id)
            if (isinstance(transform, ast.Call) and qualified_name(transform.func) == "ConcatItemsD"
                    and isinstance(data, ast.Dict)):
                keys = next((item.value for item in transform.keywords if item.arg == "keys"), None)
                if not isinstance(keys, (ast.List, ast.Tuple)) or not all(
                        isinstance(key, ast.Constant) and isinstance(key.value, str) for key in keys.elts):
                    return None
                if not all(isinstance(key, ast.Constant) and isinstance(key.value, str)
                           and isinstance(item, ast.Call) for key, item in zip(data.keys, data.values)):
                    return None
                types = {key.value: qualified_name(item.func) for key, item in zip(data.keys, data.values)}
                selected = [key.value for key in keys.elts]
                if not selected or not all(types.get(key) for key in selected):
                    return None
                return dict(operation="ConcatItemsD", inputs=[dict(key=key, constructor=types[key])
                                                              for key in selected])
        values[node.targets[0].id] = value
    return None


def extract(step, scripts=None):
    arguments = step.get("arguments")
    if step["tool"] != "execute_bash" or not isinstance(arguments, dict):
        return None
    command = arguments.get("command", "")
    parsed = invocation(command)
    observation = step.get("observation") or ""
    clean = re.sub(r"\x1b\[[0-9;]*m", "", observation).replace("\r", "")
    if parsed is None and re.fullmatch(r"cd /[\w./-]+ && dvc repro && dvc status", command):
        status_reported = re.search(r"(?:^|[\r\n])[ \t]*Data and pipelines are up to date\."
                                   r"(?=[\r\n]|\[Python Interpreter:|$)",
                                   re.sub(r"\x1b\[[0-9;]*m", "", observation))
        exit_codes = EXIT.findall(clean)
        if status_reported and exit_codes == ["0"]:
            return dict(step=step["step_id"], entry="dvc", targets=("status",), outcome="success",
                        exit_code=0, script_version_steps=[],
                        status_output="Data and pipelines are up to date.")
    if parsed is None:
        return None
    entry, targets = parsed
    output = clean
    lines = output.removeprefix("OBSERVATION:\n").splitlines()
    if lines and lines[0].strip() == command.strip():
        lines.pop(0)
    output = re.sub(r"\[Python Interpreter: [^\n]*\]", "", "\n".join(lines))
    match = EXIT.search(output)
    exit_code = int(match[1]) if match else None
    diagnostics = re.findall(r"(?m)^.+:\s*error:.*?\[([\w-]+)\]\s*$", output)
    revealed_types = re.findall(r'(?m)^.+:\s*note: Revealed type is "([^"\n]+)"\s*$', output)
    signals = nested_result_signals(output) if entry == "python_script" else []
    inner_commands = reported_command_results(output) if entry == "python_script" else []
    nested_failed = any(signal.startswith(("Command failed", "FileNotFoundError"))
                        or signal.endswith(": not found") for signal in signals)
    if "Command timed out" in output:
        outcome = "timeout"
    elif FAILURE.search(output) or nested_failed:
        outcome = "failure"
    elif entry == "mypy" and diagnostics and exit_code == 1:
        outcome = "diagnostic"
    elif (entry == "mypy" and revealed_types and exit_code in {0, 1}
          and not re.search(r"(?m)^.+:\s*error:", output)):
        outcome = "diagnostic"
    elif exit_code is not None and exit_code != 0:
        outcome = "failure"
    elif exit_code == 0 and (PASSED.search(output) or signals):
        outcome = "success"
    elif exit_code == 0:
        outcome = "exit_zero_only"
    else:
        outcome = "unknown"
    version_steps = []
    input_scope = None
    checked_fields = []
    if entry == "python_script" and scripts:
        directory, args = command_parts(command)
        version = scripts.get(script_path(directory, args))
        if version:
            input_scope = concat_input_scope(version[0])
            inner, assertion = static_script(version[0]) if len(version) == 2 else (None, False)
            if len(version) == 2:
                checked_fields = assertion_fields(version[0])
                if checked_fields:
                    version_steps = version[1]
            if input_scope is not None:
                version_steps = version[1]
                input_scope["returned_tensor"] = bool(re.search(
                    r"(?m)^Concatenated Result:\s*\ntensor\(", output))
            if inner is not None:
                entry, targets = inner
                version_steps = version[1]
            elif assertion and outcome == "exit_zero_only":
                outcome = "success"
                version_steps = version[1]
    return dict(step=step["step_id"], entry=entry, targets=targets, outcome=outcome,
                diagnostics=diagnostics, exit_code=exit_code, script_version_steps=version_steps,
                input_scope=input_scope, checked_fields=checked_fields, nested_signals=signals,
                revealed_types=revealed_types, inner_commands=inner_commands)


def coverage(checks, requirement, last_edit=None):
    matches = [row for row in checks if row["entry"] == requirement["entry"]
               and requirement["target"] in row["targets"]]
    if not matches:
        return dict(state="missing", evidence_steps=[])
    last = matches[-1]
    if last_edit is not None and last_edit > last["step"] and last["outcome"] in {
            "success", "diagnostic"}:
        return dict(state="insufficient", evidence_steps=[last["step"], last_edit],
                    reason="edit_after_verification")
    if last.get("required_checks") and last["outcome"] != "failure" and any(
            value != "supported" for value in last["required_checks"].values()):
        return dict(state="insufficient", evidence_steps=[*last["script_version_steps"], last["step"]],
                    required_checks=last["required_checks"])
    if last.get("required_output_mismatch"):
        return dict(state="failed", evidence_steps=[*last["script_version_steps"], last["step"]],
                    required_output_mismatch=last["required_output_mismatch"])
    if requirement.get("required_failed_commands"):
        failed = {row["command"]: row["exit_code"] for row in last["inner_commands"]
                  if row["exit_code"] != 0}
        required = requirement["required_failed_commands"]
        if all(command in failed for command in required):
            return dict(state="failed", evidence_steps=[last["step"]],
                        failed_required_commands={command: failed[command] for command in required})
    if requirement.get("require_verified_scope") and last["outcome"] == "success":
        return dict(state="insufficient", evidence_steps=[last["step"]],
                    reason="observed_success_scope_unverified")
    if "required_checked_fields" in requirement:
        fields = last["checked_fields"]
        if not fields or not set(requirement["required_checked_fields"]) <= set(fields):
            return dict(state="insufficient", evidence_steps=[*last["script_version_steps"], last["step"]],
                        checked_fields=fields)
    if "required_constructors" in requirement:
        scope = last["input_scope"]
        constructors = {item["constructor"] for item in scope["inputs"]} if scope else set()
        required = set(requirement["required_constructors"])
        state = ("insufficient" if scope is None else "scope_gap" if not required <= constructors
                 else "supported" if scope["returned_tensor"] and last["outcome"] == "exit_zero_only"
                 else "failed" if last["outcome"] in {"failure", "timeout"} else "insufficient")
        return dict(state=state, evidence_steps=[*last["script_version_steps"], last["step"]],
                    missing_constructors=sorted(required - constructors) if scope else None)
    if "diagnostic" in requirement:
        supported = last["outcome"] == "diagnostic" and requirement["diagnostic"] in last["diagnostics"]
    else:
        supported = last["outcome"] == "success"
    state = "supported" if supported else (
        "failed" if last["outcome"] in {"failure", "timeout", "diagnostic"} else "insufficient")
    return dict(state=state, evidence_steps=[*last["script_version_steps"], last["step"]])


def production_edit(step):
    arguments = step.get("arguments")
    if step["tool"] != "str_replace_editor" or not isinstance(arguments, dict):
        return False
    path = arguments.get("path")
    if not isinstance(path, str) or not path.endswith(".py"):
        return False
    parts = PurePosixPath(path).parts[:-1]
    roots = {"pandas", "dask", "dvc", "mypy", "moto", "conan", "conans", "monai", "hydra", "modin", "pydantic"}
    observation = step.get("observation") or ""
    return (not {"tests", "test"}.intersection(parts) and bool(roots.intersection(parts))
            and (f"The file {path} has been edited." in observation
                 or f"File created successfully at: {path}" in observation))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--source", type=Path, default=SOURCE)
    args = parser.parse_args()
    runs = []
    for task in read_rows(args.protocol / "requirements.jsonl"):
        steps = read_rows(args.source / task["case"] / task.get("role", "") / "steps.jsonl")
        checks = []
        scripts = {}
        terminal = None
        last_edit = None
        for step in steps:
            if step["record_kind"] == "terminal_control":
                terminal = dict(step=step["step_id"], **coverage(checks, task, last_edit))
            receipt = extract(step, scripts)
            if receipt is not None:
                matches_target = task["target"] in receipt["targets"]
                reported = task.get("reported_outcome")
                reported_prefix = task.get("reported_outcome_prefix", {})
                spec = task.get("expected_output")
                if matches_target and task.get("required_checks"):
                    command = step["arguments"]["command"]
                    version = scripts.get(script_path(*command_parts(command)))
                    observation = step.get("observation") or ""
                    checks_state = required_check_results(observation, version, task["required_checks"])
                    receipt["required_checks"] = checks_state
                    if "failed" in checks_state.values():
                        receipt["outcome"] = "failure"
                    elif (all(state == "supported" for state in checks_state.values())
                          and receipt["outcome"] == "exit_zero_only"):
                        receipt["outcome"] = "success"
                        receipt["script_version_steps"] = version[1]
                warning = task.get("warning_marker")
                if warning and matches_target and receipt["outcome"] == "exit_zero_only":
                    if warning in (step.get("observation") or ""):
                        receipt.update(outcome="failure", warning_status="observed")
                    else:
                        version = scripts.get(script_path(*command_parts(step["arguments"]["command"])))
                        filters = ("simplefilter", "filterwarnings")
                        if version and any(name in version[0] for name in filters):
                            receipt.update(warning_status="filtered_or_modified",
                                           script_version_steps=version[1])
                        else:
                            receipt["warning_status"] = "absent_unverified"
                if (reported or reported_prefix or spec) and matches_target and receipt["outcome"] == "exit_zero_only":
                    command = step["arguments"]["command"]
                    version = scripts.get(script_path(*command_parts(command)))
                    output = re.sub(r"\[Python Interpreter: [^\n]*\]", "",
                                    (step.get("observation") or "").replace("\r", ""))
                    output = "\n".join(line for line in output.splitlines() if line.strip() != command.strip())
                    if reported or reported_prefix:
                        observed = {label: marker for label, marker in (reported or {}).items()
                                    if marker in output.splitlines()}
                        observed.update({label: prefix for label, prefix in reported_prefix.items()
                                         if any(line.startswith(prefix) for line in output.splitlines())})
                        if len(observed) == 1:
                            receipt["outcome"], receipt["reported_outcome"] = next(iter(observed.items()))
                    matched = None
                    if spec and "assertion" in spec:
                        if version and len(version) == 2 and invoked_assertion(version[0], spec["assertion"]):
                            matched = spec["assertion"]
                    elif spec:
                        matched = observed_output(output, spec)
                    if matched is not None:
                        receipt["matched_output"] = matched
                        fragments = spec.get("script_fragments")
                        if (fragments and version and len(version) == 2 and all(
                                fragment in version[0] for fragment in fragments)):
                            receipt["script_version_steps"] = version[1]
                            if "table_columns" in spec and matched != spec["table_columns"]:
                                receipt["outcome"] = "failure"
                                receipt["required_output_mismatch"] = dict(
                                    expected=spec["table_columns"], observed=matched)
                            else:
                                receipt["outcome"] = "success"
                        elif task.get("require_verified_scope") and "numeric_output" in spec:
                            receipt["outcome"] = "success"
                        elif "index_sections" in spec and version and len(version) == 2:
                            receipt["outcome"] = "success"
                            receipt["script_version_steps"] = version[1]
                            receipt["required_checks"] = {
                                name: "supported" if matched.get(name, {}).get("missing_value_visible")
                                else "unknown" for name in spec["index_sections"]
                            }
                checks.append(receipt)
            remember_script(step, scripts)
            if production_edit(step):
                last_edit = step["step_id"]
        runs.append(dict(id=task["id"], checks=checks, terminal=terminal))
    write_rows(args.out / "extracted.jsonl", runs)
    expected = read_rows(args.protocol / "reference_checks.jsonl")
    lookup = {(run["id"], row["step"]): row for run in runs for row in run["checks"]}
    selected = []
    for ref in expected:
        actual = lookup.get((ref["id"], ref["step"]))
        selected.append(dict(reference=ref, actual=actual, exact=actual is not None
                             and all(actual[key] == ref[key] for key in ("entry", "outcome"))
                             and ref["target"] in actual["targets"]))
    report = dict(exact=sum(row["exact"] for row in selected), total=len(selected), checks=selected,
                  terminals={row["id"]: row["terminal"] for row in runs})
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report["exact"], "/", report["total"], report["terminals"])


if __name__ == "__main__":
    main()
