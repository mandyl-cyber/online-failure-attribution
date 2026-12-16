import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest


class VerificationShadowFollowTests(unittest.TestCase):
    def test_follow_publication_and_recovery(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "events.jsonl"
            source.touch()
            out = root / "out"
            contract = root / "contract.json"
            path = "/workspace/app.py"
            contract.write_text(json.dumps({"requirements": [{
                "key": "target", "behavior": "Check the target behavior", "paths": [path],
                "checks": [{"command": r"python check\.py", "exit_code": 0,
                            "outcome": "passed", "markers": ["target verified"]}],
            }]}), encoding="utf-8")
            command = [sys.executable, "-m", "segmenter.run_online", "follow", str(source),
                       "--out", str(out), "--poll", "0.01", "--idle", "0.35",
                       "--verification-contract", str(contract)]

            def append(*events):
                with source.open("a", encoding="utf-8") as stream:
                    for event in events:
                        stream.write(json.dumps(event) + "\n")

            def records():
                filename = out / "verification_shadow.jsonl"
                return [json.loads(line) for line in filename.read_text(encoding="utf-8").splitlines()]

            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as process:
                try:
                    deadline = time.monotonic() + 10
                    while not (out / "verification_shadow.jsonl").exists() and process.poll() is None:
                        if time.monotonic() > deadline:
                            self.fail("Follower did not initialize")
                        time.sleep(0.01)
                    append(dict(id=1, source="agent", action="run", args={"command": "python check.py"}),
                           dict(id=2, source="environment", observation="run", cause=1,
                                content="target verified", extras={"exit_code": 0}))
                    _, error = process.communicate(timeout=10)
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.communicate()
                self.assertEqual(process.returncode, 0, error)
            initial = records()
            self.assertEqual(initial[-1]["requirements"][0]["verification_state"], "VERIFIED")
            self.assertFalse(initial[-1]["terminal"])
            append(dict(id=3, source="agent", action="edit", args={"command": "str_replace", "path": path}),
                   dict(id=4, source="environment", observation="edit", cause=3,
                        content=f"The file {path} has been edited."),
                   dict(id=5, source="agent", action="finish", args={}))
            resumed = subprocess.run(command, capture_output=True, text=True, timeout=15)
            self.assertEqual(resumed.returncode, 0, resumed.stderr)
            final = records()
            self.assertEqual(final[:len(initial)], initial)
            self.assertEqual(final[-1]["requirements"][0]["verification_state"], "RECHECK_REQUIRED")
            self.assertTrue(final[-1]["terminal"])
