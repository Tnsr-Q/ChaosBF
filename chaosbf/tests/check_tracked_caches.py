#!/usr/bin/env python3
"""Reject tracked Python cache files without inspecting generated working-tree files."""

import subprocess
import sys

result = subprocess.run(["git", "ls-files", "-z"], check=True, stdout=subprocess.PIPE)
paths = result.stdout.split(b"\0")
caches = [path.decode("utf-8", errors="backslashreplace") for path in paths if path and (
    b"__pycache__" in path.split(b"/") or path.lower().endswith((b".pyc", b".pyo"))
)]
if caches:
    print("Tracked Python caches:", *caches, sep="\n", file=sys.stderr)
    sys.exit(1)
print("No tracked Python caches.")
