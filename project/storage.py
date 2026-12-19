"""Record portable command lines and paths for experiment outputs."""

import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def repo_path(path):
    return os.path.relpath(os.path.abspath(path), ROOT)


def provenance():
    """Record the invoking script and arguments relative to the repository."""
    args = []
    for arg in sys.argv:
        prefix, sep, value = arg.partition('=') if arg.startswith('--') else ('', '', arg)
        args.append(prefix + sep + (repo_path(value) if os.path.isabs(value) else value))
    git = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True,
                         capture_output=True)
    return dict(command=shlex.join(['python', *args]), git_commit=git.stdout.strip() or None)
