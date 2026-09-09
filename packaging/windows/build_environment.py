"""Keep unrelated software on PATH out of Windows release bundles."""
import os
from pathlib import Path
import sys


def build_roots():
    return [Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve(),
            Path(os.environ['SystemRoot']).resolve()]


def isolated_path():
    environment, interpreter, windows = build_roots()
    return os.pathsep.join(str(path) for path in (
        environment, environment / 'Scripts', interpreter,
        windows / 'System32', windows))


def verify_binary_origins(binaries, roots=None):
    roots = build_roots() if roots is None else [Path(root).resolve() for root in roots]
    unexpected = [str(source) for _, source, _ in binaries
                  if not any(Path(source).resolve().is_relative_to(root) for root in roots)]
    if unexpected:
        raise RuntimeError('Release contains libraries from outside its build environment:\n'
                           + '\n'.join(sorted(set(unexpected))))
