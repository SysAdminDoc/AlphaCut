"""Release dependency discovery must not depend on unrelated installed tools."""
import os
from pathlib import Path
import runpy

import pytest

ROOT = Path(__file__).resolve().parents[1]
HELPERS = runpy.run_path(str(ROOT / 'packaging/windows/build_environment.py'))


def test_build_path_does_not_inherit_foreign_dll_directories(monkeypatch, tmp_path):
    foreign = str(tmp_path / 'unrelated-tools')
    monkeypatch.setenv('PATH', foreign)
    monkeypatch.setenv('SystemRoot', str(tmp_path / 'Windows'))
    assert foreign not in HELPERS['isolated_path']().split(os.pathsep)
    assert str(tmp_path / 'Windows/System32') in HELPERS['isolated_path']().split(os.pathsep)


def test_bundled_dll_must_belong_to_an_approved_build_root(tmp_path):
    approved = tmp_path / 'venv'
    HELPERS['verify_binary_origins']([('Qt.dll', approved / 'Qt.dll', 'BINARY')], [approved])
    with pytest.raises(RuntimeError, match='outside its build environment'):
        HELPERS['verify_binary_origins']([
            ('icuuc.dll', tmp_path / 'unrelated-tools/icuuc.dll', 'BINARY')], [approved])
