#!/usr/bin/env python3
"""Regression checks for the installed app and its documented entry points."""
import ast
import builtins
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def gui_report(tmp_path_factory):
    profile = tmp_path_factory.mktemp('alphacut-gui')
    report = profile / 'report.json'
    env = dict(os.environ, USERPROFILE=str(profile), QT_QPA_PLATFORM='offscreen')
    result = subprocess.run([sys.executable, str(ROOT / 'tests/gui_probe.py'), str(report)],
                            cwd=ROOT, env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(report.read_text(encoding='utf-8'))


def test_application_icon_decodes_at_small_and_large_sizes(gui_report):
    assert gui_report['iconValid'], 'Application icon must decode, not silently disappear'
    for size in (16, 32, 64, 256):
        assert gui_report['iconSizes'][str(size)] == size


def test_windows_spec_contains_registry_locale_and_icon():
    source = (ROOT / 'AlphaCut-windows.spec').read_text(encoding='utf-8')
    tree = ast.parse(source)
    values = {node.value for node in ast.walk(tree)
              if isinstance(node, ast.Constant) and isinstance(node.value, str)}
    assert {'models.json', 'locale_template.json', 'assets/brand/alphacut.ico'} <= values


def test_missing_dependency_never_launches_a_package_manager(monkeypatch, capsys):
    import AlphaCut
    real_import = builtins.__import__

    def missing_numpy(name, *args, **kwargs):
        if name == 'numpy':
            raise ImportError('Missing test dependency')
        return real_import(name, *args, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError('Startup must not install, remove or restart software')

    monkeypatch.setattr(builtins, '__import__', missing_numpy)
    monkeypatch.setattr(subprocess, 'run', forbidden)
    monkeypatch.setattr(subprocess, 'check_call', forbidden)
    with pytest.raises(SystemExit) as error:
        AlphaCut._bootstrap()
    assert error.value.code == 1
    assert 'requirements' in capsys.readouterr().err


def test_help_is_detected_as_cli_before_imports(monkeypatch):
    import AlphaCut
    for flag in ('--help', '-h', '--version', '--runtime-info'):
        monkeypatch.setattr(AlphaCut.sys, 'argv', ['AlphaCut.py', flag])
        assert AlphaCut._is_cli_mode()


def test_preview_uses_available_vertical_space(gui_report):
    assert gui_report['previewHeight'] >= gui_report['groupHeight'] * 0.55


def test_preview_and_toolbar_do_not_overlap_at_minimum_size(gui_report):
    assert gui_report['previewBottom'] < gui_report['toolbarTop']


def test_processing_action_stays_visible_at_minimum_size(gui_report):
    assert gui_report['actionsVisible']


def test_image_mode_hides_video_export_options(gui_report):
    assert gui_report['videoOptionsHiddenForImage']


def test_window_background_is_opaque_on_light_readme_surfaces(gui_report):
    assert gui_report['backgroundAlpha'] == 255


def test_source_version_matches_readme():
    import AlphaCut
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    assert f'version-{AlphaCut.__version__}-' in readme
