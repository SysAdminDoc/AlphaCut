"""Choosing a processor for the model, and carrying on when the graphics card can't."""
import sys
import types

import numpy as np
import pytest
from PIL import Image

import AlphaCut

GPU, CPU = 'DmlExecutionProvider', 'CPUExecutionProvider'
directml_problem = AlphaCut._directml_problem


class Session:
    """Stands in for ONNX Runtime. *Session.fault* says how the graphics card fails."""
    fault = ''
    opened = []

    def __init__(self, path, sess_options=None, providers=(), enable_fallback=1):
        assert not enable_fallback, "ONNX Runtime's own fallback prints to standard output"
        names = [p[0] if isinstance(p, tuple) else p for p in providers]
        if Session.fault == 'start' and names[0] == GPU:
            raise RuntimeError('no such adapter\nmore detail')
        self.names = [n for n in names if n != GPU] if Session.fault == 'silent' else names
        Session.opened.append(self.names[0])

    def get_providers(self):
        return self.names

    def get_inputs(self):
        return [types.SimpleNamespace(name='input')]

    def run(self, _, feed):
        if Session.fault == 'run' and self.names[0] == GPU:
            raise RuntimeError('out of video memory')
        return [next(iter(feed.values()))[:, :1]]


@pytest.fixture
def engine(monkeypatch):
    log = []
    monkeypatch.setattr(Session, 'fault', '')
    monkeypatch.setattr(Session, 'opened', [])
    monkeypatch.setattr(AlphaCut.ort, 'InferenceSession', Session)
    monkeypatch.setattr(AlphaCut.ort, 'get_available_providers', lambda: [GPU, CPU])
    monkeypatch.setattr(AlphaCut, '_directml_problem', lambda: '')
    made = AlphaCut.AlphaCutEngine('u2net (General Purpose)', log_fn=log.append)
    monkeypatch.setattr(made, '_ensure_model', lambda: 'model.onnx')
    made.lines = log
    return made


@pytest.fixture
def picture():
    ramp = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1))
    return Image.fromarray(np.dstack([ramp] * 3))


def test_working_graphics_card_is_used(engine, picture):
    engine.load()
    engine.predict_mask(picture)
    assert Session.opened == [GPU] and 'GPU' in engine.lines[-1] and not [l for l in engine.lines if 'WARNING' in l]
    assert engine.device == 'DirectML'


@pytest.mark.parametrize('fault,reason', [('start', 'no such adapter'), ('silent', 'graphics driver'), ('run', 'out of video memory')])
def test_failing_graphics_card_hands_over_and_says_why(engine, picture, monkeypatch, capfd, fault, reason):
    engine.load()
    expected = engine.predict_mask(picture).tobytes()
    monkeypatch.setattr(Session, 'fault', fault)
    engine.load()
    assert engine.predict_mask(picture).tobytes() == expected
    warnings = [line for line in engine.lines if 'WARNING' in line]
    assert len(warnings) == 1 and reason in warnings[0] and 'processor' in warnings[0]
    assert Session.opened[-1] == CPU and capfd.readouterr().out == ''


def test_processor_failure_is_not_hidden(engine, picture, monkeypatch):
    monkeypatch.setattr(AlphaCut.ort, 'get_available_providers', lambda: [CPU])
    engine.load()
    monkeypatch.setattr(Session, 'run', lambda *a: (_ for _ in ()).throw(RuntimeError('bad input')))
    with pytest.raises(RuntimeError, match='bad input'):
        engine.predict_mask(picture)


@pytest.fixture
def cuda(monkeypatch):
    """Pretend the CUDA 13 package is installed. Libraries in *found* can load."""
    import ctypes
    found, tried = set(), []

    def load(name, *a, **k):
        tried.append(name)
        if name not in found:
            raise OSError(f'{name} not found')
    info = types.ModuleType('onnxruntime.capi.build_and_package_info')
    info.cuda_version = '13.0'
    monkeypatch.setitem(sys.modules, info.__name__, info)
    monkeypatch.setattr(AlphaCut.ort, 'preload_dlls', lambda: print('Failed to load something'), raising=False)
    monkeypatch.setattr(ctypes, 'CDLL', load)
    monkeypatch.setattr(ctypes, 'WinDLL', load, raising=False)
    AlphaCut._cuda_problem.cache_clear()
    yield found
    AlphaCut._cuda_problem.cache_clear()


CUBLAS = 'cublasLt64_13.dll' if sys.platform == 'win32' else 'libcublasLt.so.13'


def test_cuda_libraries_match_the_installed_package(cuda, capfd):
    cuda.add(CUBLAS)
    assert AlphaCut._runtime_diagnostics(['CUDAExecutionProvider', CPU])['active'] == ['CUDA']
    assert capfd.readouterr().out == ''


def test_missing_cuda_libraries_are_named(cuda, engine):
    report = AlphaCut._runtime_diagnostics(['CUDAExecutionProvider', CPU])
    assert report['active'] == ['CPU'] and CUBLAS in report['notes'][0] and 'CUDA 13' in report['notes'][0]


def test_job_says_why_cuda_is_not_used(cuda, engine, monkeypatch):
    monkeypatch.setattr(AlphaCut.ort, 'get_available_providers', lambda: ['CUDAExecutionProvider', CPU])
    engine.load()
    assert Session.opened == [CPU] and any('WARNING' in line and CUBLAS in line for line in engine.lines)


@pytest.fixture
def windows_directml(monkeypatch):
    """Pretend the runtime has no DirectML of its own, so the one in Windows counts."""
    def use(version):
        monkeypatch.setattr(AlphaCut, '_file_version', lambda path: version)
        real = AlphaCut.os.path.isfile
        monkeypatch.setattr(AlphaCut.os.path, 'isfile', lambda path: False if 'DirectML' in str(path) else real(path))
        monkeypatch.setattr(AlphaCut, '_directml_problem', directml_problem)
        directml_problem.cache_clear()
    yield use
    directml_problem.cache_clear()


def test_old_windows_directml_is_never_loaded(engine, windows_directml):
    windows_directml((1, 8, 0, 0))
    engine.load()
    assert Session.opened == [CPU] and engine.device == 'CPU'
    assert any('WARNING' in line and '1.8.0' in line for line in engine.lines)
    report = AlphaCut._runtime_diagnostics([GPU, CPU])
    assert report['active'] == ['CPU'] and any('1.8.0' in note for note in report['notes'])


def test_current_windows_directml_is_used(engine, windows_directml):
    windows_directml((1, 15, 6, 0))
    engine.load()
    assert Session.opened == [GPU]


def test_mask_is_empty_when_nothing_is_there(engine, picture):
    engine.load()
    engine.config = {**engine.config, 'mean': [0, 0, 0], 'std': [1, 1, 1], 'min_response': 0}
    ghost = engine.predict_mask(picture)
    engine.config['min_response'] = 0.9
    assert engine.predict_mask(picture).tobytes() == ghost.tobytes(), 'a clear subject gives the same mask as before'
    engine.config['std'] = [200, 200, 200]  # the same picture with a strongest response of 0.005
    assert engine.predict_mask(picture).getextrema() == (0, 0)
    assert engine.predict_mask(picture, roi={'x': 0.25, 'y': 0.25, 'w': 0.5, 'h': 0.5}).getextrema() == (0, 0)
    engine.config['min_response'] = 0
    assert engine.predict_mask(picture).getextrema()[1] == 255


@pytest.mark.skipif(sys.platform != 'win32', reason='reads a Windows file version')
def test_file_versions_are_read_from_windows_files():
    assert AlphaCut._file_version(r'C:\Windows\System32\kernel32.dll')[0] == 10
    assert AlphaCut._file_version(__file__) == (0, 0, 0, 0)
