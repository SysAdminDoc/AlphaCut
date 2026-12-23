"""Exports carry BT.709 tags and hold the source's colors."""
import json
import subprocess

import numpy as np
import pytest

import AlphaCut
from tests.test_generated_media_cli import FakeEngine

RED = (198, 29, 30)


@pytest.fixture
def swatch(monkeypatch, tmp_path):
    ffmpeg = AlphaCut.find_ffmpeg()
    if not ffmpeg or not AlphaCut.find_ffprobe():
        pytest.skip('ffmpeg not available')
    monkeypatch.setattr(AlphaCut, 'get_engine', lambda *a, **k: FakeEngine())
    monkeypatch.setattr(AlphaCut, 'APP_DIR', str(tmp_path / 'app'))

    def make(matrix='bt709', size='64x64', tagged=True, color=RED):
        path = tmp_path / 'source.mp4'
        tags = f',setparams=color_primaries={matrix}:color_trc={matrix}:colorspace={matrix}' if tagged else \
            ',setparams=color_primaries=unknown:color_trc=unknown:colorspace=unknown'
        subprocess.run([
            ffmpeg, '-y', '-v', 'error', '-f', 'lavfi', '-i', 'color=0x%02x%02x%02x:s=%s:r=2:d=0.5' % (*color, size),
            '-vf', f'format=gbrp,scale=out_color_matrix={matrix}:out_range=tv,format=yuv444p{tags}',
            '-c:v', 'libx264', '-qp', '0', str(path)], check=True, capture_output=True)
        return path
    return make


def _export(source, tmp_path, fmt, *extra):
    args = AlphaCut.build_parser().parse_args(
        ['-i', str(source), '-o', str(tmp_path / 'out.mp4'), '-f', fmt, '-y', *extra])
    args.audio = False
    AlphaCut.run_cli(args)
    return next(p for p in tmp_path.glob('out.*'))


def _center(path):
    raw = subprocess.run([AlphaCut.find_ffmpeg(), '-v', 'error', '-i', str(path), '-frames:v', '1',
                          '-vf', 'scale=flags=accurate_rnd+full_chroma_int',
                          '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], check=True, capture_output=True).stdout
    size = _probe(path)
    return np.frombuffer(raw, np.uint8).reshape(size['height'], size['width'], 3)[size['height'] // 2, size['width'] // 2]


def _probe(path):
    out = subprocess.run([AlphaCut.find_ffprobe(), '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                          'stream=width,height,color_space,color_primaries,color_transfer,color_range', '-of', 'json',
                          str(path)], check=True, capture_output=True, text=True).stdout
    return json.loads(out)['streams'][0]


def _close(actual, expected, limit=3):
    return np.abs(np.asarray(actual, int) - np.asarray(expected, int)).max() <= limit


@pytest.mark.parametrize('fmt', ['prores', 'webm', 'mp4', 'hevc'])
def test_bt709_source_keeps_its_color_and_gets_tags(swatch, tmp_path, fmt):
    out = _export(swatch(), tmp_path, fmt)
    tags = _probe(out)
    assert [tags.get(k) for k in ('color_space', 'color_primaries', 'color_transfer')] == ['bt709'] * 3
    assert _close(_center(out), RED), _center(out)


def test_bt601_source_keeps_its_color(swatch, tmp_path):
    out = _export(swatch('smpte170m'), tmp_path, 'prores')
    assert _close(_center(out), RED), _center(out)


def test_untagged_hd_is_read_as_bt709(swatch, tmp_path):
    out = _export(swatch(size='1280x720', tagged=False), tmp_path, 'prores', '--max-res', '64')
    assert _close(_center(out), RED), _center(out)


def test_matte_levels_reach_black_and_white(swatch, tmp_path):
    assert _close(_center(_export(swatch(), tmp_path, 'matte')), (255, 255, 255))


def test_green_screen_is_pure_green(swatch, tmp_path, monkeypatch):
    from PIL import Image
    monkeypatch.setattr(FakeEngine, 'predict_mask', lambda self, img, roi=None: Image.new('L', img.size, 0))
    assert _close(_center(_export(swatch(), tmp_path, 'greenscreen')), (0, 255, 0))


@pytest.mark.parametrize('matrix', ['bt709', 'smpte170m'])
def test_chroma_key_keeps_the_subject_color(swatch, tmp_path, matrix):
    results, errors = [], []
    worker = AlphaCut.ProcessingWorker(str(swatch(matrix)), str(tmp_path / 'keyed.mov'), 'any', 'prores', 0,
                                       keep_audio=False, chroma={'color': 'green', 'key': (0, 250, 0)})
    worker.finished.connect(results.append)
    worker.error.connect(errors.append)
    worker.run()
    assert errors == []
    assert _probe(results[0])['color_space'] == 'bt709'
    assert _close(_center(results[0]), RED), _center(results[0])
