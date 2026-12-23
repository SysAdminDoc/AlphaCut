"""Cutouts keep true edge color, and every entry point composites the same way."""
import io
import sys

import numpy as np
import pytest
from PIL import Image

import AlphaCut
from AlphaCut import AlphaCutEngine

COLOR = (200, 150, 100)


class SoftEngine:
    """Half-transparent on the left column, clear on the right, solid between."""
    mask_values = (128, 255, 255, 0)

    def reset_temporal(self):
        pass

    def predict_mask(self, img, roi=None):
        row = Image.new('L', (4, 1))
        row.putdata(self.mask_values)
        return row.resize(img.size, Image.Resampling.NEAREST)

    def refine_mask(self, mask, *args):
        return mask


@pytest.fixture
def soft(monkeypatch, tmp_path):
    monkeypatch.setattr(AlphaCut, 'get_engine', lambda *a, **k: SoftEngine())
    monkeypatch.setattr(AlphaCut, 'APP_DIR', str(tmp_path / 'app'))


def _args(source, output, *extra):
    args = AlphaCut.build_parser().parse_args(['-i', str(source), '-o', str(output), '-y', *extra])
    args.audio = False
    return args


def test_soft_edges_keep_the_source_color_and_removed_pixels_are_blank():
    img = Image.new('RGB', (4, 4), COLOR)
    out = AlphaCutEngine.cut_out(img, SoftEngine().predict_mask(img))
    assert out.getpixel((0, 0)) == (*COLOR, 128)
    assert out.getpixel((1, 0)) == (*COLOR, 255)
    assert out.getpixel((3, 0)) == (0, 0, 0, 0)


def test_transparency_already_in_the_source_is_kept():
    img = Image.new('RGBA', (4, 4), (*COLOR, 128))
    img.putpixel((1, 0), (*COLOR, 0))
    result, _ = AlphaCutEngine.render(img, SoftEngine().predict_mask(img), spill=50)
    assert result.getpixel((1, 0))[3] == 0
    assert result.getpixel((2, 0))[3] == 128
    assert result.getpixel((0, 0))[3] == 64


def test_soft_edge_blends_correctly_on_a_background():
    img = Image.new('RGB', (4, 4), COLOR)
    result, _ = AlphaCutEngine.render(img, SoftEngine().predict_mask(img), bg_color=(255, 255, 255))
    assert result.getpixel((0, 0)) == (227, 202, 177, 255)


def test_formats_without_alpha_flatten_on_black():
    img = Image.new('RGB', (4, 4), COLOR)
    result, _ = AlphaCutEngine.render(img, SoftEngine().predict_mask(img), flatten=(0, 0, 0))
    assert result.getpixel((3, 0)) == (0, 0, 0, 255)
    assert result.getpixel((0, 0)) == (100, 75, 50, 255)


def test_window_command_line_and_pipe_give_the_same_pixels(soft, tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    source = tmp_path / 'in.png'
    Image.fromarray(rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)).save(source)
    options = dict(shadow_strength=60, invert_mask=True, spill_strength=40)

    AlphaCut.ImageProcessWorker(str(source), str(tmp_path / 'gui.png'), 'any', **options).run()
    AlphaCut._cli_process_image(str(source), str(tmp_path / 'cli.png'), 'any',
                                _args(source, tmp_path / 'cli.png', '--shadow', '60', '--invert', '--spill', '40'),
                                None, log_fn=lambda *_: None)

    raw = Image.open(source).tobytes()

    class Decoder:
        stdout = io.BytesIO(raw)
        def terminate(self): pass
        def wait(self): pass

    class Out:
        buffer = io.BytesIO()
        def write(self, *_): pass
        def flush(self): pass

    monkeypatch.setattr(AlphaCut, 'find_ffmpeg', lambda: 'ffmpeg')
    monkeypatch.setattr(AlphaCut, 'get_video_info', lambda p: {'width': 16, 'height': 16, 'fps': 1.0})
    monkeypatch.setattr(AlphaCut, '_open_pipe_decoder', lambda cmd: Decoder())
    monkeypatch.setattr(sys, 'stdout', Out())
    AlphaCut.run_pipe(_args(source, 'unused', '--shadow', '60', '--invert', '--spill', '40', '--pipe'))
    piped = Out.buffer.getvalue()

    gui = Image.open(tmp_path / 'gui.png')
    assert gui.mode == 'RGBA'
    assert gui.tobytes() == Image.open(tmp_path / 'cli.png').tobytes() == piped


@pytest.mark.parametrize('fmt,ext,alpha', [('prores', 'mov', True), ('webm', 'webm', True), ('mp4', 'mp4', False)])
def test_video_exports_store_true_edges_and_hide_the_background(soft, tmp_path, fmt, ext, alpha):
    ffmpeg = AlphaCut.find_ffmpeg()
    if not ffmpeg:
        pytest.skip('ffmpeg not available')
    import subprocess
    source, output = tmp_path / 'in.mkv', tmp_path / f'out.{ext}'
    subprocess.run([ffmpeg, '-y', '-v', 'error', '-f', 'lavfi', '-i', 'color=0xC89664:s=64x64:r=2:d=1',
                    '-c:v', 'ffv1', '-pix_fmt', 'bgr0', str(source)], check=True, capture_output=True)
    AlphaCut.run_cli(_args(source, output, '-f', fmt))
    decoder = ['-c:v', 'libvpx-vp9'] if fmt == 'webm' else []
    raw = subprocess.run([ffmpeg, '-v', 'error', *decoder, '-i', str(output), '-frames:v', '1',
                          '-f', 'rawvideo', '-pix_fmt', 'rgba', '-'], check=True, capture_output=True).stdout
    px = np.frombuffer(raw, np.uint8).reshape(64, 64, 4)
    edge, removed = px[32, 6].astype(int), px[32, 58].astype(int)
    if alpha:
        assert abs(edge[3] - 128) <= 4 and removed[3] <= 2
        assert np.abs(edge[:3] - COLOR).max() <= 8
    else:
        assert np.abs(edge[:3] - np.array(COLOR) // 2).max() <= 8
        assert removed[:3].max() <= 8
