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


def _portrait(background):
    """A shaded subject with a soft outline and strands over *background*. Returns the photo, its mask and the true colors."""
    from PIL import ImageDraw, ImageFilter
    y, x = np.mgrid[0:120, 0:160].astype(np.float32)
    truth = np.dstack([150 + 60 * np.sin(x / 25), 90 + 50 * np.cos(y / 30), 60 + x / 4])
    mask = Image.new('L', (160, 120), 0)
    draw = ImageDraw.Draw(mask)
    draw.ellipse((50, 40, 110, 140), fill=255)
    for i in range(12):
        draw.line((80, 60, 40 + i * 7, 12), fill=200, width=2)
    mask = mask.filter(ImageFilter.GaussianBlur(2))
    a = np.asarray(mask, np.float32)[..., None] / 255
    behind = np.zeros_like(truth) + np.float32(background) + (0 if len(set(background)) > 1 else y[..., None] / 3)
    return Image.fromarray(np.round(truth * a + behind * (1 - a)).astype(np.uint8)), mask, truth


@pytest.mark.parametrize('background,key', [((20, 60, 200), None), ((40, 40, 40), None), ((30, 200, 50), (30, 200, 50))])
@pytest.mark.parametrize('invert', [False, True])
def test_cleaned_edges_are_closer_to_the_true_color(background, key, invert):
    img, mask, truth = _portrait(background)
    chroma = key and {'color': 'green', 'key': key}
    given = AlphaCutEngine.invert_mask(mask) if invert else mask
    plain, _ = AlphaCutEngine.render(img, given, invert=invert)
    clean, _ = AlphaCutEngine.render(img, given, invert=invert, clean_edges=True, chroma=chroma)
    plain, clean, alpha = np.asarray(plain, np.float32), np.asarray(clean, np.float32), np.asarray(mask)
    assert (clean[..., 3] == plain[..., 3]).all() and (clean[alpha == 255] == plain[alpha == 255]).all()
    soft = (alpha > 25) & (alpha < 230)
    before, after = (np.abs(x[..., :3] - truth)[soft].mean() for x in (plain, clean))
    assert after < before * 0.6, f'{before:.1f} -> {after:.1f}'


def test_edge_cleaning_leaves_pictures_without_soft_edges_alone():
    img = Image.new('RGBA', (31, 17), (*COLOR, 90))
    for value in (0, 255):
        assert AlphaCutEngine.clean_edges(img, Image.new('L', img.size, value)).tobytes() == img.tobytes()
    corner = Image.new('L', img.size, 255)
    corner.putpixel((0, 0), 100)
    assert AlphaCutEngine.clean_edges(img, corner).getchannel('A').getextrema() == (90, 90)


def test_window_command_line_and_pipe_give_the_same_pixels(soft, tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    source = tmp_path / 'in.png'
    Image.fromarray(rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)).save(source)
    options = dict(shadow_strength=60, invert_mask=True, spill_strength=40, clean_edges=True)
    flags = ('--shadow', '60', '--invert', '--spill', '40', '--clean-edges')

    AlphaCut.ImageProcessWorker(str(source), str(tmp_path / 'gui.png'), 'any', **options).run()
    AlphaCut._cli_process_image(str(source), str(tmp_path / 'cli.png'), 'any',
                                _args(source, tmp_path / 'cli.png', *flags),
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
    AlphaCut.run_pipe(_args(source, 'unused', *flags, '--pipe'))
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
