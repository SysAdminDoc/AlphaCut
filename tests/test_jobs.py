"""Interrupted, failing and cancelled jobs keep finished work and say what happened."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

import AlphaCut


class BrightnessEngine(AlphaCut.AlphaCutEngine):
    """Uses brightness as the mask, so every frame's mask is different and predictable."""
    def __init__(self):
        self._mask_buffer = AlphaCut.deque(maxlen=9)
        self.calls = 0

    def predict_mask(self, pil_img, roi=None):
        self.calls += 1
        return pil_img.convert('L')


@pytest.fixture
def engine(monkeypatch, tmp_path):
    made = BrightnessEngine()
    monkeypatch.setattr(AlphaCut, 'get_engine', lambda *a, **k: made)
    monkeypatch.setattr(AlphaCut, 'APP_DIR', str(tmp_path / 'app'))
    return made


@pytest.fixture(scope='module')
def clip(tmp_path_factory):
    if not AlphaCut.find_ffmpeg() or not AlphaCut.find_ffprobe():
        pytest.skip('ffmpeg not available')
    path = tmp_path_factory.mktemp('clip') / 'clip.mkv'
    subprocess.run([AlphaCut.find_ffmpeg(), '-y', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=s=32x32:r=5:d=2',
                    '-c:v', 'ffv1', '-pix_fmt', 'bgr0', str(path)], check=True, capture_output=True)
    return path


class Job:
    def __init__(self, source, output, fmt='png_seq', cancel_at=None, **options):
        self.finished, self.errors, self.log = [], [], []
        self.worker = AlphaCut.ProcessingWorker(str(source), str(output), 'any', fmt, 0, **options)
        self.worker.finished.connect(self.finished.append)
        self.worker.error.connect(self.errors.append)
        self.worker.log.connect(self.log.append)
        if cancel_at:
            self.worker.status.connect(lambda text: cancel_at in text and self.worker.cancel())
        self.worker.run()

    def said(self, text):
        return any(text in line for line in self.log)


def _frames(folder):
    return [Image.open(os.path.join(folder, name)).tobytes() for name in sorted(os.listdir(folder))]


def _work_folder():
    names = os.listdir(AlphaCut.APP_DIR) if os.path.isdir(AlphaCut.APP_DIR) else []
    return {name: sorted(os.listdir(os.path.join(AlphaCut.APP_DIR, name))) for name in names if name.startswith('wip_')}


NOISY = "import sys\nfor _ in range(20000): sys.stderr.write('damaged block, concealing errors\\n')\n"


def _fake_ffmpeg(monkeypatch, script):
    real = subprocess.Popen
    monkeypatch.setattr(AlphaCut.subprocess, 'Popen', lambda cmd, **kw: real([sys.executable, '-c', script], **kw))


INFO = {'width': 4, 'height': 4, 'fps': 5.0, 'duration': 1.0, 'total_frames': 5, 'color_space': 'bt709', 'is_yuv': True}


def test_noisy_decoder_does_not_stall_the_job(monkeypatch):
    _fake_ffmpeg(monkeypatch, NOISY + "sys.stdout.buffer.write(bytes(4 * 4 * 3 * 5))")
    with AlphaCut.FrameReader('ffmpeg', 'in.mp4', INFO) as reader:
        assert len(list(reader)) == 5


def test_decoder_failure_reports_its_last_words(monkeypatch):
    _fake_ffmpeg(monkeypatch, NOISY + "sys.stderr.write('moov atom not found\\n'); sys.exit(1)")
    with AlphaCut.FrameReader('ffmpeg', 'in.mp4', INFO) as reader:
        with pytest.raises(AlphaCut.JobError, match='moov atom not found'):
            list(reader)


def test_noisy_encoder_does_not_stall_and_reports_its_last_words(monkeypatch, tmp_path):
    _fake_ffmpeg(monkeypatch, NOISY + "sys.stdin.buffer.read(); sys.stderr.write('disk is full\\n'); sys.exit(1)")
    with pytest.raises(AlphaCut.JobError, match='disk is full'):
        with AlphaCut.FrameWriter('ffmpeg', str(tmp_path / 'out.mp4'), 'RGB', (64, 64), 5, []) as writer:
            for _ in range(50):
                writer.write(Image.new('RGB', (64, 64)))


def test_failed_encode_keeps_the_masks_and_the_old_file(engine, clip, tmp_path, monkeypatch):
    output = tmp_path / 'out.mp4'
    output.write_bytes(b'an earlier good export')
    with monkeypatch.context() as broken:
        broken.setattr(AlphaCut, 'video_codec_args', lambda *a: (['-c:v', 'no_such_encoder'], 'yuv420p', ''))
        first = Job(clip, output, 'mp4')
    assert first.finished == [] and 'no_such_encoder' in first.errors[0]
    assert output.read_bytes() == b'an earlier good export'
    assert sorted(os.listdir(tmp_path)) == ['app', 'out.mp4']

    calls = engine.calls
    second = Job(clip, output, 'mp4')
    assert second.errors == [] and second.finished == [str(output)]
    assert engine.calls == calls and second.said('straight to encoding')
    assert _work_folder() == {}


def test_a_mask_that_cannot_be_saved_fails_the_job(engine, clip, tmp_path, monkeypatch):
    real = os.replace

    def full_disk(src, dst):
        if dst.endswith('mask_000005.png'):
            raise OSError(28, 'No space left on device')
        real(src, dst)
    monkeypatch.setattr(AlphaCut.os, 'replace', full_disk)
    job = Job(clip, tmp_path / 'out')
    assert job.finished == [] and 'No space left' in job.errors[0]


@pytest.mark.parametrize('options', [dict(temporal_smooth=3), dict(frame_skip=3), dict(temporal_smooth=2, frame_skip=2)])
def test_resumed_job_matches_an_uninterrupted_one(engine, clip, tmp_path, options):
    whole = Job(clip, tmp_path / 'whole', **options)
    calls = engine.calls
    stopped = Job(clip, tmp_path / 'resumed', cancel_at='Frame 6/', **options)
    assert stopped.finished == [] and stopped.errors == []
    resumed = Job(clip, tmp_path / 'resumed', **options)
    assert resumed.said('Continuing after frame 6')
    assert engine.calls == calls * 2, 'no frame is worked out twice'
    a, b = (np.array([list(f) for f in _frames(j.finished[0])], dtype=int) for j in (whole, resumed))
    assert a.shape[0] == 10 and np.abs(a - b).max() <= 1


@pytest.mark.parametrize('change', [
    dict(edge_softness=4), dict(mask_shift=2), dict(temporal_smooth=2), dict(frame_skip=2),
    dict(roi=(0.1, 0.1, 0.5, 0.5)), dict(chroma={'color': 'green', 'key': (0, 250, 0)}),
])
def test_changed_settings_start_over_and_say_so(engine, clip, tmp_path, change):
    Job(clip, tmp_path / 'out', cancel_at='Frame 6/')
    worker = AlphaCut.ProcessingWorker(str(clip), str(tmp_path / 'out'), 'any', 'png_seq', 0, **change)
    said = []
    worker.log.connect(said.append)
    folder = os.path.join(AlphaCut.APP_DIR, next(iter(_work_folder())))
    assert worker._saved_masks(folder, worker._mask_settings()) == (0, 0)
    assert 'starts over' in said[0]


def test_changed_background_reuses_masks_but_not_colors(engine, clip, tmp_path):
    Job(clip, tmp_path / 'out', cancel_at='Encoding png_seq... 4/')
    calls = engine.calls
    job = Job(clip, tmp_path / 'out', bg_color=(255, 0, 0))
    assert engine.calls == calls
    fresh = Job(clip, tmp_path / 'fresh', bg_color=(255, 0, 0))
    assert _frames(job.finished[0]) == _frames(fresh.finished[0])


def test_preview_leaves_an_interrupted_job_alone(engine, clip, tmp_path):
    Job(clip, tmp_path / 'out', cancel_at='Frame 6/')
    before = _work_folder()
    assert len(next(iter(before.values()))) == 7
    preview = AlphaCut.QuickPreviewWorker(str(clip), str(tmp_path / 'preview.mp4'), 'any', 'mp4', 0, duration=1)
    done, errors = [], []
    preview.finished.connect(done.append); preview.error.connect(errors.append)
    preview.run()
    assert errors == [] and done == [str(tmp_path / 'preview.mp4')]
    assert _work_folder() == before


@pytest.mark.parametrize('stage', ['Frame 6/', 'Encoding mp4... 4/'])
def test_cancel_writes_no_file_and_reports_no_success(engine, clip, tmp_path, stage):
    job = Job(clip, tmp_path / 'out.mp4', 'mp4', cancel_at=stage)
    assert job.finished == [] and job.errors == [] and job.said('Cancelled')
    assert os.listdir(tmp_path) == ['app']


@pytest.mark.parametrize('fmt', ['webp_anim', 'gif_anim'])
def test_oversized_animation_is_refused_before_frames_load(engine, clip, tmp_path, monkeypatch, fmt):
    monkeypatch.setattr(AlphaCut, 'animated_export_memory_limit_mb', lambda: 0)
    monkeypatch.setattr(AlphaCut.ProcessingWorker, '_render', lambda *a: pytest.fail('a frame was loaded'))
    monkeypatch.setattr(AlphaCut, '_HAS_QT', False)   # no live preview, which renders frames too
    job = Job(clip, tmp_path / 'out', fmt)
    assert job.finished == [] and len(job.errors) == 1 and 'safety limit' in job.errors[0]


def test_batch_does_not_take_an_older_file_for_a_finished_job(engine, tmp_path):
    broken = tmp_path / 'broken.mp4'
    broken.write_bytes(b'not a video')
    output = tmp_path / 'out.mp4'
    output.write_bytes(b'an earlier good export')
    batch = AlphaCut.BatchWorker([dict(input=str(broken), output=str(output), model_key='any', format='mp4',
                                       max_res=0, edge=0, shift=0, temporal=0, audio=True)])
    done, errors, totals = [], [], []
    batch.job_finished.connect(lambda i, path: done.append(path))
    batch.job_error.connect(lambda i, message: errors.append(message))
    batch.all_done.connect(lambda good, total: totals.append((good, total)))
    batch.run()
    assert done == [] and errors == ['Could not read video.'] and totals == [(0, 1)]


def test_missing_background_image_fails_before_the_work_starts(engine, clip, tmp_path):
    job = Job(clip, tmp_path / 'out', bg_image_path=str(tmp_path / 'gone.png'))
    assert engine.calls == 0 and job.finished == [] and 'background image' in job.errors[0]


def test_portrait_phone_video_is_measured_upright(clip, tmp_path, engine):
    wide, turned = tmp_path / 'wide.mp4', tmp_path / 'turned.mp4'
    ffmpeg = AlphaCut.find_ffmpeg()
    subprocess.run([ffmpeg, '-v', 'error', '-f', 'lavfi', '-i', 'color=red:s=64x32:r=5:d=1', '-pix_fmt', 'yuv420p', str(wide)], check=True)
    subprocess.run([ffmpeg, '-v', 'error', '-display_rotation', '90', '-i', str(wide), '-c', 'copy', str(turned)], check=True)
    info = AlphaCut.get_video_info(str(turned))
    assert (info['width'], info['height']) == (32, 64)
    job = Job(turned, tmp_path / 'out')
    first = Image.open(os.path.join(job.finished[0], 'frame_000001.png'))
    assert first.size == (32, 64)


@pytest.mark.parametrize('nominal,average,expected', [
    ('30000/1001', '30000/1001', 29.97), ('1000/1', '2997/100', 29.97), ('90000/1', '0/0', 30.0),
    ('240/1', '239/1', 240.0), ('25/1', '24/1', 25.0), ('0/0', '0/0', 30.0),
])
def test_frame_rate_ignores_a_variable_rate_clock(nominal, average, expected):
    assert AlphaCut._frame_rate({'r_frame_rate': nominal, 'avg_frame_rate': average}) == pytest.approx(expected, abs=0.01)


def test_animation_timing_adds_up_to_the_real_length():
    assert sum(AlphaCut._frame_durations(240, 24, 1)) == 10000
    gif = AlphaCut._frame_durations(300, 30, 10)
    assert sum(gif) == 10000 and set(gif) == {30, 40}


# ── Green and blue screens ──

SUBJECT = {'gray': (128, 128, 128), 'white': (235, 235, 235), 'skin': (200, 150, 125), 'navy': (30, 40, 90),
           'yellow': (220, 200, 40), 'red': (200, 30, 30)}


@pytest.mark.parametrize('color,key', [('green', (0, 254, 0)), ('green', (60, 180, 80)), ('blue', (20, 40, 220))])
def test_keyer_removes_the_screen_and_keeps_every_subject_color(color, key):
    keyer = AlphaCut.ChromaKeyEngine(color, key)
    subjects = [c for name, c in SUBJECT.items() if not (color == 'blue' and name == 'navy')]
    row = Image.new('RGB', (len(subjects) + 2, 1))
    for x, value in enumerate([key, tuple(int(v * 0.8) for v in key), *subjects]):
        row.putpixel((x, 0), value)
    mask = list(keyer.predict_mask(row).tobytes())
    assert mask[:2] == [0, 0]
    assert min(mask[2:]) == 255


@pytest.fixture(scope='module')
def screen_clip(tmp_path_factory):
    if not AlphaCut.find_ffmpeg() or not AlphaCut.find_ffprobe():
        pytest.skip('ffmpeg not available')
    path = tmp_path_factory.mktemp('screen') / 'screen.mp4'
    subprocess.run([AlphaCut.find_ffmpeg(), '-y', '-v', 'error', '-f', 'lavfi', '-i', 'color=0x28B43C:s=96x96:r=5:d=1',
                    '-vf', 'drawbox=32:32:32:32:0xC8967D:fill', '-pix_fmt', 'yuv420p', str(path)], check=True, capture_output=True)
    return path


@pytest.mark.parametrize('fmt,options,corner', [
    ('mp4', {}, (0, 0, 0)), ('mp4', dict(bg_color=(40, 60, 200)), (40, 60, 200)), ('greenscreen', {}, (0, 255, 0)),
])
def test_keyed_formats_without_alpha_get_the_background(engine, screen_clip, tmp_path, fmt, options, corner):
    chroma = AlphaCut.detect_chroma_background(str(screen_clip))
    assert chroma['color'] == 'green'
    job = Job(screen_clip, tmp_path / 'out.mp4', fmt, chroma=chroma, **options)
    assert job.errors == [] and engine.calls == 0
    raw = subprocess.run([AlphaCut.find_ffmpeg(), '-v', 'error', '-i', job.finished[0], '-frames:v', '1', '-vf',
                          'scale=flags=accurate_rnd+full_chroma_int', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                         check=True, capture_output=True).stdout
    px = np.frombuffer(raw, np.uint8).reshape(96, 96, 3).astype(int)
    assert np.abs(px[4, 4] - corner).max() <= 4
    assert np.abs(px[48, 48] - (200, 150, 125)).max() <= 6
