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


@pytest.mark.parametrize('fmt,size', [('mp4', (34, 22)), ('hevc', (34, 22)), ('av1', (66, 66)), ('webm', (33, 21)), ('fg_alpha', (34, 22))])
def test_odd_sized_video_exports(engine, tmp_path, fmt, size):
    source = tmp_path / 'odd.mkv'
    odd = '65x65' if fmt == 'av1' else '33x21'  # AV1 needs at least 64 pixels each way.
    subprocess.run([AlphaCut.find_ffmpeg(), '-v', 'error', '-f', 'lavfi', '-i', f'color=white:s={odd}:r=5:d=1',
                    '-c:v', 'ffv1', '-pix_fmt', 'bgr0', str(source)], check=True)
    job = Job(source, tmp_path / 'out.mp4', fmt)
    assert job.errors == []
    info = AlphaCut.get_video_info(job.finished[0])
    assert (info['width'], info['height']) == size
    raw = subprocess.run([AlphaCut.find_ffmpeg(), '-v', 'error', '-i', job.finished[0], '-frames:v', '1',
                          '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], check=True, capture_output=True).stdout
    assert min(raw) > 225, 'the added edge repeats the picture instead of a black line'


@pytest.mark.parametrize('fmt,name', [('prores', 'out.mov'), ('webm', 'out.webm'), ('webp_anim', 'out.webp'), ('gif_anim', 'out.gif')])
def test_transparency_is_read_back_from_the_finished_file(engine, tmp_path, fmt, name):
    # The left third stays black, so it ends up clear. The first five frames are white and have nothing to check.
    source = tmp_path / 'odd.mkv'
    subprocess.run([AlphaCut.find_ffmpeg(), '-v', 'error', '-f', 'lavfi', '-i',
                    'color=white:s=33x21:r=5:d=2,drawbox=w=11:color=black:t=fill:enable=gte(t\\,1)',
                    '-c:v', 'ffv1', '-pix_fmt', 'bgr0', str(source)], check=True)
    job = Job(source, tmp_path / name, fmt)
    assert job.finished and job.said('Transparency checked') and job.worker._clear_frame == 5


def test_lost_transparency_is_reported(engine, clip, tmp_path, monkeypatch):
    encode = AlphaCut.ProcessingWorker._encode

    def solid(self, ffmpeg, *rest):
        out = encode(self, ffmpeg, *rest)
        subprocess.run([ffmpeg, '-y', '-v', 'error', '-f', 'lavfi', '-i', 'color=red:s=32x32:r=5:d=2',
                        '-c:v', 'prores_ks', '-pix_fmt', 'yuv422p10le', out], check=True)
        return out

    monkeypatch.setattr(AlphaCut.ProcessingWorker, '_encode', solid)
    job = Job(clip, tmp_path / 'out.mov', 'prores')
    assert job.finished == [] and 'its background is solid' in job.errors[0]
    assert (tmp_path / 'out.mov').is_file() and _work_folder()


def test_unreadable_export_is_not_called_solid(tmp_path):
    for name in ('missing.mov', 'missing.webm', 'missing.gif'):
        assert AlphaCut.transparency_survived(AlphaCut.find_ffmpeg() or 'ffmpeg', str(tmp_path / name), 0, (8, 8)) is None


def test_av1_uses_the_encoder_this_ffmpeg_has(monkeypatch):
    for has, encoder in ((True, 'libsvtav1'), (False, 'libaom-av1')):
        monkeypatch.setattr(AlphaCut, '_ffmpeg_has', lambda *a, has=has: has)
        assert encoder in AlphaCut.video_codec_args('av1', 70)[0]


def test_export_waits_for_a_virus_scanner_to_let_go(engine, clip, tmp_path, monkeypatch):
    held = {}

    def busy(action):
        def attempt(path, *rest):
            if '.part.' in str(path) and held.setdefault(action, 3):
                held[action] -= 1
                raise PermissionError(13, 'in use', str(path))
            return action(path, *rest)
        return attempt
    monkeypatch.setattr(AlphaCut.os, 'remove', busy(os.remove))
    monkeypatch.setattr(AlphaCut.os, 'replace', busy(os.replace))
    Job(clip, tmp_path / 'out.mp4', 'mp4', cancel_at='Encoding mp4... 4/')
    assert os.listdir(tmp_path) == ['app']
    job = Job(clip, tmp_path / 'out.mp4', 'mp4')
    assert job.finished == [str(tmp_path / 'out.mp4')] and sorted(os.listdir(tmp_path)) == ['app', 'out.mp4']
    assert set(held.values()) == {0}


@pytest.fixture
def same_names(tmp_path):
    """Three pictures whose names differ only in the file type."""
    folder = tmp_path / 'in'
    folder.mkdir()
    for ext, color in (('png', 'red'), ('bmp', 'lime'), ('webp', 'blue')):
        Image.new('RGB', (8, 8), color).save(folder / f'photo.{ext}', lossless=True)
    return folder


def _colors(folder):
    return {Image.open(folder / name).convert('RGB').getpixel((4, 4)) for name in os.listdir(folder)}


EVERY_COLOR = {(255, 0, 0), (0, 255, 0), (0, 0, 255)}


def test_same_named_files_each_get_an_output_in_the_window(engine, same_names, tmp_path, monkeypatch):
    from types import SimpleNamespace as Fake
    out, made = tmp_path / 'out', []
    out.mkdir()
    monkeypatch.setattr(AlphaCut.QFileDialog, 'getExistingDirectory', lambda *a: str(out))
    monkeypatch.setattr(AlphaCut, 'BatchWorker', lambda jobs: made.extend(jobs) or (_ for _ in ()).throw(StopIteration))
    number, switch = Fake(value=lambda: 0), Fake(isChecked=lambda: False)
    window = Fake(_batch_jobs=[str(p) for p in sorted(same_names.iterdir())], _batch_job_settings={},
                  _get_compositing_params=dict, _mask_controls=lambda: (None, None), _begin_processing=lambda: None,
                  chk_audio=switch, **{name: number for name in (
                      'spin_res', 'spin_gpu', 'sl_edge', 'sl_shift', 'sl_temporal', 'sl_frame_skip', 'sl_quality')})
    with pytest.raises(StopIteration):
        AlphaCut.AlphaCutWindow._start_batch(window, 'any', 'png_seq', '{name}')
    assert sorted(os.path.basename(job['output']) for job in made) == ['photo (2).png', 'photo (3).png', 'photo.png']

    monkeypatch.setattr(AlphaCut.QFileDialog, 'getExistingDirectory', lambda *a: str(same_names))
    made.clear()
    with pytest.raises(StopIteration):
        AlphaCut.AlphaCutWindow._start_batch(window, 'any', 'png_seq', '{name}')
    assert not {job['output'] for job in made} & {job['input'] for job in made}, 'a source is never overwritten'


@pytest.mark.parametrize('named', [False, True])
def test_same_named_files_each_get_an_output_on_the_command_line(engine, same_names, tmp_path, named):
    sources = [str(p) for p in sorted(same_names.iterdir())]
    out = tmp_path / 'out'
    out.mkdir()
    args = AlphaCut.build_parser().parse_args(['-i', *sources, *(['-o', str(out / 'cut.png')] if named else [])])
    args.audio = True
    AlphaCut.run_cli(args)
    if not named:
        for path in same_names.glob('*_alphacut*'):
            path.rename(out / path.name)
    assert len(os.listdir(out)) == 3 and _colors(out) == EVERY_COLOR


def test_same_named_files_each_get_an_output_from_a_watched_folder(engine, same_names, tmp_path):
    out = tmp_path / 'out'
    args = AlphaCut.build_parser().parse_args(['--watch-folder', str(same_names), '--watch-output', str(out), '--watch-once',
                                               '--watch-stable-seconds', '0', '--watch-interval', '0.2'])
    AlphaCut.run_watch_folder(args)
    pictures = tmp_path / 'pictures'
    pictures.mkdir()
    for path in out.glob('*.png'):
        path.rename(pictures / path.name)
    assert len(os.listdir(pictures)) == 3 and _colors(pictures) == EVERY_COLOR


@pytest.mark.parametrize('argv,dialogs', [(['-i', 'clip.mp4'], 0), (['-iclip.mp4'], 0), (['--watch-folder', 'in'], 0), ([], 1)])
def test_crash_leaves_a_log_and_only_the_window_shows_a_dialog(tmp_path, argv, dialogs):
    script = tmp_path / 'crash.py'
    script.write_text("""
import ctypes, sys, types
shown = []
if sys.platform == 'win32':
    ctypes.windll.user32.MessageBoxW = lambda *a: shown.append(a)
import AlphaCut
def fail(*a):
    raise RuntimeError('boom')
AlphaCut.run_cli = AlphaCut.run_watch_folder = AlphaCut.QApplication = fail
AlphaCut.os._exit = lambda code: print('exit', code, 'dialogs', len(shown), flush=True)
AlphaCut.main()
""", encoding='utf-8')
    env = {**os.environ, 'USERPROFILE': str(tmp_path), 'HOME': str(tmp_path),
           'PYTHONPATH': os.path.dirname(os.path.abspath(AlphaCut.__file__))}
    env.pop('QT_QPA_PLATFORM', None)
    done = subprocess.run([sys.executable, str(script), *argv], env=env, capture_output=True, text=True, timeout=120)
    assert f"exit 1 dialogs {dialogs if sys.platform == 'win32' else 0}" in done.stdout, done.stderr
    log = (tmp_path / '.alphacut' / 'crash.log').read_text(encoding='utf-8')
    assert 'RuntimeError: boom' in log and AlphaCut.__version__ in log and 'RuntimeError: boom' in done.stderr


@pytest.mark.parametrize('button', ['_start', '_preview_frame', '_preview_clip', '_run_benchmark'])
def test_buttons_say_when_ffmpeg_is_missing(monkeypatch, button):
    from types import SimpleNamespace as Fake
    monkeypatch.setattr(AlphaCut, 'find_ffmpeg', lambda: None)
    toasts, log = [], []
    window = Fake(_input_path='clip.mp4', _batch_jobs=[], _is_image=False, _log=log.append,
                  _toast_msg=lambda text, duration=0: toasts.append(text))
    window._has_ffmpeg = lambda: AlphaCut.AlphaCutWindow._has_ffmpeg(window)
    getattr(AlphaCut.AlphaCutWindow, button)(window)
    assert 'FFmpeg' in toasts[0] and 'https://ffmpeg.org' in log[0]


def _pipe(*options):
    args = AlphaCut.build_parser().parse_args(['--pipe', *options])
    with pytest.raises(SystemExit) as stop:
        AlphaCut.run_pipe(args)
    return stop.value.code


def test_pipe_reports_a_video_that_stops_decoding(engine, clip, monkeypatch, capfd):
    half = "import sys; sys.stdout.buffer.write(bytes(32 * 32 * 3)); sys.stdout.flush(); sys.exit(1)"
    real = AlphaCut._open_pipe_decoder
    monkeypatch.setattr(AlphaCut, '_open_pipe_decoder', lambda cmd: real([sys.executable, '-c', half]))
    assert _pipe('-i', str(clip)) == 1
    assert '1 frames were written' in capfd.readouterr().err


def test_pipe_refuses_a_bad_color_or_background(engine, clip, tmp_path, capfd):
    assert _pipe('-i', str(clip), '--bg-color', '300,0,0') == 1
    assert _pipe('-i', str(clip), '--bg-image', str(tmp_path / 'missing.png')) == 1
    errors = capfd.readouterr().err
    assert 'Invalid --bg-color' in errors and 'missing.png' in errors


def test_only_encoders_that_pass_a_trial_are_offered(monkeypatch):
    listing = subprocess.CompletedProcess([], 0, stdout=' V....D h264_nvenc\n V....D av1_nvenc\n V..... h264_qsv\n', stderr='')

    def run(cmd, **kwargs):
        if '-encoders' in cmd:
            return listing
        name = cmd[cmd.index('-c:v') + 1]
        return subprocess.CompletedProcess(cmd, 1 if name == 'h264_qsv' else 0)
    monkeypatch.setattr(AlphaCut.subprocess, 'run', run)
    assert AlphaCut.detect_hardware_encoders('ffmpeg') == {'h264_nvenc', 'av1_nvenc'}

    monkeypatch.setattr(AlphaCut, 'detect_hardware_encoders', lambda: {'h264_nvenc', 'av1_nvenc'})
    offered = set(AlphaCut.available_output_formats().values())
    assert {'mp4_nvenc', 'av1_nvenc'} <= offered and not {'mp4_qsv', 'hevc_nvenc'} & offered


def test_failing_hardware_encoder_hands_over_to_software(engine, clip, tmp_path, monkeypatch):
    real = AlphaCut.video_codec_args
    broken = (['-c:v', 'no_such_encoder'], 'yuv420p', '')
    monkeypatch.setattr(AlphaCut, 'video_codec_args', lambda fmt, q: broken if fmt == 'hevc_qsv' else real(fmt, q))
    job = Job(clip, tmp_path / 'out.mp4', 'hevc_qsv')
    assert job.errors == [] and job.said('the processor does it instead')
    assert AlphaCut.get_video_info(job.finished[0])['codec'] == 'hevc'
    assert engine.calls == 10, 'the masks are reused'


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


@pytest.fixture
def portrait_photo(tmp_path):
    """A photo stored 64x32 with a note to turn it. Upright it is 32x64 with the bright half on top."""
    stored = Image.new('RGB', (64, 32), (20, 20, 20))
    stored.paste((240, 240, 240), (0, 0, 32, 32))
    exif = Image.Exif()
    exif[0x0112] = 6
    path = tmp_path / 'photo.jpg'
    stored.save(path, exif=exif, quality=95)
    return path


@pytest.mark.parametrize('max_res,size', [(0, (32, 64)), (32, (16, 32))])
def test_portrait_photos_stay_upright_everywhere(engine, portrait_photo, tmp_path, max_res, size):
    AlphaCut.ImageProcessWorker(str(portrait_photo), str(tmp_path / 'window.png'), 'any', max_res).run()
    args = AlphaCut.build_parser().parse_args(['-i', str(portrait_photo), '-o', str(tmp_path / 'cli.png'), '-y', '--max-res', str(max_res)])
    args.audio = True
    AlphaCut.run_cli(args)
    for name in ('window.png', 'cli.png'):
        out = Image.open(tmp_path / name)
        assert out.size == size
        assert out.getpixel((size[0] // 2, 2))[3] > 220 and out.getpixel((size[0] // 2, size[1] - 3))[3] < 40


def test_portrait_photo_preview_and_background_are_upright(engine, portrait_photo, tmp_path):
    shown, errors = [], []
    preview = AlphaCut.PreviewFrameWorker(str(portrait_photo), 'any', 0)
    preview.result.connect(lambda original, *rest: shown.append((original.width(), original.height())))
    preview.error.connect(errors.append)
    preview.run()
    assert errors == [] and shown == [(32, 64)]
    assert AlphaCut.open_background(str(portrait_photo)).size == (32, 64)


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


def _free_space(monkeypatch, mb):
    monkeypatch.setattr(AlphaCut.shutil, 'disk_usage', lambda path: type('Usage', (), {'free': mb * 1024 * 1024})())


def test_job_that_cannot_fit_stops_before_any_work(engine, clip, tmp_path, monkeypatch):
    video = {**AlphaCut.get_video_info(str(clip)), 'width': 1920, 'height': 1080, 'total_frames': 144000}
    monkeypatch.setattr(AlphaCut, 'get_video_info', lambda path: dict(video))
    _free_space(monkeypatch, 5 * 1024)
    job = Job(clip, tmp_path / 'out.mov', 'prores')

    masks = 144000 * 1920 * 1080 * AlphaCut.MASK_BYTES_PER_PIXEL / 1024 ** 3
    needed = masks + AlphaCut.estimate_output_size(video, 'prores') / 1024
    assert needed > 400
    assert len(job.errors) == 1
    assert f'{needed:.1f} GB' in job.errors[0] and '5.0 GB' in job.errors[0]
    assert engine.calls == 0 and not job.finished and not (tmp_path / 'out.mov').exists()


def test_disk_check_counts_only_what_is_left_to_write(engine, clip, tmp_path, monkeypatch):
    Job(clip, tmp_path / 'first', cancel_at='Encoding')
    asked = []
    monkeypatch.setattr(AlphaCut, 'check_disk_space', asked.append)
    job = Job(clip, tmp_path / 'second')
    (_, masks), (folder, output) = asked[0]
    assert job.finished and masks == 0 and output > 0 and folder == str(tmp_path)


def test_disk_check_adds_up_everything_on_one_drive(tmp_path, monkeypatch):
    _free_space(monkeypatch, 100)
    AlphaCut.check_disk_space([(tmp_path, 60), (tmp_path / 'not' / 'made' / 'yet', 39)])
    with pytest.raises(AlphaCut.JobError, match='101 MB.*100 MB'):
        AlphaCut.check_disk_space([(tmp_path, 60), (tmp_path / 'not' / 'made' / 'yet', 41)])


def test_second_job_on_the_same_video_leaves_the_first_ones_masks_alone(engine, clip, tmp_path):
    Job(clip, tmp_path / 'first', cancel_at='Encoding')
    saved = _work_folder()
    name, = saved
    lock = AlphaCut._lock_folder(os.path.join(AlphaCut.APP_DIR, name))
    assert lock
    try:
        second = Job(clip, tmp_path / 'second', edge_softness=20)
        assert second.finished and second.said('Another job is working on this video')
        assert len(_frames(tmp_path / 'second')) == 10
        assert sorted(os.listdir(os.path.join(AlphaCut.APP_DIR, name))) == saved[name]
    finally:
        AlphaCut._unlock_folder(lock)
    assert Job(clip, tmp_path / 'third').said('already finished')
    assert os.listdir(AlphaCut.APP_DIR) == []


def test_video_names_in_any_language_open(clip, tmp_path):
    # These letters hold a byte that Windows' own code page has no character for.
    video = tmp_path / 'がんばれ.mkv'
    video.write_bytes(clip.read_bytes())
    assert AlphaCut.get_video_info(str(video)) == AlphaCut.get_video_info(str(clip))


@pytest.mark.parametrize('transfer,name', [('smpte2084', 'PQ'), ('arib-std-b67', 'HLG')])
def test_hdr_video_becomes_standard_color(engine, tmp_path, transfer, name):
    ffmpeg = AlphaCut.find_ffmpeg()
    if not ffmpeg or not AlphaCut._ffmpeg_has(ffmpeg, 'zscale'):
        pytest.skip('this FFmpeg has no zscale filter')
    wanted = [(128, 128, 128), (200, 150, 120), (32, 64, 192), (255, 255, 255)]
    chart = tmp_path / 'chart.png'
    pixels = Image.new('RGB', (64, 16))
    for i, color in enumerate(wanted):
        pixels.paste(color, (i * 16, 0, i * 16 + 16, 16))
    pixels.save(chart)
    source = tmp_path / 'hdr.mkv'
    subprocess.run([ffmpeg, '-v', 'error', '-loop', '1', '-framerate', '5', '-i', str(chart), '-frames:v', '2', '-vf',
                    'format=gbrp,setparams=colorspace=gbr:color_primaries=bt709:color_trc=bt709:range=pc,'
                    'zscale=t=linear:npl=203,format=gbrpf32le,'
                    f'zscale=p=bt2020:t={transfer}:m=bt2020nc:r=tv:npl=203,format=yuv420p10le',
                    '-c:v', 'ffv1', '-color_primaries', 'bt2020', '-color_trc', transfer, '-colorspace', 'bt2020nc',
                    str(source)], check=True, capture_output=True)
    job = Job(source, tmp_path / 'out')
    assert job.finished and job.said(f'{name} HDR video')
    with Image.open(tmp_path / 'out' / sorted(os.listdir(tmp_path / 'out'))[0]) as frame:
        got = [frame.getpixel((i * 16 + 8, 8))[:3] for i in range(4)]
    # White comes out a little darker on purpose, which leaves room for highlights.
    for color, want, slack in zip(got, wanted, (2, 12, 8, 45)):
        assert max(abs(a - b) for a, b in zip(color, want)) <= slack, (color, want)


def test_hdr_video_without_the_filter_warns(engine, clip, tmp_path, monkeypatch):
    video = {**AlphaCut.get_video_info(str(clip)), 'hdr': 'PQ'}
    monkeypatch.setattr(AlphaCut, 'get_video_info', lambda path: dict(video))
    monkeypatch.setattr(AlphaCut, '_ffmpeg_has', lambda *a: False)
    job = Job(clip, tmp_path / 'out')
    assert job.finished and job.said("WARNING: This is PQ HDR video")
