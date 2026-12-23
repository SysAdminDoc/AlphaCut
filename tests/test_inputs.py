"""Folders, repeated runs and numbered frames as input."""
import json
import os
import subprocess

import pytest
from PIL import Image

import AlphaCut
from .test_jobs import BrightnessEngine, Job, _frames


@pytest.fixture
def engine(monkeypatch, tmp_path):
    made = BrightnessEngine()
    monkeypatch.setattr(AlphaCut, 'get_engine', lambda *a, **k: made)
    monkeypatch.setattr(AlphaCut, 'APP_DIR', str(tmp_path / 'app'))
    return made


@pytest.fixture
def shoot(tmp_path):
    """A folder tree with photos on two levels and things that don't belong."""
    top = tmp_path / 'shoot'
    for name in ('a.png', 'day 1/a.png', 'day 1/close/b.jpg', '.cache/hidden.png'):
        (top / name).parent.mkdir(parents=True, exist_ok=True)
        Image.new('RGB', (8, 8), (200, 200, 200)).save(top / name)
    (top / 'day 1' / 'notes.txt').write_text('not media')
    return top


def run(*argv):
    args = AlphaCut.build_parser().parse_args([str(arg) for arg in argv])
    args.audio = not args.no_audio
    try:
        AlphaCut.run_cli(args)
    except SystemExit as stop:
        return stop.code
    return 0


def made_in(folder):
    return sorted(path.relative_to(folder).as_posix() for path in folder.rglob('*.png'))


def test_folder_keeps_its_structure_and_a_second_run_skips_finished_files(engine, shoot, tmp_path, capsys):
    out = tmp_path / 'shoot_alphacut'
    assert run('-i', shoot) == 0
    assert made_in(out) == ['a_alphacut.png', 'day 1/a_alphacut.png', 'day 1/close/b_alphacut.png']
    assert engine.calls == 3

    Image.new('RGB', (8, 8)).save(shoot / 'day 1' / 'new.png')
    capsys.readouterr()
    assert run('-i', shoot, '--json') == 0
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert engine.calls == 4 and events[-1] == {'type': 'complete', 'processed': 1, 'failed': 0, 'skipped': 3}


def test_folder_run_redoes_what_changed_or_was_interrupted_and_protects_the_rest(engine, shoot, tmp_path):
    out = tmp_path / 'cut'
    first = ['-i', shoot, '-o', out]
    assert run(*first) == 0

    (out / 'day 1' / 'a_alphacut.png').unlink()
    assert run(*first) == 0 and engine.calls == 4, 'a deleted export is made again'

    record = out / '.alphacut-finished.json'
    data = json.loads(record.read_text(encoding='utf-8'))
    data['a_alphacut.png']['made'] = None  # as if the program was killed while writing it
    record.write_text(json.dumps(data), encoding='utf-8')
    (out / 'a_alphacut.png').write_bytes(b'half a picture')
    assert run(*first) == 0 and engine.calls == 5
    assert Image.open(out / 'a_alphacut.png').size == (8, 8)

    assert run(*first, '--edge', '10') == 1 and engine.calls == 5, "other settings don't replace exports without -y"
    assert run(*first, '--edge', '10', '-y') == 0 and engine.calls == 8


def test_two_folders_in_one_run_stay_apart(engine, shoot, tmp_path):
    other = tmp_path / 'other'
    other.mkdir()
    Image.new('RGB', (8, 8)).save(other / 'a.png')
    assert run('-i', shoot, other, '-o', tmp_path / 'cut') == 0
    assert {'shoot/a_alphacut.png', 'other/a_alphacut.png'} <= set(made_in(tmp_path / 'cut'))
    assert run('-i', tmp_path / 'shoot' / '.cache') == 0
    (tmp_path / 'nothing').mkdir()
    assert run('-i', tmp_path / 'nothing') == 1


@pytest.mark.parametrize('recursive, made', [
    (False, ['a_alphacut.png']), (True, ['a_alphacut.png', 'day 1/a_alphacut.png', 'day 1/close/b_alphacut.png'])])
def test_watched_folder_includes_subfolders_only_when_asked(engine, shoot, recursive, made):
    AlphaCut.run_watch_folder(AlphaCut.build_parser().parse_args(
        ['--watch-folder', str(shoot), '--watch-once', '--watch-stable-seconds', '0', '--watch-interval', '0.2',
         *(['--recursive'] if recursive else [])]))
    assert made_in(shoot / 'alphacut_out') == made


def test_window_batch_keeps_folders_and_skips_finished_files(engine, shoot, tmp_path):
    files = AlphaCut.batch_files([str(shoot)])
    assert sorted(folder.replace(os.sep, '/') for folder in files.values()) == ['.', 'day 1', 'day 1/close']
    jobs = [{'input': path, 'output': str(tmp_path / f'{i}.png'), 'model_key': 'any', 'format': 'png', 'type': 'image',
             'max_res': 0, 'edge': 0, 'shift': 0, 'temporal': 0, 'audio': False} for i, path in enumerate(files)]
    for calls in (3, 3):
        worker, finished, totals = AlphaCut.BatchWorker(jobs), [], []
        worker.record = AlphaCut.FolderRecord(str(tmp_path))
        worker.job_finished.connect(lambda i, path: finished.append((i, os.path.basename(path))))
        worker.all_done.connect(lambda *counts: totals.append(counts))
        worker.run()
        assert engine.calls == calls and totals == [(3, 3)]
        assert finished == [(0, '0.png'), (1, '1.png'), (2, '2.png')]


@pytest.fixture
def frames(tmp_path):
    """Six gray frames, each a little brighter, in a folder whose name FFmpeg could misread."""
    folder = tmp_path / '100% final'
    folder.mkdir()
    for i in range(6):
        Image.new('RGB', (16, 16), (40 * i,) * 3).save(folder / f'shot_{i + 8:04d}.png')
    return folder


needs_ffmpeg = pytest.mark.skipif(not AlphaCut.find_ffprobe(), reason='ffmpeg not available')


@needs_ffmpeg
def test_numbered_frames_become_one_video(engine, frames, tmp_path):
    source = AlphaCut.open_sequence(str(frames / 'shot_0010.png'), 12)
    assert os.path.basename(source) == 'shot (frames 8-13).png'
    info = AlphaCut.get_video_info(source)
    assert (info['total_frames'], info['fps'], info['duration'], info['width']) == (6, 12, 0.5, 16)
    job = Job(source, tmp_path / 'cut')
    levels = [frame[-1] for frame in _frames(job.finished[0])]  # the mask is each frame's own brightness
    assert levels == [0, 40, 80, 120, 160, 200]


@needs_ffmpeg
def test_sequence_from_the_command_line(engine, frames, tmp_path, capsys):
    out = tmp_path / 'cut.mov'
    everything = sorted(frames.iterdir())  # what a shell makes of shot_*.png
    assert run('-i', *everything, '--fps', '24', '-f', 'prores', '-o', out) == 0
    info = AlphaCut.get_video_info(str(out))
    assert (info['total_frames'], info['fps']) == (6, 24)
    assert run('-i', frames, '--fps', '24') == 0
    assert (frames / 'shot (frames 8-13)_alphacut.mp4').is_file()


def test_missing_frames_are_named_before_anything_starts(engine, frames, capsys):
    (frames / 'shot_0009.png').unlink()
    (frames / 'shot_0011.png').unlink()
    (frames / 'shot_0012.png').unlink()
    assert run('-i', frames, '--fps', '24') == 1
    assert 'missing from this sequence: 9, 11-12.' in capsys.readouterr().out and engine.calls == 0


def test_folder_with_two_sequences_asks_for_a_frame(frames):
    for i in range(3):
        Image.new('RGB', (4, 4)).save(frames / f'other{i}.png')
    with pytest.raises(AlphaCut.JobError, match='2 numbered sequences'):
        AlphaCut.open_sequence(str(frames), 24)
    assert 'other (frames 0-2)' in AlphaCut.open_sequence(str(frames / 'other1.png'), 24)
    with pytest.raises(AlphaCut.JobError, match='No numbered frames'):
        AlphaCut.open_sequence(str(frames / 'missing.png'), 24)


@needs_ffmpeg
def test_exr_frames_come_in_as_ordinary_color(engine, tmp_path):
    folder = tmp_path / 'render'
    folder.mkdir()
    # Linear 0.216 is sRGB 0.502, a value of 128.
    subprocess.run([AlphaCut.find_ffmpeg(), '-v', 'error', '-f', 'lavfi', '-i', 'color=black:s=16x16:r=5:d=1,format=gbrpf32le,'
                    "geq=r='0.2158605':g='0.2158605':b='0.2158605'", '-frames:v', '3', str(folder / 'r%03d.exr')], check=True)
    job = Job(AlphaCut.open_sequence(str(folder), 24), tmp_path / 'cut')
    assert all(abs(frame[-1] - 128) <= 1 for frame in _frames(job.finished[0]))
