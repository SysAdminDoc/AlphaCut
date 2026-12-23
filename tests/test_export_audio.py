"""Exports keep the source's sound and never lose picture to it."""
import json
import subprocess

import pytest
from PIL import Image

import AlphaCut
from tests.test_generated_media_cli import FakeEngine


@pytest.fixture
def media(monkeypatch, tmp_path):
    ffmpeg = AlphaCut.find_ffmpeg()
    if not ffmpeg or not AlphaCut.find_ffprobe():
        pytest.skip("ffmpeg not available")
    monkeypatch.setattr(AlphaCut, 'get_engine', lambda *a, **k: FakeEngine())
    monkeypatch.setattr(AlphaCut, 'APP_DIR', str(tmp_path / 'app'))

    def make(name, *, seconds=2, audio_seconds=2, codec='aac', layout='stereo', audio_first=False):
        path = tmp_path / name
        maps = ['-map', '1:a', '-map', '0:v'] if audio_first else ['-map', '0:v', '-map', '1:a']
        subprocess.run([
            ffmpeg, '-y', '-v', 'error',
            '-f', 'lavfi', '-i', f'testsrc=size=32x32:rate=5:duration={seconds}',
            '-f', 'lavfi', '-i', f'sine=duration={audio_seconds},aformat=channel_layouts={layout}',
            *maps, '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', codec, '-strict', '-2', str(path),
        ], check=True, capture_output=True)
        return path
    return make


def _streams(path):
    out = subprocess.run([
        AlphaCut.find_ffprobe(), '-v', 'error', '-count_frames', '-show_entries',
        'stream=codec_type,codec_name,nb_read_frames,duration', '-of', 'json', str(path),
    ], check=True, capture_output=True, text=True).stdout
    return json.loads(out)['streams']


def _export(source, output, fmt, *extra):
    args = AlphaCut.build_parser().parse_args(
        ['-i', str(source), '-o', str(output), '-f', fmt, '-y', '--json', *extra])
    args.audio = not args.no_audio
    AlphaCut.run_cli(args)


def _kinds(path):
    return sorted(s['codec_type'] for s in _streams(path))


def _video_frames(path):
    return int(next(s for s in _streams(path) if s['codec_type'] == 'video')['nb_read_frames'])


@pytest.mark.parametrize('audio_first', [False, True])
def test_probe_finds_audio_in_any_stream_order(media, audio_first):
    info = AlphaCut.get_video_info(str(media('clip.mp4', audio_first=audio_first)))
    assert info['has_audio'] is True
    assert info['audio_codecs'] == ['aac']


@pytest.mark.parametrize('fmt,ext', [
    ('prores', 'mov'), ('webm', 'webm'), ('mp4', 'mp4'), ('hevc', 'mp4'), ('greenscreen', 'mp4'),
])
def test_export_keeps_one_picture_and_the_sound(media, tmp_path, fmt, ext):
    output = tmp_path / f'out.{ext}'
    _export(media('clip.mp4'), output, fmt)
    assert _kinds(output) == ['audio', 'video']
    assert _video_frames(output) == 10


def test_foreground_alpha_pair_keeps_the_sound(media, tmp_path):
    _export(media('clip.mp4'), tmp_path / 'out.mp4', 'fg_alpha')
    assert _kinds(tmp_path / 'out_fg.mp4') == ['audio', 'video']
    assert _video_frames(tmp_path / 'out_fg.mp4') == 10


@pytest.mark.parametrize('fmt,name', [('mp4', 'out.mp4'), ('fg_alpha', 'out_fg.mp4')])
def test_short_audio_does_not_cut_the_picture(media, tmp_path, fmt, name):
    _export(media('clip.mp4', seconds=4, audio_seconds=1), tmp_path / 'out.mp4', fmt)
    assert _video_frames(tmp_path / name) == 20


@pytest.mark.parametrize('codec', ['libopus', 'flac'])
def test_prores_converts_audio_that_mov_cannot_hold(media, tmp_path, codec):
    _export(media('clip.mkv', codec=codec), tmp_path / 'out.mov', 'prores')
    audio = [s for s in _streams(tmp_path / 'out.mov') if s['codec_type'] == 'audio']
    assert [s['codec_name'] for s in audio] == ['pcm_s24le']


def test_webm_accepts_side_channel_surround(media, tmp_path):
    source = media('clip.mkv', codec='ac3', layout='5.1(side)')
    _export(source, tmp_path / 'out.webm', 'webm')
    assert _kinds(tmp_path / 'out.webm') == ['audio', 'video']


def test_no_audio_strips_the_sound(media, tmp_path):
    _export(media('clip.mp4'), tmp_path / 'out.mp4', 'mp4', '--no-audio')
    assert _kinds(tmp_path / 'out.mp4') == ['video']


@pytest.mark.parametrize('fmt,keep,expected', [
    ('mp4', True, ['audio', 'video']), ('webm', True, ['audio', 'video']),
    ('prores', True, ['audio', 'video']), ('mp4', False, ['video']),
])
def test_chroma_key_audio_follows_the_setting(media, tmp_path, fmt, keep, expected):
    results, errors = [], []
    worker = AlphaCut.ProcessingWorker(
        str(media('clip.mp4')), str(tmp_path / 'keyed.mp4'), 'any', fmt, 0, keep_audio=keep,
        chroma={'color': 'green', 'key': (0, 250, 0)})
    worker.finished.connect(results.append)
    worker.error.connect(errors.append)
    worker.run()
    assert errors == []
    assert _kinds(results[0]) == expected
