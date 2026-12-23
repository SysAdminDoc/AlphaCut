"""The real window, offscreen, with a stand-in model."""
import json
import os
import subprocess
import time

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PIL import Image

import AlphaCut

qt = pytest.importorskip('PyQt6.QtWidgets')


@pytest.fixture(scope='module')
def app():
    running = qt.QApplication.instance()
    # A failed command line test keeps its windowless Qt app alive, and opening a window on that ends the whole run.
    assert running is None or isinstance(running, qt.QApplication), 'an earlier test left a Qt app without windows'
    return running or qt.QApplication(['AlphaCut tests'])


@pytest.fixture
def requests(monkeypatch):
    """Every address the app tries to open."""
    opened = []

    def refuse(request, *a, **k):
        opened.append(getattr(request, 'full_url', request))
        raise OSError('offline')
    monkeypatch.setattr(AlphaCut.urllib.request, 'urlopen', refuse)
    return opened


def settle(app, done, seconds=60):
    end = time.monotonic() + seconds
    while not done():
        app.processEvents()
        time.sleep(0.01)
        assert time.monotonic() < end, 'timed out'
    app.processEvents()


@pytest.fixture
def open_window(app, requests, monkeypatch, tmp_path):
    home = tmp_path / 'home'
    for name, value in (('APP_DIR', home), ('SETTINGS_FILE', home / 'settings.json'), ('PRESETS_FILE', home / 'presets.json'),
                        ('LOG_FILE', home / 'alphacut.log')):
        monkeypatch.setattr(AlphaCut, name, str(value))
    monkeypatch.setattr(AlphaCut.AlphaCutWindow, '_setup_tray', lambda self: setattr(self, '_tray', None))
    monkeypatch.setattr(AlphaCut, 'available_output_formats', lambda: {**AlphaCut.OUTPUT_FORMATS, 'AV1 on the card': 'av1_nvenc'})
    monkeypatch.setattr(AlphaCut.QColorDialog, 'getColor', lambda *a, **k: pytest.fail('opened a color picker'))
    windows = []

    def make(settings=None):
        home.mkdir(exist_ok=True)
        if settings is not None:
            (home / 'settings.json').write_text(json.dumps(settings), encoding='utf-8')
        windows.append(AlphaCut.AlphaCutWindow())
        settle(app, windows[-1]._encoder_trial.isFinished)
        return windows[-1]
    make.settings = lambda: json.loads((home / 'settings.json').read_text(encoding='utf-8'))
    yield make
    for window in windows:
        window.close()


def test_choices_survive_a_changed_model_list(open_window, monkeypatch):
    first = open_window()
    first.combo_model.setCurrentText('isnet-anime (Anime / Illustration)')
    first.combo_fmt.setCurrentIndex(first.combo_fmt.findData('av1_nvenc'))
    first.sl_quality.setValue(55)
    first.close()

    models = {'New model': AlphaCut.MODELS['u2net (General Purpose)'], **AlphaCut.MODELS}
    monkeypatch.setattr(AlphaCut, 'MODELS', models)
    second = open_window()
    assert second._model_key() == 'isnet-anime (Anime / Illustration)'
    assert second._current_format() == 'av1_nvenc', 'picked once its trial is over'
    assert second.sl_quality.value() == 55


def test_program_picks_the_format(open_window):
    window = open_window()
    for index, (name, fmt) in enumerate(AlphaCut.DESTINATIONS.values(), 1):
        window.combo_dest.setCurrentIndex(index)
        window.combo_dest.activated.emit(index)
        assert window._current_format() == fmt and window.combo_dest.currentText() == name
    window.combo_fmt.setCurrentIndex(window.combo_fmt.findData('gif_anim'))
    assert window.combo_dest.currentIndex() == 0, 'no program is named next to a format it was not picked for'


def test_settings_from_older_versions_are_converted(open_window):
    window = open_window({'model_index': 7, 'format_index': 3, 'naming_index': 2, 'spill_color_index': 1, 'bg_index': 2,
                          'quality': 40, 'recent_files': ['a.mp4'], 'fp16': True})
    assert window._model_key() == 'BiRefNet-portrait (Portraits: High Quality)'
    assert window._current_format() == 'webm' and window.sl_quality.value() == 40
    assert window.combo_naming.currentText() == '{name}_alpha_{date}'
    comp = window._get_compositing_params()
    assert comp['spill_color'] == 'blue' and comp['bg_color'] == (255, 255, 255)
    window._save_settings()
    saved = open_window.settings()
    assert saved['model'] == window._model_key() and saved['recent_files'] == ['a.mp4']
    assert not [key for key in saved if key.endswith('_index')]


def test_interrupted_save_keeps_the_old_settings(open_window, monkeypatch):
    window = open_window({'quality': 40})

    def stop_halfway(data, f, **k):
        f.write('{"quality": 4')
        raise OSError('disk full')
    monkeypatch.setattr(AlphaCut.json, 'dump', stop_halfway)
    window._save_settings()
    assert open_window.settings() == {'quality': 40}


def test_custom_background_comes_back_without_asking(open_window):
    name = next(n for n, value in AlphaCut.BG_COLORS.items() if value == 'custom')
    window = open_window({'background': name, 'bg_color': [10, 20, 30]})
    assert window._get_compositing_params()['bg_color'] == (10, 20, 30)
    window._save_settings()
    assert open_window()._get_compositing_params()['bg_color'] == (10, 20, 30)


def test_update_switch_stops_the_only_automatic_request(open_window, requests, app):
    window = open_window()
    settle(app, window._update_checker.isFinished)
    assert len(requests) == 1 and 'api.github.com' in requests[0]
    window.act_auto_update.trigger()
    assert open_window.settings()['check_updates'] is False
    requests.clear()
    quiet = open_window()
    settle(app, lambda: True)
    assert quiet._update_checker is None and requests == []


@pytest.mark.parametrize('version, flawed', [
    ('8.0.1-full_build-www.gyan.dev', '8.0.1'), ('8.1', '8.1'), ('n7.1.1', '7.1.1'), ('7.0.2-static', '7.0.2'), ('3.4.13', '3.4.13'),
    ('9.0.1-full_build-www.gyan.dev', ''), ('8.0.3', ''), ('8.1.2-tessus', ''), ('9.0', ''), ('10.0', ''),
    ('6.1.1-3ubuntu5', ''), ('5.1.6-0+deb12u1', ''), ('n8.0.1-30-g1234abcdef-20251201', ''), ('N-121938-g0f5bbd3a4c', ''),
    ('2025-12-01-git-1234abcdef-full_build-www.gyan.dev', ''), ('git-2025-12-01-1234abc', ''), ('', '')])
def test_only_releases_with_known_flaws_are_flagged(version, flawed):
    assert AlphaCut.flawed_ffmpeg(version) == flawed


def test_runtime_info_names_a_flawed_ffmpeg(monkeypatch):
    monkeypatch.setattr(AlphaCut, 'find_ffmpeg', lambda: 'ffmpeg')
    monkeypatch.setattr(AlphaCut, 'ffmpeg_version', lambda path: '8.0.1')
    text = AlphaCut._format_runtime_diagnostics(AlphaCut._runtime_diagnostics(['CPUExecutionProvider'], '1'))
    assert 'FFmpeg 8.0.1' in text and 'known security flaws' in text
    monkeypatch.setattr(AlphaCut, 'ffmpeg_version', lambda path: '9.0.1')
    assert 'flaws' not in AlphaCut._format_runtime_diagnostics(AlphaCut._runtime_diagnostics(['CPUExecutionProvider'], '1'))


def test_flawed_ffmpeg_notice_is_shown_until_dismissed(open_window, monkeypatch):
    version = {'now': '8.0.1'}
    monkeypatch.setattr(AlphaCut, 'ffmpeg_version', lambda path: version['now'])
    window = open_window()
    assert not window.ffmpeg_notice.isHidden() and '8.0.1' in window.lbl_ffmpeg.text()
    window.ffmpeg_notice.findChild(qt.QPushButton).click()
    window._save_settings()
    assert window.ffmpeg_notice.isHidden() and open_window().ffmpeg_notice.isHidden()
    version['now'] = '8.1'  # another old release gets its own notice
    assert not open_window().ffmpeg_notice.isHidden()
    version['now'] = '9.0.1'
    assert open_window().ffmpeg_notice.isHidden()


class HalfEngine:
    """Keeps the left half of every frame."""
    failing = False
    device = 'CPU'

    def reset_temporal(self):
        pass

    def predict_mask(self, img, roi=None):
        if self.failing:
            raise RuntimeError('the model stopped')
        mask = Image.new('L', img.size, 0)
        mask.paste(255, (0, 0, img.width // 2, img.height))
        return mask


@pytest.fixture
def video(tmp_path):
    ffmpeg = AlphaCut.find_ffmpeg()
    if not ffmpeg:
        pytest.skip('ffmpeg not available')
    path = tmp_path / 'clip.mkv'
    subprocess.run([ffmpeg, '-v', 'error', '-f', 'lavfi', '-i', 'color=red:s=32x32:r=5:d=1', '-c:v', 'ffv1', str(path)],
                   check=True, capture_output=True)
    return path


def test_video_job_from_start_to_finish_failure_and_cancel(open_window, video, tmp_path, monkeypatch, app):
    engine = HalfEngine()
    monkeypatch.setattr(AlphaCut, 'get_engine', lambda *a, **k: engine)
    monkeypatch.setattr(AlphaCut, '_model_needs_download', lambda key: False)
    out = tmp_path / 'frames'
    out.mkdir()
    monkeypatch.setattr(AlphaCut.QFileDialog, 'getExistingDirectory', lambda *a, **k: str(out))
    window = open_window()
    toasts = []
    monkeypatch.setattr(window, '_toast_msg', lambda text, duration=0: toasts.append(text))
    window._load_video(str(video))
    window.combo_fmt.setCurrentIndex(window.combo_fmt.findData('png_seq'))

    def run(cancel=False):
        window._start()
        assert not window.btn_start.isEnabled()
        if cancel:
            window._cancel()
        settle(app, lambda: window.btn_start.isEnabled() and window._worker.isFinished())

    run()
    frame = Image.open(sorted(out.iterdir())[0])
    assert len(os.listdir(out)) == 5 and frame.getpixel((4, 4))[3] == 255 and frame.getpixel((28, 4))[3] == 0
    assert window._last_output == str(out)
    frame.close()

    engine.failing = True
    toasts.clear()
    run()
    assert any('the model stopped' in text for text in toasts)

    engine.failing = False
    for path in out.iterdir():
        path.unlink()
    run(cancel=True)
    assert os.listdir(out) == []
