#!/usr/bin/env python3
"""Offscreen release acceptance using the real application and inference workers."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def run_review(product, app, input_path, output_dir):
    sys.excepthook = sys.__excepthook__
    if app.platformName() != 'offscreen':
        raise RuntimeError('Release review requires the offscreen Qt backend')
    profile = Path(os.environ['ALPHACUT_REVIEW_PROFILE']).resolve()
    if Path(product.APP_DIR).resolve().parent != profile:
        raise RuntimeError('Release review requires its own application profile')
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = Path(input_path).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    from PyQt6.QtGui import QFont, QFontDatabase
    for name in ('segoeui.ttf', 'segoeuib.ttf', 'seguisb.ttf', 'consola.ttf'):
        font = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts' / name
        if font.is_file():
            QFontDatabase.addApplicationFont(str(font))
    app.setFont(QFont('Segoe UI', 10))
    product.AlphaCutWindow._check_updates_silent = lambda self: None
    product.AlphaCutWindow._setup_tray = lambda self: setattr(self, '_tray', None)
    original_picker = product.QFileDialog.getSaveFileName
    product.QFileDialog.getSaveFileName = lambda *a, **k: (str(output / 'cutout.png'), 'PNG (*.png)')
    window = product.AlphaCutWindow()
    captures = []
    checks = []

    def pump(seconds=.15):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            app.processEvents()
            time.sleep(.01)

    def wait_for(predicate, label):
        deadline = time.monotonic() + 90
        while not predicate():
            if time.monotonic() > deadline:
                raise TimeoutError(label + ': ' + window.log_view.toPlainText())
            pump(.05)
        pump(.2)
        checks.append(label)

    def capture(name):
        pump(.3)
        window._toast.hide()
        image = window.grab()
        file = output / (name + '.png')
        assert image.save(str(file))
        captures.append({'file': file.name, 'width': image.width(), 'height': image.height(),
                         'sha256': hashlib.sha256(file.read_bytes()).hexdigest(),
                         'logicalSize': [window.width(), window.height()],
                         'devicePixelRatio': image.devicePixelRatio()})

    try:
        assert not product.get_app_icon().isNull()
        assert len(product.MODELS) == 12
        assert (Path(product.__file__).parent / 'locale_template.json').is_file()
        window.resize(1320, 960)
        window.show()
        pump()
        capture('00-empty')
        window.combo_model.setCurrentText(product._resolve_model('u2net'))
        window._load_video(str(source))
        assert window._is_image and not window.combo_fmt.isVisible()
        assert window.btn_preview.isEnabled()
        window.btn_preview.click()
        wait_for(lambda: window._preview_worker is not None and not window._preview_worker.isRunning(),
                 'Actual CPU model preview completed')
        assert 'Preview ready' in window.lbl_status.text()
        assert window.preview.height() >= window.preview.parentWidget().height() * .55
        capture('01-comparison')
        window.combo_preview_view.setCurrentIndex(window.combo_preview_view.findData('mask_gray'))
        capture('02-mask')
        window.combo_preview_view.setCurrentIndex(window.combo_preview_view.findData('result'))
        window.btn_start.click()
        wait_for(lambda: window._worker is not None and not window._worker.isRunning(),
                 'Actual GUI image export completed')
        assert window._last_output == str(output / 'cutout.png')
        result = product.Image.open(output / 'cutout.png')
        result.load()
        assert result.mode == 'RGBA' and result.getchannel('A').getextrema() == (0, 255)
        assert result.size == product.Image.open(source).size
        assert window.progress_bar.value() == 100
        capture('03-export')
        window.resize(900, 650)
        pump()
        assert window.btn_start.isVisible() and window.btn_start.visibleRegion().boundingRect().height() > 30
        assert window.preview.geometry().bottom() < window.combo_preview_view.geometry().top()
        capture('04-narrow')
        checks += ['12 packaged registry models', 'Locale template present', 'App icon decodes',
                   'Expanded preview', 'PNG image output is labelled correctly',
                   'Full-resolution RGBA export with genuine alpha', 'Actions visible at 900x650',
                   'Preview and toolbar do not overlap at 900x650']
        report = {'version': product.__version__, 'frozen': bool(getattr(sys, 'frozen', False)),
                  'backend': app.platformName(), 'realModelInference': True,
                  'model': 'u2net', 'providers': product.ort.get_available_providers(),
                  'inputSha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                  'outputSha256': hashlib.sha256((output / 'cutout.png').read_bytes()).hexdigest(),
                  'modelSha256': hashlib.sha256((Path(product.MODELS_DIR) / 'u2net.onnx').read_bytes()).hexdigest(),
                  'checks': checks, 'captures': captures,
                  'limits': ['Offscreen Qt rendering, not active-screen automation',
                             'Generated input photograph; inference and saved output are real',
                             'Save-picker return path supplied by this harness',
                             'System tray and startup update checks disabled for this review']}
        if report['frozen']:
            report['executableSha256'] = hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest()
        (output / 'verification.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    finally:
        product.QFileDialog.getSaveFileName = original_picker
        window.close()
        pump()
        app.quit()
