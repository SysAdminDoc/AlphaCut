#!/usr/bin/env python3
"""Report real widget geometry in a separate, offscreen application process."""
import ctypes
import json
import os
from pathlib import Path
import sys

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
if sys.platform == 'win32':
    ctypes.windll.user32.SetProcessDPIAware()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import AlphaCut
from PyQt6.QtWidgets import QApplication

app = QApplication(['AlphaCut GUI probe'])
assert app.platformName() == 'offscreen'
app.setStyle('Fusion')
app.setStyleSheet(AlphaCut.DARK_STYLE)
AlphaCut.AlphaCutWindow._check_updates_silent = lambda self: None
AlphaCut.AlphaCutWindow._setup_tray = lambda self: setattr(self, '_tray', None)
window = AlphaCut.AlphaCutWindow()
try:
    window.resize(1320, 960)
    window.show()
    app.processEvents()
    icon = AlphaCut.get_app_icon()
    sizes = {str(size): icon.pixmap(size, size).width() for size in (16, 32, 64, 256)}
    report = {'iconValid': not icon.isNull(), 'iconSizes': sizes,
              'backgroundAlpha': window.grab().toImage().pixelColor(0, 0).alpha(),
              'previewHeight': window.preview.height(),
              'groupHeight': window.preview.parentWidget().height()}
    window.resize(900, 650)
    app.processEvents()
    report['previewBottom'] = window.preview.geometry().bottom()
    report['toolbarTop'] = window.combo_preview_view.geometry().top()
    report['actionsVisible'] = window.btn_start.visibleRegion().boundingRect().height() >= 30
    source = Path(sys.argv[1]).parent / 'test-image.png'
    AlphaCut.Image.new('RGB', (16, 16), '#884422').save(source)
    window._load_video(str(source))
    report['videoOptionsHiddenForImage'] = not window.combo_fmt.isVisible() and not window.quality_control.isVisible()
    Path(sys.argv[1]).write_text(json.dumps(report), encoding='utf-8')
finally:
    window.close()
    app.processEvents()
    app.quit()
