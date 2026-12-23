#!/usr/bin/env python3
"""
AlphaCut v1.6.14: AI Video Background Removal
Direct ONNX inference with local mask editing and compositing.

Dependencies: PyQt6, numpy, Pillow, onnxruntime, scipy (install with requirements.txt)
External: FFmpeg (must be on PATH)

MIT License: Copyright (c) 2025-2026 SysAdminDoc
https://github.com/SysAdminDoc/AlphaCut
"""

import multiprocessing
multiprocessing.freeze_support()

__version__ = "1.6.14"

import sys, os, re, subprocess, shutil, json, tempfile, time, traceback, glob, argparse, hashlib, functools
import threading, queue
import urllib.request, urllib.error
from collections import deque
from concurrent.futures import ThreadPoolExecutor

# Windows: suppress console windows from FFmpeg subprocesses
_SUBPROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0
_FFMPEG_TIMEOUT = 120  # seconds for a quick question to FFmpeg, enough for a PC that's busy with other work

# ═══════════════════════════════════════════════════════════════════════════════
# CRASH HANDLER
# ═══════════════════════════════════════════════════════════════════════════════
def _exception_handler(exc_type, exc_value, exc_tb):
    if issubclass(exc_type, KeyboardInterrupt):
        os._exit(130)
    msg = ''.join(traceback.format_exception(exc_type, exc_value, exc_tb))
    # Not beside the program: an installed copy can't write there, and the one-file build's folder is deleted on exit.
    crash_file = os.path.join(os.path.expanduser('~'), '.alphacut', 'crash.log')
    try:
        os.makedirs(os.path.dirname(crash_file), exist_ok=True)
        with open(crash_file, 'w', encoding='utf-8') as f:
            f.write(f"AlphaCut {__version__}, {time.strftime('%Y-%m-%d %H:%M:%S')}\n{msg}")
    except OSError:
        crash_file = 'could not be written'
    if sys.stderr:
        print(f"{msg}\nCrash log: {crash_file}", file=sys.stderr, flush=True)
    if sys.platform == 'win32' and not _CLI_MODE:
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(0, f"Crash log: {crash_file}\n\n{msg[:800]}", "AlphaCut: Fatal Error", 0x10)
        except Exception:
            pass
    os._exit(1)

def _is_cli_mode():
    """Detect CLI/pipe mode from sys.argv before full arg parsing."""
    flags = ['-i', '--input', '--pipe', '--watch-folder', '--version', '--runtime-info', '-h', '--help']
    return any(arg == flag or arg.startswith(flag + '=') for arg in sys.argv for flag in flags)

_CLI_MODE = _is_cli_mode()

# File names can hold any letter, but Windows gives redirected output a code page that can't.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(encoding='utf-8', errors='backslashreplace')

if os.environ.get('QT_QPA_PLATFORM') != 'offscreen':
    sys.excepthook = _exception_handler


# ═══════════════════════════════════════════════════════════════════════════════
# BOOTSTRAP
# ═══════════════════════════════════════════════════════════════════════════════


ACCELERATOR_INSTALL_PROFILES = {
    'cpu': {
        'label': 'CPU',
        'provider': 'CPUExecutionProvider',
        'gui': 'requirements.txt',
        'cli': 'requirements-cli.txt',
        'package': 'onnxruntime',
    },
    'cuda': {
        'label': 'CUDA',
        'provider': 'CUDAExecutionProvider',
        'gui': 'requirements-cuda.txt',
        'cli': 'requirements-cli-cuda.txt',
        'package': 'onnxruntime-gpu',
    },
    'directml': {
        'label': 'DirectML',
        'provider': 'DmlExecutionProvider',
        'gui': 'requirements-directml.txt',
        'cli': 'requirements-cli-directml.txt',
        'package': 'onnxruntime-directml',
    },
    'coreml': {
        'label': 'CoreML',
        'provider': 'CoreMLExecutionProvider',
        'gui': 'requirements-coreml.txt',
        'cli': 'requirements-cli-coreml.txt',
        'package': 'onnxruntime',
    },
}


@functools.lru_cache(maxsize=1)
def _cuda_problem():
    """Return why the installed CUDA package can't run here, or '' when its libraries load."""
    import contextlib, ctypes, io
    import onnxruntime
    try:
        from onnxruntime.capi.build_and_package_info import cuda_version
        major = int(str(cuda_version).split('.')[0])
    except (ImportError, ValueError):
        major = 12
    if hasattr(onnxruntime, 'preload_dlls'):
        # Finds the NVIDIA packages the CUDA profile installs. It prints about each file it can't find.
        with contextlib.redirect_stdout(io.StringIO()):
            onnxruntime.preload_dlls()
    try:
        if sys.platform == 'win32':
            ctypes.WinDLL(f'cublasLt64_{major}.dll')
        else:
            ctypes.CDLL(f'libcublasLt.so.{major}')
        return ''
    except OSError as error:
        return (f'CUDA is installed but its CUDA {major} libraries could not load ({error}). Reinstall requirements-cuda.txt '
                'or requirements-cli-cuda.txt and update the NVIDIA driver.')


def _file_version(path):
    """Return a Windows file's version as four numbers, or zeros when it has none."""
    import ctypes, struct
    api = ctypes.WinDLL('version')
    size = api.GetFileVersionInfoSizeW(path, None)
    data = ctypes.create_string_buffer(max(size, 1))
    block, length = ctypes.c_void_p(), ctypes.c_uint()
    if not (size and api.GetFileVersionInfoW(path, 0, size, data)
            and api.VerQueryValueW(data, '\\', ctypes.byref(block), ctypes.byref(length))):
        return (0, 0, 0, 0)
    high, low = struct.unpack_from('<2I', ctypes.string_at(block, length.value), 8)
    return (high >> 16, high & 0xFFFF, low >> 16, low & 0xFFFF)


@functools.lru_cache(maxsize=1)
def _directml_problem():
    """Return why DirectML can't run here, or ''. Loading one that's too old ends the program, so check first."""
    import onnxruntime
    if os.path.isfile(os.path.join(os.path.dirname(onnxruntime.__file__), 'capi', 'DirectML.dll')):
        return ''  # the DirectML profile brings its own copy
    version = _file_version(os.path.join(os.environ.get('SystemRoot', r'C:\Windows'), 'System32', 'DirectML.dll'))
    if version >= (1, 15):
        return ''
    return (f"The graphics card can't be used because this Windows has DirectML {'.'.join(map(str, version[:3]))} and "
            "AlphaCut needs 1.15. Install the latest Windows 11 updates.")


def _runtime_diagnostics(available_providers=None, ort_version=None, platform_name=None):
    """Return ONNX Runtime provider status and install guidance."""
    platform_name = platform_name or sys.platform
    providers = list(available_providers or [])
    active = []
    notes = []

    if 'CUDAExecutionProvider' in providers:
        problem = _cuda_problem()
        if problem:
            notes.append(problem)
        else:
            active.append('CUDA')
    else:
        notes.append('CUDA unavailable: install requirements-cuda.txt or requirements-cli-cuda.txt on a PC with an NVIDIA GPU.')

    if 'DmlExecutionProvider' in providers:
        problem = _directml_problem()
        if problem:
            notes.append(problem)
        else:
            active.append('DirectML')
    elif platform_name == 'win32':
        notes.append('DirectML unavailable: install requirements-directml.txt or requirements-cli-directml.txt on Windows.')

    if 'CoreMLExecutionProvider' in providers and platform_name == 'darwin':
        active.append('CoreML')
    elif platform_name == 'darwin':
        notes.append('CoreML unavailable: install requirements-coreml.txt or requirements-cli-coreml.txt on macOS.')

    if not active:
        active.append('CPU')

    return {
        'version': ort_version or 'unknown',
        'providers': providers,
        'active': active,
        'summary': ', '.join(active),
        'notes': notes,
    }


# The first release in each FFmpeg branch with the fixes listed on ffmpeg.org/security.html (read 2026-12-23)
FFMPEG_FIXED = {(9, 0): 0, (8, 1): 2, (8, 0): 3, (7, 1): 2, (7, 0): 3, (6, 1): 3, (6, 0): 1, (5, 1): 7, (5, 0): 3,
                (4, 4): 6, (4, 3): 9, (4, 2): 11}


@functools.lru_cache(maxsize=None)
def ffmpeg_version(ffmpeg):
    """Return the version FFmpeg reports, such as '9.0.1-full_build-www.gyan.dev', or ''."""
    try:
        text = subprocess.run([ffmpeg, '-version'], stdin=subprocess.DEVNULL, capture_output=True, timeout=20,
                              creationflags=_SUBPROCESS_FLAGS).stdout.decode('utf-8', 'replace')
    except (OSError, subprocess.SubprocessError):
        return ''
    return (re.match(r'ffmpeg version (\S+)', text) or ['', ''])[1]


def flawed_ffmpeg(version):
    """Return the release number, such as '8.0.1', when it has published security flaws, or ''.

    Development builds and Linux distribution packages (6.1.1-3ubuntu5) pass. Their number doesn't tell what's fixed."""
    release = re.match(r'n?((\d+)\.(\d+)(?:\.(\d+))?)(?![.\d]|-\d)', version)
    if not release:
        return ''
    branch, patch = (int(release[2]), int(release[3])), int(release[4] or 0)
    flawed = patch < FFMPEG_FIXED[branch] if branch in FFMPEG_FIXED else branch < min(FFMPEG_FIXED)
    return release[1] if flawed else ''


def _format_runtime_diagnostics(diagnostics=None, include_notes=True):
    if diagnostics is None:
        import onnxruntime as _ort
        diagnostics = _runtime_diagnostics(_ort.get_available_providers(), _ort.__version__)
    providers = diagnostics.get('providers') or ['none']
    lines = [
        f"ONNX Runtime {diagnostics.get('version', 'unknown')} | active: {diagnostics.get('summary', 'CPU')}",
        f"Providers: {', '.join(providers)}",
    ]
    if include_notes:
        for note in diagnostics.get('notes', []):
            lines.append(f"Runtime note: {note}")
        ffmpeg = find_ffmpeg()
        lines.append(f"FFmpeg {ffmpeg_version(ffmpeg) or 'version unknown'}" if ffmpeg else "FFmpeg: not found")
        if ffmpeg and flawed_ffmpeg(ffmpeg_version(ffmpeg)):
            lines.append("FFmpeg note: this release has known security flaws. Get the latest from https://ffmpeg.org/download.html")
        profiles = ', '.join(
            f"{profile['label']}={profile['gui']}/{profile['cli']}"
            for profile in ACCELERATOR_INSTALL_PROFILES.values()
        )
        lines.append(f"Install profiles: {profiles}")
    return "\n".join(lines)


def _bootstrap():
    """Validate the installed environment without changing it at startup."""
    if sys.version_info < (3, 12):
        print("Python 3.12+ required", file=sys.stderr)
        sys.exit(1)
    deps = [('PIL', 'Pillow'), ('numpy', 'numpy'),
            ('scipy', 'scipy'), ('onnxruntime', 'onnxruntime')]
    if not _CLI_MODE:
        deps.insert(0, ('PyQt6', 'PyQt6'))
    missing = []
    for mod, pkg in deps:
        try:
            __import__(mod)
        except (ImportError, OSError) as error:
            missing.append(f"{pkg}: {error}")
    if missing:
        print("Required dependencies could not load:\n" + "\n".join(missing), file=sys.stderr)
        if getattr(sys, 'frozen', False):
            print("Reinstall the complete AlphaCut Windows download. No packages were changed.", file=sys.stderr)
        else:
            profile = 'requirements-cli.txt' if _CLI_MODE else 'requirements.txt'
            print(f"Install the documented environment with: python -m pip install -r {profile}", file=sys.stderr)
        sys.exit(1)
    import onnxruntime as ort
    ort.set_default_logger_severity(3)
    diagnostics = _runtime_diagnostics(ort.get_available_providers(), ort.__version__)
    stream = sys.stderr if any(a in sys.argv for a in ['--pipe', '--json']) else sys.stdout
    if '--runtime-info' not in sys.argv:
        print(_format_runtime_diagnostics(diagnostics, include_notes=False), file=stream)
        for note in diagnostics['notes']:
            print(f"Runtime note: {note}", file=stream)

_bootstrap()

# ═══════════════════════════════════════════════════════════════════════════════
# IMPORTS
# ═══════════════════════════════════════════════════════════════════════════════
import math
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageOps, ImageSequence
from scipy.ndimage import gaussian_filter, binary_erosion, binary_dilation, uniform_filter
import onnxruntime as ort
_HAS_QT = False
try:
    from PyQt6.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
        QPushButton, QProgressBar, QComboBox, QFileDialog, QGroupBox, QGridLayout,
        QTextEdit, QSpinBox, QSlider, QCheckBox, QGraphicsOpacityEffect,
        QSystemTrayIcon, QMenu, QTableWidget, QTableWidgetItem, QHeaderView,
        QAbstractItemView, QLineEdit, QColorDialog, QDialog, QDialogButtonBox,
        QScrollArea, QProgressDialog
    )
    from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer, QPropertyAnimation, QEasingCurve, QUrl, QObject, QEvent, QMimeData
    from PyQt6.QtGui import (
        QPixmap, QImage, QPainter, QColor, QDragEnterEvent, QDropEvent, QPalette,
        QIcon, QAction, QMouseEvent, QPen, QClipboard, QDesktopServices, QDrag,
        QKeySequence
    )
    _HAS_QT = True
except ImportError:
    if not _CLI_MODE:
        raise
    # CLI/pipe mode without PyQt6: provide minimal stubs for worker classes
    import signal as _signal_mod
    class _QtStub:
        """Minimal stub so worker class definitions don't fail at parse time."""
        class _Signal:
            def __init__(self, *args): pass
            def connect(self, fn): self._fn = fn
            def emit(self, *args):
                if hasattr(self, '_fn'): self._fn(*args)
        def __getattr__(self, name): return type(self)()
        def __call__(self, *a, **kw): return self
    class QThread:
        """Stub QThread for CLI mode: runs synchronously."""
        def __init__(self, parent=None): pass
        def start(self): self.run()
        def isRunning(self): return False
        def quit(self): pass
        def wait(self, ms=0): pass
    class QObject:
        def __init__(self, parent=None): pass
    pyqtSignal = _QtStub._Signal
    QTimer = _QtStub()
    QEvent = _QtStub()
    QMimeData = _QtStub()
    QPropertyAnimation = _QtStub()
    QEasingCurve = _QtStub()
    QUrl = _QtStub()
    Qt = _QtStub()
    class _WidgetStub:
        def __init__(self, *args, **kwargs): pass
        def __getattr__(self, name): return _QtStub()
        def __call__(self, *args, **kwargs): return self
    QApplication = QMainWindow = QWidget = QLabel = QPushButton = QProgressBar = QComboBox = _WidgetStub
    QFileDialog = QGroupBox = QTableWidget = QTableWidgetItem = QHeaderView = _WidgetStub
    QAbstractItemView = QLineEdit = QColorDialog = QDialog = QDialogButtonBox = _WidgetStub
    QScrollArea = QSystemTrayIcon = QMenu = QGraphicsOpacityEffect = _WidgetStub
    QSpinBox = QSlider = QCheckBox = QTextEdit = QGridLayout = QVBoxLayout = QHBoxLayout = _WidgetStub
    QPixmap = QImage = QPainter = QColor = QPalette = QIcon = QAction = QPen = QClipboard = _WidgetStub
    QDesktopServices = QDrag = QKeySequence = QDragEnterEvent = QDropEvent = QMouseEvent = _WidgetStub

# ═══════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════════
APP_NAME = "AlphaCut"
APP_VERSION = __version__
APP_DIR = os.path.join(os.path.expanduser("~"), ".alphacut")
SETTINGS_FILE = os.path.join(APP_DIR, "settings.json")
PRESETS_FILE = os.path.join(APP_DIR, "presets.json")
MODELS_DIR = os.path.join(APP_DIR, "models")
LOG_FILE = os.path.join(APP_DIR, "alphacut.log")
GITHUB_REPO = "SysAdminDoc/AlphaCut"
GITHUB_RELEASES_URL = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"

MODEL_BASE = "https://github.com/danielgatis/rembg/releases/download/v0.0.0"

def _log_warning(message):
    """Write non-fatal diagnostics to stderr and the AlphaCut log file."""
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] WARNING: {message}"
    try:
        print(line, file=sys.stderr)
    except Exception:
        return
    try:
        os.makedirs(APP_DIR, exist_ok=True)
        with open(LOG_FILE, 'a', encoding='utf-8') as f:
            f.write(line + "\n")
    except OSError:
        return

def _validate_sha256(value, model_name="model"):
    """Validate and normalize an expected SHA-256 digest."""
    digest = str(value or '').strip().lower()
    if len(digest) != 64 or any(ch not in '0123456789abcdef' for ch in digest):
        raise ValueError(f"Model registry entry {model_name!r} is missing a valid sha256")
    return digest

def _load_model_registry():
    """Load model registry from models.json, falling back to hardcoded defaults."""
    registry_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models.json')
    try:
        with open(registry_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        base = data.get('base_url', MODEL_BASE)
        models = {}
        for m in data.get('models', []):
            url = m['url'].replace('{base_url}', base)
            expected_hash = _validate_sha256(m.get('sha256'), m.get('name') or m.get('file'))
            models[m['label']] = {
                'file': m['file'], 'url': url,
                'size': tuple(m['input_size']), 'mean': tuple(m['mean']),
                'std': tuple(m['std']), 'sigmoid': m.get('sigmoid', False),
                'sha256': expected_hash, 'min_response': m.get('min_response', 0),
            }
        if models:
            return models
    except Exception as e:
        if os.path.isfile(registry_path):
            _log_warning(f"Model registry load failed: {e}")
            raise
    return {
        "u2net_human_seg (People)": {
            "file": "u2net_human_seg.onnx", "url": f"{MODEL_BASE}/u2net_human_seg.onnx",
            "size": (320, 320), "mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225), "sigmoid": False,
            "sha256": "01eb6a29a5c4d8edb30b56adad9bb3a2a0535338e480724a213e0acfd2d1c73c",
        },
        "u2net (General Purpose)": {
            "file": "u2net.onnx", "url": f"{MODEL_BASE}/u2net.onnx",
            "size": (320, 320), "mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225), "sigmoid": False,
            "sha256": "8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491",
        },
        "u2netp (Lightweight)": {
            "file": "u2netp.onnx", "url": f"{MODEL_BASE}/u2netp.onnx",
            "size": (320, 320), "mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225), "sigmoid": False,
            "sha256": "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8",
        },
        "silueta (People: Lightweight)": {
            "file": "silueta.onnx", "url": f"{MODEL_BASE}/silueta.onnx",
            "size": (320, 320), "mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225), "sigmoid": False,
            "sha256": "75da6c8d2f8096ec743d071951be73b4a8bc7b3e51d9a6625d63644f90ffeedb",
        },
        "isnet-general-use (General: High Quality)": {
            "file": "isnet-general-use.onnx", "url": f"{MODEL_BASE}/isnet-general-use.onnx",
            "size": (1024, 1024), "mean": (0.5, 0.5, 0.5), "std": (1.0, 1.0, 1.0), "sigmoid": False,
            "sha256": "60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a",
        },
        "isnet-anime (Anime / Illustration)": {
            "file": "isnet-anime.onnx", "url": f"{MODEL_BASE}/isnet-anime.onnx",
            "size": (1024, 1024), "mean": (0.5, 0.5, 0.5), "std": (1.0, 1.0, 1.0), "sigmoid": False,
            "sha256": "f15622d853e8260172812b657053460e20806f04b9e05147d49af7bed31a6e99",
        },
        "BiRefNet-general (General)": {
            "file": "birefnet-general.onnx", "url": f"{MODEL_BASE}/BiRefNet-general-epoch_244.onnx",
            "size": (1024, 1024), "mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225), "sigmoid": True,
            "sha256": "58f621f00f5d756097615970a88a791584600dcf7c45b18a0a6267535a1ebd3c",
        },
        "BiRefNet-portrait (Portraits: High Quality)": {
            "file": "birefnet-portrait.onnx", "url": f"{MODEL_BASE}/BiRefNet-portrait-epoch_150.onnx",
            "size": (1024, 1024), "mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225), "sigmoid": True,
            "sha256": "1ba1c8ff5a7bbfadc8d8d13fb11d7be793f91f23d9d466549e37a854f6668f99",
        },
    }

MODELS = _load_model_registry()

OUTPUT_FORMATS = {
    "MP4 H.264 (.mp4): Smallest": "mp4",
    "MP4 H.265/HEVC (.mp4): Better Quality": "hevc",
    "MP4 AV1 (.mp4): Best Compression": "av1",
    "WebM VP9 + Alpha (.webm)": "webm",
    "Animated WebP (.webp): Short Clips": "webp_anim",
    "Animated GIF (.gif): Web Compatible": "gif_anim",
    "MP4 + Green Screen (.mp4)": "greenscreen",
    "ProRes 4444 + Alpha (.mov)": "prores",
    "Matte Only: Grayscale (.mov)": "matte",
    "FG + Alpha Pair (.mp4): NLE Import": "fg_alpha",
    "PNG Image Sequence": "png_seq",
}

# What each program opens with the background really gone: name on the command line -> (name in the window, format).
# Reports disagree about transparent video in CapCut, but its chroma key works on a green screen.
DESTINATIONS = {
    'premiere': ('Adobe Premiere Pro', 'prores'), 'after-effects': ('Adobe After Effects', 'prores'),
    'resolve': ('DaVinci Resolve', 'prores'), 'final-cut': ('Final Cut Pro', 'prores'),
    'capcut': ('CapCut', 'greenscreen'), 'obs': ('OBS Studio', 'webm'), 'web': ('Web page', 'webm'),
}
ALPHA_FORMATS = {'prores', 'webm', 'webp_anim', 'gif_anim'}

HARDWARE_OUTPUT_FORMATS = {
    "MP4 H.264 NVENC (.mp4) - NVIDIA GPU": "mp4_nvenc",
    "MP4 H.265/HEVC NVENC (.mp4) - NVIDIA GPU": "hevc_nvenc",
    "MP4 AV1 NVENC (.mp4) - NVIDIA GPU": "av1_nvenc",
    "MP4 H.264 QSV (.mp4) - Intel GPU": "mp4_qsv",
    "MP4 H.265/HEVC QSV (.mp4) - Intel GPU": "hevc_qsv",
}
# The FFmpeg encoder behind each hardware format.
HARDWARE_ENCODERS = {
    'mp4_nvenc': 'h264_nvenc', 'hevc_nvenc': 'hevc_nvenc', 'av1_nvenc': 'av1_nvenc',
    'mp4_qsv': 'h264_qsv', 'hevc_qsv': 'hevc_qsv',
}

OUTPUT_EXTENSIONS = {
    'prores': '.mov', 'webm': '.webm', 'png_seq': '', 'greenscreen': '.mp4',
    'matte': '.mov', 'mp4': '.mp4', 'hevc': '.mp4', 'webp_anim': '.webp',
    'gif_anim': '.gif', 'fg_alpha': '.mp4', 'av1': '.mp4', 'png': '.png',
    'mp4_nvenc': '.mp4', 'hevc_nvenc': '.mp4', 'av1_nvenc': '.mp4', 'mp4_qsv': '.mp4', 'hevc_qsv': '.mp4',
}

ALL_OUTPUT_FORMAT_VALUES = tuple(dict.fromkeys(
    list(OUTPUT_FORMATS.values()) + list(HARDWARE_OUTPUT_FORMATS.values())
))
_HW_ENCODER_CACHE = None

VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv', '.wmv', '.m4v', '.ts', '.mts'}
IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif', '.webp'}
SEQUENCE_EXTENSIONS = IMAGE_EXTENSIONS | {'.exr', '.tga'}
_SEQUENCES = {}  # numbered frames opened as one video: name -> how FFmpeg opens them and which files they are


def is_image(path):
    return os.path.splitext(path)[1].lower() in IMAGE_EXTENSIONS and path not in _SEQUENCES

def is_video(path):
    return os.path.splitext(path)[1].lower() in VIDEO_EXTENSIONS or path in _SEQUENCES

def source_exists(path):
    return path in _SEQUENCES or os.path.isfile(path)

def input_args(path):
    """Return FFmpeg's arguments for opening a video file or a sequence."""
    return _SEQUENCES[path]['args'] if path in _SEQUENCES else ['-i', path]

def media_files(folder, skip=()):
    """Return the videos and photos in *folder* and everything below it, in name order. *skip* lists folders to leave out."""
    skip = {os.path.normcase(os.path.abspath(path)) for path in skip}
    found = []
    for root, folders, names in os.walk(folder):
        folders[:] = sorted((name for name in folders if not name.startswith('.')
                             and os.path.normcase(os.path.abspath(os.path.join(root, name))) not in skip), key=str.lower)
        found += [os.path.join(root, name) for name in sorted(names, key=str.lower)
                  if not name.startswith('.') and (is_image(name) or is_video(name))]
    return found

def _number_ranges(numbers, most=8):
    """Turn [3, 7, 8, 9] into '3, 7-9'."""
    ranges = []
    for number in numbers:
        if ranges and ranges[-1][1] == number - 1:
            ranges[-1][1] = number
        else:
            ranges.append([number, number])
    text = ', '.join(str(a) if a == b else f'{a}-{b}' for a, b in ranges[:most])
    return text + (f' and {len(ranges) - most} more gaps' if len(ranges) > most else '')

def open_sequence(path, fps):
    """Open numbered frames as one video and return the name that stands for it from then on.

    *path* is any one of the frames, or a folder that holds a single sequence."""
    folder, chosen = (path, '') if os.path.isdir(path) else os.path.split(path)
    folder = os.path.abspath(folder)
    groups = {}
    for name in os.listdir(folder) if os.path.isdir(folder) else ():
        match = re.fullmatch(r'(.*?)(\d+)(\.[^.]+)', name)
        if match and match[3].lower() in SEQUENCE_EXTENSIONS:
            groups.setdefault((match[1], match[3]), {})[name] = match[2]
    groups = {key: names for key, names in groups.items() if len(names) > 1 and (not chosen or chosen in names)}
    if len(groups) != 1:
        raise JobError(f"{path} holds {len(groups)} numbered sequences. Pick one of the frames instead." if groups else
                       f"No numbered frames such as shot_0001.png were found for {path}.")
    ((prefix, ext), names), = groups.items()
    width = min(map(len, names.values()))
    frames = sorted(int(digits) for digits in names.values() if digits == f'{int(digits):0{width}d}')
    missing = sorted(set(range(frames[0], frames[-1] + 1)) - set(frames))
    if missing:
        raise JobError(f"Frames are missing from this sequence: {_number_ranges(missing)}.")
    if not fps > 0:
        raise JobError("A sequence needs a frame rate above 0.")
    title = prefix.rstrip('_-. ') or os.path.basename(folder)
    source = os.path.join(folder, f'{title} (frames {frames[0]}-{frames[-1]}){ext}')
    pattern = os.path.join(folder, prefix).replace('%', '%%') + f'%0{width}d{ext}'
    _SEQUENCES[source] = {
        'args': ['-f', 'image2', '-framerate', str(fps), '-start_number', str(frames[0]), '-i', pattern],
        'fps': fps, 'files': [os.path.join(folder, f'{prefix}{number:0{width}d}{ext}') for number in frames]}
    return source
WATCH_STATE_FILENAME = ".alphacut-watch-state.json"

BG_COLORS = {
    "None (Transparent)": None,
    "Solid: Black": (0, 0, 0),
    "Solid: White": (255, 255, 255),
    "Solid: Green (#00FF00)": (0, 255, 0),
    "Solid: Blue (#0000FF)": (0, 0, 255),
    "Solid: Gray (#808080)": (128, 128, 128),
    "Custom Color...": "custom",
    "Image File...": "image",
}

BG_COLOR_LOCALE_KEYS = {
    "None (Transparent)": "transparent",
    "Solid: Black": "black",
    "Solid: White": "white",
    "Solid: Green (#00FF00)": "green",
    "Solid: Blue (#0000FF)": "blue",
    "Solid: Gray (#808080)": "gray",
    "Custom Color...": "custom",
    "Image File...": "image",
}

SMART_PRESETS = {
    "Person talking to camera": "u2net_human_seg (People)", "Full body / movement": "silueta (People: Lightweight)",
    "General object / product": "u2net (General Purpose)", "Anime / illustration": "isnet-anime (Anime / Illustration)",
    "Detailed cutout": "BiRefNet-general (General)",
}

SMART_PRESET_LOCALE_KEYS = {
    "Person talking to camera": "person_talking",
    "Full body / movement": "full_body",
    "General object / product": "general_object",
    "Anime / illustration": "anime",
    "Detailed cutout": "best_quality",
}

# Auto-naming tokens: {name} {model} {format} {date} {time}
SPILL_COLORS = ['green', 'blue', 'red']

NAMING_PATTERNS = [
    "{name}_alphacut",
    "{name}_{model}",
    "{name}_alpha_{date}",
    "{name}_{format}",
]

# ═══════════════════════════════════════════════════════════════════════════════
# i18n SCAFFOLD
# ═══════════════════════════════════════════════════════════════════════════════
def format_extension(fmt):
    """Return the output extension for a format id."""
    return OUTPUT_EXTENSIONS.get(fmt, '.mov')

def normalize_encoder_format(fmt):
    """Map hardware encoder variants to their equivalent size/extension family."""
    return {
        'mp4_nvenc': 'mp4',
        'mp4_qsv': 'mp4',
        'hevc_nvenc': 'hevc',
        'hevc_qsv': 'hevc',
        'av1_nvenc': 'av1',
    }.get(fmt, fmt)

# What goes behind the subject in formats that can't store transparency.
FLATTEN_COLORS = {'mp4': (0, 0, 0), 'hevc': (0, 0, 0), 'av1': (0, 0, 0), 'greenscreen': (0, 255, 0)}

_MOV_COPY_AUDIO = {'aac', 'mp3', 'alac', 'ac3', 'eac3'}

def audio_codec_args(fmt, audio_codecs):
    """Return FFmpeg audio options that the output container can hold."""
    family = normalize_encoder_format(fmt)
    if family == 'webm':
        # libopus refuses side-channel surround layouts, so map them to standard ones.
        return ['-af', 'aformat=channel_layouts=7.1|5.1|stereo|mono', '-c:a', 'libopus']
    if family == 'prores':
        if all(c in _MOV_COPY_AUDIO or c.startswith('pcm_') for c in audio_codecs):
            return ['-c:a', 'copy']
        return ['-c:a', 'pcm_s24le']
    return ['-c:a', 'aac']

def video_codec_args(fmt, quality):
    """Return (codec options, pixel format, quality note) for an encoded video format.

    *quality* runs from 0 (smallest file) to 100 (best picture)."""
    q = max(0, min(100, quality)) / 100
    mp4 = ['-movflags', '+faststart']
    hvc1 = [*mp4, '-tag:v', 'hvc1']
    if fmt == 'prores':
        bpm = int(800 + q ** 1.5 * 7200)
        return (['-c:v', 'prores_ks', '-profile:v', '4444', '-vendor', 'apl0', '-bits_per_mb', str(bpm)],
                'yuva444p10le', f"bits_per_mb={bpm}")
    if fmt == 'matte':
        return ['-c:v', 'prores_ks', '-profile:v', '0'], 'yuv422p10le', "ProRes Proxy"
    if fmt == 'webm':
        crf = int(45 - q * 30)
        return (['-c:v', 'libvpx-vp9', '-crf', str(crf), '-b:v', '0', '-auto-alt-ref', '0',
                 '-row-mt', '1', '-threads', '0'], 'yuva420p', f"CRF={crf}")
    if fmt == 'av1':
        crf = int(40 - q * 22)
        if _ffmpeg_has(find_ffmpeg(), 'libsvtav1', 'encoders'):
            return ['-c:v', 'libsvtav1', '-crf', str(crf), '-preset', '6', *mp4], 'yuv420p', f"CRF={crf}"
        # The smaller "essentials" builds of FFmpeg have only this one.
        return (['-c:v', 'libaom-av1', '-crf', str(crf), '-b:v', '0', '-cpu-used', '6', '-row-mt', '1', *mp4],
                'yuv420p', f"CRF={crf}, libaom")
    if fmt == 'av1_nvenc':
        level = int(42 - q * 22)
        return ['-c:v', 'av1_nvenc', '-preset', 'p4', '-cq:v', str(level), *mp4], 'yuv420p', f"level={level}"
    if fmt == 'greenscreen':
        crf = int(30 - q * 16)
        return ['-c:v', 'libx264', '-preset', 'medium', '-crf', str(crf)], 'yuv420p', f"CRF={crf}"
    h264 = str(int(32 - q * 18))
    hevc = str(int(34 - q * 18))
    table = {
        'mp4': ['-c:v', 'libx264', '-preset', 'medium', '-crf', h264, *mp4],
        'mp4_nvenc': ['-c:v', 'h264_nvenc', '-preset', 'p4', '-cq:v', h264, *mp4],
        'mp4_qsv': ['-c:v', 'h264_qsv', '-global_quality', h264, *mp4],
        'hevc': ['-c:v', 'libx265', '-preset', 'medium', '-crf', hevc, *hvc1],
        'hevc_nvenc': ['-c:v', 'hevc_nvenc', '-preset', 'p4', '-cq:v', hevc, *hvc1],
        'hevc_qsv': ['-c:v', 'hevc_qsv', '-global_quality', hevc, *hvc1],
    }
    if fmt not in table:
        raise ValueError(f"Unknown format: {fmt}")
    return table[fmt], 'yuv420p', f"level={h264 if normalize_encoder_format(fmt) == 'mp4' else hevc}"


# FFmpeg's default scaler shifts 8-bit colors by up to 5 levels.
_SCALE_FLAGS = 'flags=bicubic+accurate_rnd+full_chroma_int+full_chroma_inp'

def encode_color_filter(pix_fmt, size):
    """Convert RGB frames to tagged BT.709. Without this FFmpeg writes untagged BT.601.

    4:2:0 video needs even sizes, so an odd *size* gets its last column or row repeated."""
    (width, height), even = size, ''
    if pix_fmt == 'yuv420p' and (width % 2 or height % 2):
        even = (f'format=gbrp,pad={width + width % 2}:{height + height % 2},'
                f'fillborders=right={width % 2}:bottom={height % 2}:mode=smear,')
    return (f'{even}scale=out_color_matrix=bt709:out_range=tv:{_SCALE_FLAGS},format={pix_fmt},'
            'setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709')


@functools.lru_cache(maxsize=None)
def _ffmpeg_has(ffmpeg, name, kind='filters'):
    """Return whether this FFmpeg was built with a filter, or with one of its other parts such as 'encoders'."""
    if not ffmpeg:
        return False
    try:
        listing = subprocess.run([ffmpeg, '-hide_banner', f'-{kind}'], stdin=subprocess.DEVNULL, capture_output=True,
                                 timeout=_FFMPEG_TIMEOUT, creationflags=_SUBPROCESS_FLAGS).stdout.decode('utf-8', 'replace')
    except (OSError, subprocess.SubprocessError):
        return False
    return any(line.split()[1:2] == [name] for line in listing.splitlines())


def hdr_note(info):
    """Return what happens to an HDR video's colors, for the log, or '' for ordinary video."""
    if not info.get('hdr'):
        return ''
    if _ffmpeg_has(find_ffmpeg(), 'zscale'):
        return f"{info['hdr']} HDR video: converting to standard color (BT.709)"
    return (f"WARNING: This is {info['hdr']} HDR video and this FFmpeg can't convert it, so colors will look washed out. "
            "Install an FFmpeg build that includes the zscale filter.")


def source_color_filter(info):
    """Return the filter that makes a source's colors standard, or '' when they already are.

    Untagged video is read the way players read it: BT.709 for HD, BT.601 below that."""
    if info.get('hdr') and _ffmpeg_has(find_ffmpeg(), 'zscale'):
        # 203 nits is reference white in HDR video. Mobius leaves the middle tones as they were and squeezes
        # the highlights.
        return (f"setparams=color_primaries={info['primaries'] or 'bt2020'}:colorspace={info['color_space'] or 'bt2020nc'},"
                'zscale=transfer=linear:npl=203,format=gbrpf32le,zscale=primaries=bt709,'
                'tonemap=mobius:desat=0,zscale=transfer=bt709:matrix=gbr:range=full,format=gbrp')
    if info.get('linear'):  # EXR frames hold linear light, which would look far too dark
        curve = 'if(lte(val/maxval,0.0031308),val*12.92,(1.055*pow(val/maxval,1/2.4)-0.055)*maxval)'
        return f"format=gbrp16le,lutrgb=r='{curve}':g='{curve}':b='{curve}'"
    if info.get('color_space') or not info.get('is_yuv'):
        return ''
    hd = info['width'] >= 1280 or info['height'] > 576
    return f"setparams=colorspace={'bt709' if hd else 'smpte170m'}"


def open_image(path):
    """Open a picture upright. Phones save portrait photos sideways with a note to turn them."""
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img)


def open_background(path):
    """Open the background picture, or return None when none was chosen."""
    if not path:
        return None
    try:
        return open_image(path).convert('RGB')
    except OSError as e:
        raise JobError(f"The background image can't be opened: {e}") from None


def scaled_size(width, height, max_res):
    """Return the size a frame is processed at, with *max_res* limiting the long side."""
    if max_res <= 0 or max(width, height) <= max_res:
        return width, height
    ratio = max_res / max(width, height)
    return int(width * ratio) // 2 * 2, int(height * ratio) // 2 * 2


def decode_filter_args(info, max_res=0):
    """Return the FFmpeg filter options for reading frames from a source video."""
    width, height = scaled_size(info['width'], info['height'], max_res)
    filters = [source_color_filter(info), f'scale={width}:{height}:{_SCALE_FLAGS}']
    return ['-vf', ','.join(f for f in filters if f)]


def _encoder_works(ffmpeg, name):
    """Encode one small frame. FFmpeg also lists encoders this PC has no hardware or driver for."""
    cmd = [ffmpeg, '-v', 'error', '-f', 'lavfi', '-i', 'color=s=256x256:d=0.1', '-frames:v', '1',
           '-pix_fmt', 'yuv420p', '-c:v', name, '-f', 'null', '-']
    try:
        return subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=20,
                              creationflags=_SUBPROCESS_FLAGS).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def detect_hardware_encoders(ffmpeg=None):
    """Return the FFmpeg hardware encoders that work on this PC."""
    global _HW_ENCODER_CACHE
    use_cache = ffmpeg is None
    if use_cache and _HW_ENCODER_CACHE is not None:
        return set(_HW_ENCODER_CACHE)
    ffmpeg = ffmpeg or find_ffmpeg()
    if not ffmpeg:
        return set()
    try:
        result = subprocess.run([ffmpeg, '-hide_banner', '-encoders'],
                                capture_output=True, encoding='utf-8', errors='replace', timeout=10,
                                creationflags=_SUBPROCESS_FLAGS)
    except Exception as e:
        _log_warning(f"Hardware encoder detection failed: {e}")
        return set()
    if result.returncode != 0:
        _log_warning(f"Hardware encoder detection exited {result.returncode}: {(result.stderr or '')[-300:]}")
        return set()
    output = (result.stdout or '').lower()
    listed = [name for name in HARDWARE_ENCODERS.values() if name in output]
    with ThreadPoolExecutor() as pool:
        works = pool.map(lambda name: _encoder_works(ffmpeg, name), listed)
        encoders = {name for name, ok in zip(listed, works) if ok}
    if use_cache:
        _HW_ENCODER_CACHE = set(encoders)
    return encoders

def available_output_formats():
    """Return CPU formats plus hardware formats detected on this machine."""
    formats = dict(OUTPUT_FORMATS)
    encoders = detect_hardware_encoders()
    formats.update({label: fmt for label, fmt in HARDWARE_OUTPUT_FORMATS.items()
                    if HARDWARE_ENCODERS[fmt] in encoders})
    return formats

_LOCALE = {}

def _load_locale():
    """Load locale overrides from ~/.alphacut/locale.json if present."""
    global _LOCALE
    locale_file = os.path.join(APP_DIR, 'locale.json')
    if not os.path.isfile(locale_file):
        return
    try:
        with open(locale_file, 'r', encoding='utf-8') as f:
            _LOCALE.update(json.load(f))
    except Exception as e:
        _log_warning(f"Locale load failed: {e}")

def _tr(key, default=None):
    """Translate a string key. Returns the locale override or the default English text."""
    return _LOCALE.get(key, default if default is not None else key)

def _trf(key, default, **kwargs):
    """Translate and format a string with named fields."""
    return _tr(key, default).format(**kwargs)

_load_locale()

def get_app_icon():
    return QIcon(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              'assets', 'brand', 'alphacut.ico'))


# ═══════════════════════════════════════════════════════════════════════════════
# SETTINGS / PRESETS / RECENT FILES
# ═══════════════════════════════════════════════════════════════════════════════
# Up to version 1.6.14 choices were saved as positions in these lists, so the lists must stay as they were.
_SAVED_POSITIONS = {
    'model_index': ('model', [
        'u2net_human_seg (People)', 'u2net (General Purpose)', 'u2netp (Lightweight)', 'silueta (People: Lightweight)',
        'isnet-general-use (General: High Quality)', 'isnet-anime (Anime / Illustration)', 'BiRefNet-general (General)',
        'BiRefNet-portrait (Portraits: High Quality)', 'BiRefNet-general-lite (Fast + High Quality)',
        'BiRefNet-matting (Alpha Matting)', 'BiRefNet-DIS (Dichotomous Segmentation)',
        'BiRefNet-massive (Highest Quality: Large)']),
    'format_index': ('format', [
        'mp4', 'hevc', 'av1', 'webm', 'webp_anim', 'gif_anim', 'greenscreen', 'prores', 'matte', 'fg_alpha', 'png_seq',
        'mp4_nvenc', 'hevc_nvenc', 'mp4_qsv', 'hevc_qsv']),
    'naming_index': ('naming', None),
    'spill_color_index': ('spill_color', None),
    'bg_index': ('background', None),
}

def choices_by_name(saved):
    """Return saved settings or a preset with old list positions turned into names."""
    saved = dict(saved)
    lists = {'naming': NAMING_PATTERNS, 'spill_color': SPILL_COLORS, 'background': list(BG_COLORS)}
    for old, (name, choices) in _SAVED_POSITIONS.items():
        position = saved.pop(old, None)
        choices = choices or lists[name]
        if name not in saved and isinstance(position, int) and 0 <= position < len(choices):
            saved[name] = choices[position]
    return saved

def _load_json(path, what):
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
        raise ValueError("not a list of settings")
    except (OSError, ValueError) as e:
        _log_warning(f"{what} load failed: {e}")
        return {}

def _store_json(path, data, what):
    try:
        os.makedirs(APP_DIR, exist_ok=True)
        _save_json(path, data)
    except OSError as e:
        _log_warning(f"{what} save failed: {e}")

def load_settings():
    return choices_by_name(_load_json(SETTINGS_FILE, 'Settings'))

def save_settings(data):
    _store_json(SETTINGS_FILE, data, 'Settings')

def load_presets():
    return {name: choices_by_name(p) for name, p in _load_json(PRESETS_FILE, 'Preset').items() if isinstance(p, dict)}

def save_presets(data):
    _store_json(PRESETS_FILE, data, 'Preset')

def get_recent_files():
    s = load_settings()
    return s.get('recent_files', [])

def add_recent_file(path):
    s = load_settings()
    recent = s.get('recent_files', [])
    if path in recent: recent.remove(path)
    recent.insert(0, path)
    s['recent_files'] = recent[:20]
    save_settings(s)

def generate_output_name(input_path, pattern, model_key, fmt):
    """Generate output filename from naming pattern."""
    base = os.path.splitext(os.path.basename(input_path))[0]
    model_short = model_key.split('(')[0].strip().replace(' ', '_').lower()
    now = time.strftime("%Y%m%d"), time.strftime("%H%M%S")
    name = pattern.replace('{name}', base).replace('{model}', model_short)
    name = name.replace('{format}', fmt).replace('{date}', now[0]).replace('{time}', now[1])
    ext = format_extension(fmt)
    return os.path.join(os.path.dirname(input_path), f"{name}{ext}")

def parse_bg_color(text):
    """Turn "R,G,B" into a tuple. No text means no color."""
    if not text:
        return None
    try:
        color = tuple(int(part) for part in text.split(','))
    except ValueError:
        color = ()
    if len(color) != 3 or not all(0 <= channel <= 255 for channel in color):
        raise ValueError(f"Invalid --bg-color: {text} (use R,G,B format)")
    return color

def unique_output(path, taken):
    """Number *path* if another job in this run already writes it. *taken* holds the paths given out so far."""
    base, ext = os.path.splitext(path)
    number, candidate = 2, path
    while (key := os.path.normcase(os.path.abspath(candidate))) in taken:
        candidate = f"{base} ({number}){ext}"
        number += 1
    taken.add(key)
    return candidate

def _stable_resume_id(input_path):
    """Return a process-stable resume ID for an input path."""
    normalized = os.path.normcase(
        os.path.realpath(os.path.abspath(os.path.normpath(str(input_path))))
    )
    return hashlib.sha256(normalized.encode('utf-8', 'surrogatepass')).hexdigest()[:16]

def _watch_file_signature(path):
    """Return the size/mtime signature used to decide whether a file is stable."""
    st = os.stat(path)
    return {'size': int(st.st_size), 'mtime_ns': int(st.st_mtime_ns)}

def _watch_signature_key(path, signature):
    normalized = os.path.normcase(
        os.path.realpath(os.path.abspath(os.path.normpath(str(path))))
    )
    return f"{normalized}|{signature['size']}|{signature['mtime_ns']}"

def _watch_candidate_ready(path, pending, now, stable_seconds):
    """Update pending state and return True once a file signature is stable."""
    signature = _watch_file_signature(path)
    record = pending.get(path)
    if not record or record.get('signature') != signature:
        pending[path] = {'signature': signature, 'stable_since': float(now)}
        return False
    return float(now) - float(record.get('stable_since', now)) >= max(0.0, float(stable_seconds))

class FolderRecord:
    """Remembers what was exported to a folder, so a repeated or interrupted run skips what's finished."""

    def __init__(self, folder):
        self.folder = folder
        self.path = os.path.join(folder, '.alphacut-finished.json')
        self._done = _load_json(self.path, 'Finished files')

    def _stamp(self, source, settings):
        background = settings.get('bg_image') or settings.get('bg_image_path')
        extra = _file_stamp(background) if background and os.path.isfile(background) else None
        return json.loads(json.dumps([_file_stamp(source), settings, extra], default=str))

    def _key(self, output):
        return os.path.relpath(output, self.folder).replace(os.sep, '/')

    def finished(self, source, output, settings):
        """Return the earlier export of *source* when it's still there and nothing changed, or None."""
        saved = self._done.get(self._key(output))
        if not isinstance(saved, dict) or saved.get('job') != self._stamp(source, settings):
            return None
        made = os.path.join(self.folder, saved.get('made') or '')
        return made if saved.get('made') and os.path.exists(made) else None

    def interrupted(self, output):
        """Return whether an earlier run started *output* and never finished it."""
        saved = self._done.get(self._key(output))
        return isinstance(saved, dict) and not saved.get('made')

    def save(self, source, output, settings, made=None):
        """Note a job that's about to start, or the file it *made*."""
        self._done[self._key(output)] = {'job': self._stamp(source, settings), 'made': self._key(made) if made else None}
        _store_json(self.path, self._done, 'Finished files')


def _watch_scan_candidates(watch_folder, output_dir='', recursive=False):
    if recursive:
        return [os.path.abspath(path) for path in media_files(watch_folder, skip=[output_dir])]
    return [entry.path for entry in sorted(os.scandir(os.path.abspath(watch_folder)), key=lambda e: e.name.lower())
            if entry.is_file() and not entry.name.startswith('.') and (is_image(entry.path) or is_video(entry.path))]

def _watch_load_state(path):
    if not path or not os.path.isfile(path):
        return {'processed': []}
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get('processed'), list):
            return {'processed': [str(x) for x in data.get('processed', [])]}
    except Exception:
        pass
    return {'processed': []}

def _watch_save_state(path, processed):
    if not path:
        return
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    data = {'version': 1, 'processed': sorted(processed)[-10000:]}
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)

def _watch_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {'1', 'true', 'yes', 'on'}
    return default

def _watch_int(value, default, minimum=None, maximum=None):
    try:
        result = int(value)
    except (TypeError, ValueError):
        result = int(default)
    if minimum is not None:
        result = max(minimum, result)
    if maximum is not None:
        result = min(maximum, result)
    return result

def _watch_preset_to_cli_options(preset):
    """Convert a GUI or CLI-style JSON preset to run_cli-compatible options."""
    if not isinstance(preset, dict):
        return {}
    options = {}
    model_names = list(MODELS.keys())
    format_values = list(dict.fromkeys(list(OUTPUT_FORMATS.values()) + list(HARDWARE_OUTPUT_FORMATS.values())))

    if preset.get('model'):
        options['model'] = str(preset['model'])
    elif preset.get('model_key'):
        options['model'] = str(preset['model_key'])
    elif 'model_index' in preset and model_names:
        idx = _watch_int(preset.get('model_index'), 0, 0, len(model_names) - 1)
        options['model'] = model_names[idx]

    if preset.get('format'):
        options['format'] = str(preset['format'])
    elif preset.get('output_format'):
        options['format'] = str(preset['output_format'])
    elif 'format_index' in preset and format_values:
        idx = _watch_int(preset.get('format_index'), 0, 0, len(format_values) - 1)
        options['format'] = format_values[idx]

    if preset.get('output_pattern'):
        options['output_pattern'] = str(preset['output_pattern'])
    elif preset.get('naming'):
        options['output_pattern'] = str(preset['naming'])
    elif 'naming_index' in preset:
        idx = _watch_int(preset.get('naming_index'), 0, 0, len(NAMING_PATTERNS) - 1)
        options['output_pattern'] = NAMING_PATTERNS[idx]

    numeric_keys = {
        'max_res': ('max_res', 0, 0, None),
        'edge': ('edge', 0, 0, 100),
        'edge_softness': ('edge', 0, 0, 100),
        'shift': ('shift', 0, -20, 20),
        'mask_shift': ('shift', 0, -20, 20),
        'temporal': ('temporal', 0, 0, 7),
        'temporal_smooth': ('temporal', 0, 0, 7),
        'frame_skip': ('frame_skip', 1, 1, 1000),
        'spill': ('spill', 0, 0, 100),
        'spill_strength': ('spill', 0, 0, 100),
        'shadow': ('shadow', 0, 0, 100),
        'shadow_strength': ('shadow', 0, 0, 100),
        'quality': ('quality', 70, 0, 100),
        'gpu_device': ('gpu_device', -1, -1, None),
    }
    for source_key, (target_key, default, minimum, maximum) in numeric_keys.items():
        if source_key in preset:
            options[target_key] = _watch_int(preset.get(source_key), default, minimum, maximum)

    bool_keys = {
        'invert': 'invert',
        'invert_mask': 'invert',
        'clean_edges': 'clean_edges',
        'allow_large_animation': 'allow_large_animation',
        'chroma_key': 'chroma_key',
        'overwrite': 'overwrite',
    }
    for source_key, target_key in bool_keys.items():
        if source_key in preset:
            options[target_key] = _watch_bool(preset.get(source_key), False)

    if 'keep_audio' in preset:
        options['audio'] = _watch_bool(preset.get('keep_audio'), True)
    if 'no_audio' in preset:
        options['audio'] = not _watch_bool(preset.get('no_audio'), False)

    spill_colors = SPILL_COLORS
    if preset.get('spill_color') in spill_colors:
        options['spill_color'] = preset['spill_color']
    elif 'spill_color_index' in preset:
        idx = _watch_int(preset.get('spill_color_index'), 0, 0, len(spill_colors) - 1)
        options['spill_color'] = spill_colors[idx]

    bg_color = preset.get('bg_color') or BG_COLORS.get(preset.get('background'))
    if isinstance(bg_color, (list, tuple)) and len(bg_color) == 3:
        options['bg_color'] = ','.join(str(_watch_int(c, 0, 0, 255)) for c in bg_color)
    elif isinstance(bg_color, str) and bg_color.strip():
        options['bg_color'] = bg_color.strip()

    if preset.get('bg_image'):
        options['bg_image'] = str(preset['bg_image'])
    elif preset.get('bg_image_path'):
        options['bg_image'] = str(preset['bg_image_path'])

    return options

def _load_watch_preset(preset_ref):
    if not preset_ref:
        return {}
    if os.path.isfile(preset_ref):
        with open(preset_ref, 'r', encoding='utf-8') as f:
            return _watch_preset_to_cli_options(choices_by_name(json.load(f)))
    presets = load_presets()
    if preset_ref in presets:
        return _watch_preset_to_cli_options(presets[preset_ref])
    raise ValueError(f"Watch preset not found: {preset_ref}")

def _watch_output_path(input_path, output_dir, model, fmt, output_pattern):
    output_fmt = 'png' if is_image(input_path) else fmt
    generated = generate_output_name(input_path, output_pattern, model, output_fmt)
    return os.path.join(output_dir, os.path.basename(generated))

def _watch_build_cli_args(args, input_path, output_dir, preset_options):
    options = dict(preset_options or {})
    if args.recursive:
        output_dir = os.path.join(output_dir, os.path.relpath(os.path.dirname(input_path), os.path.abspath(args.watch_folder)))
        output_dir = os.path.normpath(output_dir)
        os.makedirs(output_dir, exist_ok=True)
    model = options.get('model', args.model)
    fmt = options.get('format', args.format)
    output_pattern = options.get('output_pattern') or getattr(args, 'watch_output_pattern', None) or "{name}_alphacut"
    output_path = _watch_output_path(input_path, output_dir, model, fmt, output_pattern)
    audio = options.get('audio', not args.no_audio)
    return argparse.Namespace(
        input=[input_path],
        output=output_path,
        model=model,
        format=fmt,
        quality=options.get('quality', args.quality),
        max_res=options.get('max_res', args.max_res),
        edge=options.get('edge', args.edge),
        shift=options.get('shift', args.shift),
        temporal=options.get('temporal', args.temporal),
        frame_skip=options.get('frame_skip', args.frame_skip),
        invert=options.get('invert', args.invert),
        spill=options.get('spill', args.spill),
        spill_color=options.get('spill_color', args.spill_color),
        shadow=options.get('shadow', args.shadow),
        clean_edges=options.get('clean_edges', args.clean_edges),
        bg_color=options.get('bg_color', args.bg_color),
        bg_image=options.get('bg_image', args.bg_image),
        no_audio=not bool(audio),
        audio=bool(audio),
        overwrite=options.get('overwrite', args.overwrite),
        gpu_device=options.get('gpu_device', args.gpu_device),
        allow_large_animation=options.get('allow_large_animation', args.allow_large_animation),
        chroma_key=options.get('chroma_key', args.chroma_key),
        pipe=False,
        fps=0,
        json=args.json,
        runtime_info=False,
        watch_folder=None,
    )

def _watch_event(use_json, event_type, **fields):
    if use_json:
        event = {'type': event_type}
        event.update(fields)
        _json_line(event)
        return
    details = " ".join(f"{key}={value}" for key, value in fields.items() if value is not None)
    print(f"WATCH {event_type}: {details}".rstrip(), flush=True)

def reveal_in_explorer(path):
    """Open the containing folder and select the file."""
    try:
        if sys.platform == 'win32':
            subprocess.Popen(['explorer', '/select,', os.path.normpath(path)])
        elif sys.platform == 'darwin':
            subprocess.Popen(['open', '-R', path])
        else:
            folder = path if os.path.isdir(path) else os.path.dirname(path)
            subprocess.Popen(['xdg-open', folder])
    except Exception:
        pass


# ═══════════════════════════════════════════════════════════════════════════════
# STYLESHEET
# ═══════════════════════════════════════════════════════════════════════════════
DARK_STYLE = """
* { font-family: 'Segoe UI', 'Inter', system-ui, sans-serif; }
QWidget { background-color: transparent; color: #c8ccd4; }
QMainWindow, QMenuBar { background-color: #0d0f14; }
QGroupBox {
    background-color: #13161d; border: 1px solid #1e2230; border-radius: 10px;
    margin-top: 1em; padding: 14px 10px 8px 10px;
    font-weight: 600; font-size: 11px; color: #6e7a94;
}
QGroupBox::title { subcontrol-origin: margin; left: 14px; padding: 0 6px; color: #9ca6bd; letter-spacing: 1px; }
QPushButton {
    background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 #6c5ce7, stop:1 #a855f7);
    color: #fff; border: none; padding: 7px 20px; border-radius: 8px; font-weight: 700; font-size: 12px;
}
QPushButton:hover { background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 #7c6cf7, stop:1 #b865ff); }
QPushButton:pressed { background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 #5c4cd7, stop:1 #9845e7); }
QPushButton:disabled { background: #1e2230; color: #3d4455; }
QPushButton#secondary { background: #1a1e2e; border: 1px solid #2a2e40; color: #8b92a5; }
QPushButton#secondary:hover { background: #222640; border-color: #6c5ce7; color: #c8ccd4; }
QPushButton#danger { background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 #dc2626, stop:1 #ef4444); }
QPushButton#small { padding: 5px 12px; font-size: 11px; border-radius: 6px; }
QComboBox {
    background-color: #13161d; color: #c8ccd4; border: 1px solid #1e2230;
    border-radius: 8px; padding: 5px 10px; font-size: 12px; min-height: 18px;
}
QComboBox::drop-down { border: none; width: 30px; }
QComboBox::down-arrow { image: url("__UI_ASSETS__/chevron-down.svg"); width: 12px; height: 12px; }
QComboBox QAbstractItemView { background-color: #13161d; color: #c8ccd4; border: 1px solid #2a2e40; selection-background-color: #6c5ce7; selection-color: #fff; padding: 4px; outline: none; }
QProgressBar {
    background-color: #13161d; border: 1px solid #1e2230; border-radius: 6px;
    text-align: center; color: #c8ccd4; font-size: 11px; font-weight: 600; min-height: 22px;
}
QProgressBar::chunk { background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #6c5ce7, stop:1 #a855f7); border-radius: 5px; }
QTextEdit {
    background-color: #0a0c10; color: #9ca6bd; border: 1px solid #1a1d28; border-radius: 8px; padding: 8px;
    font-family: 'Cascadia Code', 'Consolas', monospace; font-size: 11px; selection-background-color: #6c5ce7;
}
QLabel { color: #8b92a5; font-size: 12px; }
QLabel#title { color: #e2e5ed; font-size: 18px; font-weight: 800; }
QLabel#subtitle { color: #9ca6bd; font-size: 12px; font-weight: 500; }
QLabel#statValue { color: #e2e5ed; font-size: 13px; font-weight: 700; }
QLabel#statLabel { color: #9ca6bd; font-size: 10px; font-weight: 600; letter-spacing: 1px; }
QLabel#accent { color: #a855f7; font-weight: 700; }
QLabel#sliderVal { color: #a99aff; font-weight: 700; font-size: 12px; min-width: 30px; }
QSpinBox { background-color: #13161d; color: #c8ccd4; border: 1px solid #1e2230; border-radius: 6px; padding: 4px 8px; }
QSpinBox::up-button, QSpinBox::down-button { background: #1a1e2e; border: none; width: 20px; }
QSpinBox::up-arrow { image: url("__UI_ASSETS__/chevron-up.svg"); width: 10px; height: 8px; }
QSpinBox::down-arrow { image: url("__UI_ASSETS__/chevron-down.svg"); width: 10px; height: 8px; }
QSlider::groove:horizontal { background: #1a1d28; height: 4px; border-radius: 2px; }
QSlider::handle:horizontal { background: #6c5ce7; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }
QSlider::handle:horizontal:hover { background: #7c6cf7; }
QSlider::sub-page:horizontal { background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #6c5ce7, stop:1 #a855f7); border-radius: 2px; }
QCheckBox { color: #8b92a5; font-size: 12px; spacing: 6px; }
QCheckBox::indicator { width: 16px; height: 16px; border-radius: 4px; border: 1px solid #2a2e40; background: #13161d; }
QCheckBox::indicator:checked { background: #6c5ce7; border-color: #6c5ce7; }
QScrollBar:vertical { background: transparent; width: 8px; border: none; }
QScrollBar::handle:vertical { background: #2a2e40; border-radius: 4px; min-height: 40px; }
QScrollBar::handle:vertical:hover { background: #3a3e50; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QScrollArea#leftPanelScroll { border: none; background: transparent; }
QLabel#statusCue { border-radius: 4px; padding: 2px 8px; font-weight: 800; font-size: 10px; min-width: 66px; }
QTableWidget { background-color: #0a0c10; border: 1px solid #1a1d28; border-radius: 8px; gridline-color: #1a1d28; }
QTableWidget::item { padding: 4px 8px; border: none; }
QTableWidget::item:selected { background-color: #1a1e35; color: #c8ccd4; }
QHeaderView::section { background-color: #13161d; color: #6e7a94; border: none; padding: 6px 8px; font-weight: 600; font-size: 11px; }
QLineEdit { background-color: #13161d; color: #c8ccd4; border: 1px solid #1e2230; border-radius: 6px; padding: 6px 10px; font-size: 12px; }
"""


# ═══════════════════════════════════════════════════════════════════════════════
# AI ENGINE
# ═══════════════════════════════════════════════════════════════════════════════
DARK_STYLE = DARK_STYLE.replace('__UI_ASSETS__', os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'assets', 'ui').replace('\\', '/'))
def _compute_sha256(path):
    """Return the hex SHA-256 digest of the file at *path*."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _rgba_to_gif_frame(rgba_img):
    """Convert an RGBA PIL image to P-mode with binary transparency for GIF.

    GIF supports only 256 colours and 1-bit (on/off) transparency.  We
    quantise the RGB content to 255 colours and assign palette index 255 as
    the transparent slot so that pixels with alpha < 128 become transparent.
    """
    rgba = rgba_img.convert('RGBA')
    rgb_q = rgba.convert('RGB').quantize(colors=255, method=0, dither=0)
    pal = list(rgb_q.getpalette() or [])
    # Pad palette to 256 entries and reserve index 255 for transparency
    while len(pal) < 256 * 3:
        pal.extend([0, 0, 0])
    pal[255 * 3: 255 * 3 + 3] = [0, 0, 0]
    rgb_q.putpalette(pal)
    arr_p = np.array(rgb_q, dtype=np.uint8)
    arr_a = np.array(rgba.split()[3], dtype=np.uint8)
    arr_p[arr_a < 128] = 255
    frame = Image.fromarray(arr_p, 'P')
    frame.putpalette(pal)
    frame.info['transparency'] = 255
    return frame


def _first_line(error, limit=200):
    lines = str(error).strip().splitlines()
    return (lines[0] if lines else type(error).__name__)[:limit]


class AlphaCutEngine:
    device = 'CPU'  # what runs the model, for the status line

    def __init__(self, model_key, log_fn=None, gpu_device=-1):
        self.config = MODELS[model_key]; self.model_key = model_key
        self.log = log_fn or print; self.session = None
        self.gpu_device = int(gpu_device) if gpu_device is not None else -1
        self._mask_buffer = deque(maxlen=9)

    def load(self):
        self._path = self._ensure_model()
        self.log(f"Loading ONNX model: {self.config['file']}")
        available = ort.get_available_providers()
        for provider, problem in (('CUDAExecutionProvider', _cuda_problem), ('DmlExecutionProvider', _directml_problem)):
            if provider in available and problem():
                self.log(f"WARNING: {problem()}")
        wanted = self._detect_providers(self.gpu_device)
        problem = ''
        try:
            self._open_session(wanted)
        except Exception as error:
            if wanted == ['CPUExecutionProvider']:
                raise
            problem = _first_line(error)
            self._open_session(['CPUExecutionProvider'])
        first = wanted[0][0] if isinstance(wanted[0], tuple) else wanted[0]
        active = self.session.get_providers()
        if first not in active:
            # ONNX Runtime drops a provider it can't start without raising an error.
            self.log(f"WARNING: {first} could not start, so the processor does the work. "
                     f"{problem or 'Check the graphics driver and the GPU number.'}")
        gpu = active[0] != 'CPUExecutionProvider'
        device_label = "auto" if self.gpu_device < 0 else str(self.gpu_device)
        self.log(f"Model loaded | {'GPU' if gpu else 'CPU'} ({', '.join(active)}) | device={device_label}")

    def _open_session(self, providers):
        ort.set_default_logger_severity(3)
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = None  # frees the graphics memory before the next session opens
        # Its own fallback prints to standard output, which would break --json and --pipe.
        self.session = ort.InferenceSession(self._path, sess_options=opts, providers=providers, enable_fallback=0)
        self.device = {'CUDAExecutionProvider': 'CUDA', 'DmlExecutionProvider': 'DirectML',
                       'CoreMLExecutionProvider': 'CoreML'}.get(self.session.get_providers()[0], 'CPU')

    def _run(self, tensor):
        """Run the model. When the graphics card fails partway, the processor finishes the job."""
        name = self.session.get_inputs()[0].name
        try:
            return self.session.run(None, {name: tensor})
        except Exception as error:
            if self.session.get_providers() == ['CPUExecutionProvider']:
                raise
            reason = _first_line(error)
        self.log(f"WARNING: The graphics card stopped working on this job, so the processor finishes it. {reason}")
        self._open_session(['CPUExecutionProvider'])
        return self.session.run(None, {name: tensor})

    def reset_temporal(self): self._mask_buffer.clear()

    def remember_masks(self, masks):
        """Refill the smoothing history from saved masks."""
        self._mask_buffer.extend(np.array(m, dtype=np.float32) / 255.0 for m in masks)

    @staticmethod
    def _detect_providers(gpu_device=-1):
        providers = []; available = ort.get_available_providers()
        if 'CUDAExecutionProvider' in available:
            if not _cuda_problem():
                if gpu_device >= 0:
                    providers.append(('CUDAExecutionProvider', {'device_id': str(gpu_device)}))
                else:
                    providers.append('CUDAExecutionProvider')
        if 'DmlExecutionProvider' in available and not _directml_problem():
            if gpu_device >= 0:
                providers.append(('DmlExecutionProvider', {'device_id': str(gpu_device)}))
            else:
                providers.append('DmlExecutionProvider')
        if 'CoreMLExecutionProvider' in available and sys.platform == 'darwin':
            providers.append('CoreMLExecutionProvider')
        providers.append('CPUExecutionProvider'); return providers

    @staticmethod
    def roi_to_box(size, roi):
        """Convert normalized ROI {x,y,w,h} to an image-space crop box."""
        if not roi:
            return None
        try:
            iw, ih = size
            x = max(0.0, min(1.0, float(roi.get('x', 0.0))))
            y = max(0.0, min(1.0, float(roi.get('y', 0.0))))
            w = max(0.0, min(1.0, float(roi.get('w', 0.0))))
            h = max(0.0, min(1.0, float(roi.get('h', 0.0))))
        except (TypeError, ValueError, AttributeError):
            return None
        x1 = int(round(x * iw)); y1 = int(round(y * ih))
        x2 = int(round(min(1.0, x + w) * iw)); y2 = int(round(min(1.0, y + h) * ih))
        if x2 - x1 < 2 or y2 - y1 < 2:
            return None
        return (max(0, x1), max(0, y1), min(iw, x2), min(ih, y2))

    @staticmethod
    def apply_mask_edits(mask, edits):
        """Apply normalized foreground/background brush strokes to an L-mode mask."""
        if not edits:
            return mask
        out = mask.copy().convert('L')
        draw = ImageDraw.Draw(out)
        mw, mh = out.size
        for stroke in edits:
            try:
                pts = stroke.get('points') or []
                if not pts:
                    continue
                value = 0 if stroke.get('mode') == 'bg' else 255
                size = max(1, int(stroke.get('size', 24)))
                xy = []
                for pt in pts:
                    nx, ny = pt
                    px = int(round(max(0.0, min(1.0, float(nx))) * (mw - 1)))
                    py = int(round(max(0.0, min(1.0, float(ny))) * (mh - 1)))
                    xy.append((px, py))
                if len(xy) == 1:
                    r = max(1, size // 2)
                    x, y = xy[0]
                    draw.ellipse((x - r, y - r, x + r, y + r), fill=value)
                else:
                    draw.line(xy, fill=value, width=size, joint='curve')
            except Exception:
                continue
        return out

    def predict_mask(self, pil_img, roi=None):
        roi_box = self.roi_to_box(pil_img.size, roi)
        source_img = pil_img.crop(roi_box) if roi_box else pil_img
        cfg = self.config; size_wh = cfg['size']; mean, std = cfg['mean'], cfg['std']
        im = source_img.convert('RGB').resize(size_wh, Image.Resampling.LANCZOS)
        a = np.array(im, dtype=np.float32); a = a / max(np.max(a), 1e-6)
        for c in range(3): a[:,:,c] = (a[:,:,c] - mean[c]) / std[c]
        tensor = np.expand_dims(a.transpose((2,0,1)), 0).astype(np.float32)
        pred = self._run(tensor)[0][:, 0, :, :]
        if cfg['sigmoid']: pred = 1.0 / (1.0 + np.exp(-pred))
        ma, mi = np.max(pred), np.min(pred)
        if ma < cfg.get('min_response', 0):  # nobody there, and stretching the rest to full range would show ghosts
            return Image.new('L', pil_img.size, 0)
        if ma - mi > 1e-6: pred = (pred - mi) / (ma - mi)
        pred = np.squeeze(pred)
        mask = Image.fromarray((np.clip(pred, 0, 1) * 255).astype(np.uint8), 'L')
        mask = mask.resize(source_img.size, Image.Resampling.LANCZOS)
        if roi_box:
            full = Image.new('L', pil_img.size, 0)
            full.paste(mask, roi_box)
            return full
        return mask

    def refine_mask(self, mask, edge_softness=0, mask_shift=0, temporal_smooth=0):
        arr = np.array(mask, dtype=np.float32) / 255.0
        if mask_shift != 0:
            binary = arr > 0.5; it = abs(mask_shift)
            if mask_shift < 0: binary = binary_erosion(binary, iterations=it, border_value=0)
            else: binary = binary_dilation(binary, iterations=it, border_value=0)
            arr = np.where(binary, np.maximum(arr, 0.5), np.minimum(arr, 0.5))
        if edge_softness > 0: arr = gaussian_filter(arr, sigma=edge_softness * 0.3)
        if temporal_smooth > 0 and len(self._mask_buffer) > 0:
            frames = [f for f in list(self._mask_buffer)[-temporal_smooth:]
                       if f.shape == arr.shape]
            if frames:
                wh = 0.4 / max(len(frames), 1); blended = arr * 0.6
                for prev in frames:
                    blended += prev * wh
                arr = np.clip(blended, 0, 1)
        self._mask_buffer.append(arr.copy())
        return Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8), 'L')

    def remove_background(self, pil_img, edge_softness=0, mask_shift=0,
                          temporal_smooth=0, matte_only=False):
        mask = self.predict_mask(pil_img)
        if edge_softness > 0 or mask_shift != 0 or temporal_smooth > 0:
            mask = self.refine_mask(mask, edge_softness, mask_shift, temporal_smooth)
        if matte_only: return mask.convert('RGB')
        return self.cut_out(pil_img, mask)

    @staticmethod
    def cut_out(img, mask):
        """Apply *mask* as straight alpha, so soft edges keep their own color."""
        fg = img.convert('RGBA')
        alpha = ImageChops.multiply(fg.getchannel('A'), mask.convert('L'))
        fg.putalpha(alpha)
        # Blank removed pixels, or the old background stays readable under the alpha.
        return Image.composite(fg, Image.new('RGBA', fg.size, 0),
                               alpha.point(lambda v: 255 if v else 0))

    @classmethod
    def render(cls, img, mask, shadow=0, invert=False, spill=0, spill_color='green',
               bg_color=None, bg_image=None, flatten=None, clean_edges=False, chroma=None):
        """Composite one frame. Returns the RGBA result and the final mask.

        Every entry point uses this, so the same settings give the same pixels.
        *flatten* is the color behind the subject when the format has no alpha
        and no background was chosen."""
        if clean_edges:
            img = cls.clean_edges(img, cls.invert_mask(mask) if invert else mask, chroma and chroma['key'])
        if shadow > 0:
            mask = cls.preserve_shadows(img, mask, shadow)
        if invert:
            mask = cls.invert_mask(mask)
        src = img
        if spill > 0:
            src = cls.suppress_spill(img, mask, spill, spill_color)
            if 'A' in img.getbands():
                src.putalpha(img.getchannel('A'))
        result = cls.cut_out(src, mask)
        if bg_color is None and bg_image is None:
            bg_color = flatten
        return cls.composite_on_background(result, bg_color=bg_color, bg_image=bg_image), mask

    @staticmethod
    def clean_edges(img, mask, screen=None):
        """Take the old background's color out of soft edges, such as hair. Solid areas and the mask stay as they are.

        This is blur fusion by Marco Forte ("Approximate Fast Foreground Colour Estimation", ICIP 2021). The subject's
        and the background's nearby colors are averaged, and each soft pixel is solved against them, first with a wide
        and then with a narrow window. They run on smaller copies, which is quicker and measured just as accurate.
        *screen* is the background's color when it's known."""
        rgb = np.array(img.convert('RGB'), dtype=np.float32)
        alpha = np.asarray(mask.convert('L'), dtype=np.float32) / 255.0
        soft = (alpha > 0) & (alpha < 1)
        if not soft.any():
            return img
        rows, cols = np.nonzero(soft.any(1))[0], np.nonzero(soft.any(0))[0]
        box = np.s_[max(0, rows[0] - 48):rows[-1] + 49, max(0, cols[0] - 48):cols[-1] + 49]
        part, a, soft = rgb[box], alpha[box][..., None], soft[box]

        def shrink(x, by):
            x = np.pad(x, ((0, -x.shape[0] % by), (0, -x.shape[1] % by), (0, 0)), mode='edge')
            return x.reshape(x.shape[0] // by, by, x.shape[1] // by, by, x.shape[2]).mean((1, 3))

        def grow(x, by, shape):
            size = x.shape[1] * by, x.shape[0] * by
            return np.dstack([np.asarray(Image.fromarray(x[..., c]).resize(size, Image.Resampling.BILINEAR))
                              for c in range(3)])[:shape[0], :shape[1]]

        def nearby(color, weight, by, window):
            total = uniform_filter(shrink(np.dstack([color * weight, weight]), by), (window, window, 1), mode='nearest')
            return grow(total[..., :3] / (total[..., 3:] + 1e-4), by, weight.shape)

        def solve(color, a, front, back):
            return np.clip(front + a * (color - a * front - (1 - a) * back), 0, 255)

        if screen is not None:
            front, back = nearby(part, a, 4, 7)[soft], np.float32(screen)
        else:
            half, ha = shrink(part, 2), shrink(a, 2)
            front, back = nearby(half, ha, 4, 11), nearby(half, 1 - ha, 4, 11)
            half = solve(half, ha, front, back)
            front, back = (grow(nearby(*side, 1, 3), 2, soft.shape)[soft] for side in ((half, ha), (back, 1 - ha)))
        part[soft] = solve(part[soft], a[soft], front, back) + 0.5
        cleaned = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), 'RGB')
        if 'A' in img.getbands():
            cleaned.putalpha(img.getchannel('A'))
        return cleaned

    @staticmethod
    def invert_mask(mask):
        """Invert a grayscale mask: swaps subject and background."""
        arr = np.array(mask, dtype=np.uint8)
        return Image.fromarray(255 - arr, 'L')

    @staticmethod
    def suppress_spill(pil_img, mask, strength=50, spill_color='green'):
        """Reduce color spill from the original background along mask edges.
        Works by desaturating the spill channel in semi-transparent edge regions."""
        img_arr = np.array(pil_img.convert('RGB'), dtype=np.float32)
        mask_arr = np.array(mask, dtype=np.float32) / 255.0
        # Edge region: where mask is between 0.05 and 0.95
        edge = ((mask_arr > 0.05) & (mask_arr < 0.95)).astype(np.float32)
        # Also blend slightly into the foreground near the edge
        if edge.any():
            edge = gaussian_filter(edge, sigma=2.0)
        factor = (strength / 100.0) * edge
        if spill_color == 'green':
            # Reduce green channel towards average of R and B
            avg_rb = (img_arr[:,:,0] + img_arr[:,:,2]) / 2
            img_arr[:,:,1] = img_arr[:,:,1] * (1 - factor) + avg_rb * factor
        elif spill_color == 'blue':
            avg_rg = (img_arr[:,:,0] + img_arr[:,:,1]) / 2
            img_arr[:,:,2] = img_arr[:,:,2] * (1 - factor) + avg_rg * factor
        elif spill_color == 'red':
            avg_gb = (img_arr[:,:,1] + img_arr[:,:,2]) / 2
            img_arr[:,:,0] = img_arr[:,:,0] * (1 - factor) + avg_gb * factor
        return Image.fromarray(np.clip(img_arr, 0, 255).astype(np.uint8), 'RGB')

    @staticmethod
    def preserve_shadows(pil_img, mask, strength=50):
        """Detect and preserve ground shadows by analyzing luminance in the background region.
        Returns a modified mask that includes shadow areas."""
        gray = np.array(pil_img.convert('L'), dtype=np.float32) / 255.0
        mask_arr = np.array(mask, dtype=np.float32) / 255.0
        # Background region = where mask < 0.3
        bg_region = mask_arr < 0.3
        if not bg_region.any():
            return mask
        # Find dark areas in background (potential shadows)
        bg_luma = np.where(bg_region, gray, 1.0)
        bg_median = np.median(bg_luma[bg_region]) if bg_region.any() else 0.5
        # Shadow threshold: pixels significantly darker than background median
        shadow_thresh = bg_median * 0.65
        shadow = (bg_luma < shadow_thresh) & bg_region
        if not shadow.any():
            return mask
        # Smooth shadow mask
        shadow_f = gaussian_filter(shadow.astype(np.float32), sigma=3.0)
        # Blend shadow into the mask
        blend = strength / 100.0
        new_mask = np.maximum(mask_arr, shadow_f * blend * 0.6)
        return Image.fromarray((np.clip(new_mask, 0, 1) * 255).astype(np.uint8), 'L')

    @staticmethod
    def composite_on_background(fg_rgba, bg_color=None, bg_image=None):
        """Composite RGBA foreground onto a background.
        bg_color: (R,G,B) tuple or None for transparent
        bg_image: PIL Image (pre-resized recommended) or None"""
        if bg_color is None and bg_image is None:
            return fg_rgba  # Keep transparent
        w, h = fg_rgba.size
        if bg_image is not None:
            bg = bg_image.convert('RGB')
            if bg.size != (w, h):
                bg = bg.resize((w, h), Image.Resampling.LANCZOS)
        elif bg_color is not None:
            bg = Image.new('RGB', (w, h), bg_color)
        else:
            return fg_rgba
        bg_rgba = bg.convert('RGBA')
        return Image.alpha_composite(bg_rgba, fg_rgba)

    def _ensure_model(self, progress_fn=None, cancel_check=None):
        """Download and verify the ONNX model file.

        progress_fn: optional callable(downloaded_bytes, total_bytes) for real-time feedback.
        cancel_check: optional callable() returning True to abort download.
        """
        os.makedirs(MODELS_DIR, exist_ok=True)
        filename = os.path.basename(self.config['file'])
        if not filename or '..' in self.config['file'] or os.sep in self.config['file'].replace(filename, ''):
            raise ValueError(f"Invalid model filename: {self.config['file']}")
        path = os.path.join(MODELS_DIR, filename)
        sidecar = path + '.sha256'
        expected = _validate_sha256(self.config.get('sha256'), filename)

        if os.path.isfile(path) and os.path.getsize(path) > 1_000_000:
            actual = _compute_sha256(path)
            if actual == expected:
                with open(sidecar, 'w') as f:
                    f.write(expected)
                self.log(f"Model verified: {self.config['file']} (sha256: {actual[:12]}…)"); return path
            else:
                self.log(f"SHA-256 mismatch for {self.config['file']} - re-downloading...")
                try: os.remove(path)
                except OSError: pass
                try:
                    if os.path.isfile(sidecar): os.remove(sidecar)
                except OSError:
                    pass

        url = self.config['url']
        self.log(f"Downloading: {self.config['file']}...")
        try:
            req = urllib.request.Request(url, headers={'User-Agent': f'AlphaCut/{__version__}'})
            with urllib.request.urlopen(req, timeout=300) as resp:
                total = int(resp.headers.get('Content-Length', 0))
                downloaded = 0; tmp_path = path + '.tmp'; last_pct = -10
                with open(tmp_path, 'wb') as f:
                    while True:
                        if cancel_check and cancel_check():
                            f.close()
                            try: os.remove(tmp_path)
                            except Exception: pass
                            raise RuntimeError("Download cancelled")
                        chunk = resp.read(256 * 1024)
                        if not chunk: break
                        f.write(chunk); downloaded += len(chunk)
                        if progress_fn:
                            progress_fn(downloaded, total)
                        if total > 0:
                            pct = downloaded * 100 // total
                            if pct >= last_pct + 10:
                                last_pct = pct
                                self.log(f"   {downloaded/(1024*1024):.1f}/{total/(1024*1024):.1f} MB ({pct}%)")
            _patiently(os.replace, tmp_path, path)
            digest = _compute_sha256(path)
            if digest != expected:
                try: os.remove(path)
                except OSError: pass
                try:
                    if os.path.isfile(sidecar): os.remove(sidecar)
                except OSError:
                    pass
                raise RuntimeError(
                    f"SHA-256 mismatch for {self.config['file']}: expected {expected}, got {digest}"
                )
            with open(sidecar, 'w') as f:
                f.write(expected)
            self.log(f"Model ready: {os.path.getsize(path)/(1024*1024):.1f} MB (sha256: {digest[:12]}…)"); return path
        except Exception as e:
            if os.path.exists(path + '.tmp'): os.remove(path + '.tmp')
            raise RuntimeError(f"Download failed: {e}")


_engine_cache = {'key': None, 'engine': None}
_engine_lock = threading.Lock()

def get_engine(model_key, log_fn=None, gpu_device=-1):
    cache_key = (model_key, int(gpu_device) if gpu_device is not None else -1)
    with _engine_lock:
        if _engine_cache['key'] == cache_key and _engine_cache['engine'] is not None:
            eng = _engine_cache['engine']; eng.log = log_fn or print; return eng
        eng = AlphaCutEngine(model_key, log_fn=log_fn, gpu_device=cache_key[1]); eng.load()
        _engine_cache['key'] = cache_key; _engine_cache['engine'] = eng; return eng


class ChromaKeyEngine(AlphaCutEngine):
    """Finds a green or blue screen by color. It stands in for the AI model, so every setting works with it."""

    def __init__(self, color, key):
        self._screen = 1 if color == 'green' else 2
        self._others = [c for c in range(3) if c != self._screen]
        self._strength = max(1, key[self._screen] - max(key[c] for c in self._others))
        self._mask_buffer = deque(maxlen=9)

    def predict_mask(self, pil_img, roi=None):
        rgb = np.asarray(pil_img.convert('RGB'), dtype=np.float32)
        # 1.0 is as green as the screen. Skin, gray and every other color come out at 0 or below.
        screen = rgb[..., self._screen] - np.maximum(rgb[..., self._others[0]], rgb[..., self._others[1]])
        alpha = np.clip((0.65 - screen / self._strength) / 0.6, 0, 1)
        mask = Image.fromarray((alpha * 255).astype(np.uint8), 'L')
        roi_box = self.roi_to_box(pil_img.size, roi)
        if roi_box:
            full = Image.new('L', pil_img.size, 0)
            full.paste(mask.crop(roi_box), roi_box)
            return full
        return mask


def job_engine(model_key, chroma=None, log_fn=None, gpu_device=-1):
    """Return what makes the masks: a color keyer when *chroma* describes a screen, else the AI model."""
    if chroma:
        return ChromaKeyEngine(**chroma)
    return get_engine(model_key, log_fn=log_fn, gpu_device=gpu_device)


def detect_chroma_background(video_path):
    """Sample three frames and test corner patches for green/blue dominance.

    Returns a dict  {'color': 'green'|'blue', 'key': (r, g, b)} with the screen's
    own color when a solid-colour background is detected, or *None* otherwise.
    """
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return None
    info = get_video_info(video_path)
    if not info:
        return None
    duration = info.get('duration', 0)
    if duration < 0.1:
        return None

    green_hits = []
    blue_hits = []
    total = 0

    for frac in (0.25, 0.50, 0.75):
        t = duration * frac
        cmd = [ffmpeg, '-ss', f'{t:.3f}', *input_args(video_path),
               '-frames:v', '1', '-vf', 'scale=100:100',
               '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1',
               '-loglevel', 'quiet']
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=15,
                                  creationflags=_SUBPROCESS_FLAGS)
            raw = proc.stdout
            if len(raw) < 100 * 100 * 3:
                continue
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(100, 100, 3)
        except Exception:
            continue

        # Sample four 10x10 corner patches
        corners = [
            arr[0:10,   0:10],   # top-left
            arr[0:10,  90:100],  # top-right
            arr[90:100, 0:10],   # bottom-left
            arr[90:100, 90:100], # bottom-right
        ]
        for patch in corners:
            r = int(patch[:, :, 0].mean())
            g = int(patch[:, :, 1].mean())
            b = int(patch[:, :, 2].mean())
            total += 1
            if g > 80 and g > r * 1.3 and g > b * 1.3:
                green_hits.append((r, g, b))
            elif b > 80 and b > r * 1.3 and b > g * 1.2:
                blue_hits.append((r, g, b))

    if total == 0:
        return None
    threshold = total * 0.6
    for color, hits in (('green', green_hits), ('blue', blue_hits)):
        if len(hits) >= threshold:
            return {'color': color, 'key': tuple(int(v) for v in np.median(hits, axis=0))}
    return None


class ChromaDetectWorker(QThread):
    """Run detect_chroma_background() off the GUI thread."""
    result = pyqtSignal(object)  # dict or None

    def __init__(self, video_path, parent=None):
        super().__init__(parent)
        self.video_path = video_path
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        if self._cancelled:
            self.result.emit(None)
            return
        res = detect_chroma_background(self.video_path)
        if not self._cancelled:
            self.result.emit(res)


# ═══════════════════════════════════════════════════════════════════════════════
# FFMPEG UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════
def find_ffmpeg():
    ff = shutil.which('ffmpeg')
    if ff: return ff
    for p in [r"C:\ffmpeg\bin\ffmpeg.exe", r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
              os.path.expanduser("~/ffmpeg/bin/ffmpeg.exe"), "/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg"]:
        if os.path.isfile(p): return p
    return None

def find_ffprobe():
    fp = shutil.which('ffprobe')
    if fp: return fp
    ff = find_ffmpeg()
    if ff:
        probe = os.path.join(os.path.dirname(ff), 'ffprobe' + ('.exe' if sys.platform == 'win32' else ''))
        if os.path.isfile(probe): return probe
    return None

def _frame_rate(stream):
    """Read a stream's frame rate. Variable-rate files report their clock (often 1000) as the nominal rate."""
    def rate(key):
        num, _, den = str(stream.get(key) or '0/1').partition('/')
        return float(num) / float(den or 1) if float(den or 1) else 0.0
    nominal, average = rate('r_frame_rate'), rate('avg_frame_rate')
    if nominal > 120 and nominal > average * 1.5:
        return average or 30.0
    return nominal or average or 30.0


def _is_sideways(stream):
    """True when the player has to turn the picture a quarter turn, as with portrait phone video."""
    turns = [d.get('rotation') for d in stream.get('side_data_list', [])] + [stream.get('tags', {}).get('rotate')]
    return any(t is not None and round(float(t)) % 180 == 90 for t in turns)


def get_video_info(filepath):
    ffprobe = find_ffprobe()
    if not ffprobe:
        _log_warning("ffprobe not found; video metadata unavailable")
        return None
    try:
        sequence = _SEQUENCES.get(filepath)
        cmd = [ffprobe, '-v', 'quiet', '-print_format', 'json', '-show_format', '-show_streams', *input_args(filepath)]
        result = subprocess.run(cmd, capture_output=True, encoding='utf-8', errors='replace', timeout=_FFMPEG_TIMEOUT, creationflags=_SUBPROCESS_FLAGS)
        if result.returncode != 0:
            _log_warning(f"ffprobe failed for {os.path.basename(filepath)}: {(result.stderr or '')[-400:]}")
            return None
        data = json.loads(result.stdout)
        streams = data.get('streams', [])
        audio_codecs = [s.get('codec_name', '') for s in streams if s.get('codec_type') == 'audio']
        for stream in streams:
            if stream.get('codec_type') == 'video':
                fps = sequence['fps'] if sequence else _frame_rate(stream)
                dur = len(sequence['files']) / fps if sequence else float(data.get('format', {}).get('duration', 0))
                width, height = int(stream.get('width', 0)), int(stream.get('height', 0))
                if _is_sideways(stream):
                    width, height = height, width  # FFmpeg turns the frames upright as it decodes.
                return {'width': width, 'height': height,
                        'fps': round(fps, 3), 'duration': dur,
                        'total_frames': len(sequence['files']) if sequence else int(fps * dur) if dur > 0 else 0,
                        'codec': stream.get('codec_name', 'unknown'),
                        'has_audio': bool(audio_codecs), 'audio_codecs': audio_codecs,
                        'color_space': '' if stream.get('color_space', 'unknown') == 'unknown' else stream['color_space'],
                        'primaries': '' if stream.get('color_primaries', 'unknown') == 'unknown' else stream['color_primaries'],
                        'hdr': {'smpte2084': 'PQ', 'arib-std-b67': 'HLG'}.get(stream.get('color_transfer'), ''),
                        'linear': stream.get('color_transfer') == 'linear',
                        'is_yuv': stream.get('pix_fmt', '').startswith(('yuv', 'nv', 'p0', 'p2', 'uyvy', 'yuyv'))}
        _log_warning(f"ffprobe found no video stream in {os.path.basename(filepath)}")
    except Exception as e:
        _log_warning(f"Video metadata read failed for {os.path.basename(filepath)}: {e}")
    return None

def estimate_output_size(info, fmt, quality=70):
    """Return a rough output size in MB, on the high side of what film footage gives."""
    if not info: return 0
    fmt = normalize_encoder_format(fmt)
    # Bytes per pixel and frame at quality 70. Two film shots measured prores 1.5, png 1.6, webm 0.02 to 0.04,
    # mp4 0.007, hevc 0.005, greenscreen 0.008 and matte 0.017. Noisy camera footage takes more.
    size = {'prores': 1.7, 'png_seq': 1.7, 'fg_alpha': 0.05, 'webm': 0.06, 'mp4': 0.02, 'hevc': 0.015, 'av1': 0.012,
            'greenscreen': 0.025, 'matte': 0.03, 'webp_anim': 0.12, 'gif_anim': 0.3}.get(fmt, 0.5)
    if fmt == 'prores':
        size = min(size, (800 + (quality / 100) ** 1.5 * 7200) / 2048)  # its budget is bits per 256 pixels
    elif size < 0.1:
        size *= 2 ** ((quality - 70) / 32)
    return size * info['width'] * info['height'] * info['total_frames'] / (1024 * 1024)

def _size_text(mb):
    return f"{mb / 1024:.1f} GB" if mb >= 1024 else f"{max(mb, 1):.0f} MB"

def check_disk_space(needs):
    """Raise JobError when a drive can't hold what a job will write. *needs* lists (folder, MB)."""
    drives = {}
    for folder, mb in needs:
        folder = os.path.abspath(folder)
        while not os.path.isdir(folder) and os.path.dirname(folder) != folder:
            folder = os.path.dirname(folder)
        if os.path.isdir(folder):
            drives.setdefault(os.stat(folder).st_dev, [folder, 0])[1] += mb
    for folder, mb in drives.values():
        free = shutil.disk_usage(folder).free / (1024 * 1024)
        if free < mb:
            raise JobError(f"Not enough disk space in {folder}. This job needs about {_size_text(mb)} and "
                           f"{_size_text(free)} is free.")


def animated_export_memory_limit_mb():
    try:
        return max(256, int(os.environ.get('ALPHACUT_ANIMATION_MEMORY_LIMIT_MB', '1536')))
    except (TypeError, ValueError):
        return 1536


def estimate_animation_memory_mb(frame_count, width, height, fmt):
    """Estimate peak Python-side memory for PIL animated WebP/GIF encoding."""
    try:
        frame_count = max(0, int(frame_count))
        width = max(0, int(width))
        height = max(0, int(height))
    except (TypeError, ValueError):
        return 0
    if frame_count == 0 or width == 0 or height == 0:
        return 0
    rgba_mb = frame_count * width * height * 4 / (1024 * 1024)
    multiplier = 1.35 if fmt == 'webp_anim' else 1.15
    return rgba_mb * multiplier


def pil_to_qimage(pil_img):
    if not _HAS_QT:
        raise RuntimeError("pil_to_qimage requires PyQt6")
    img = pil_img.convert('RGBA'); data = img.tobytes('raw', 'RGBA')
    return QImage(data, img.width, img.height, img.width * 4, QImage.Format.Format_RGBA8888).copy()

def build_mask_preview_qimages(source_img, mask):
    """Build B/W, gray, and red/green overlay preview images for a mask."""
    mask_gray = mask.convert('L')
    mask_bw = mask_gray.point(lambda v: 255 if v >= 128 else 0)
    src = source_img.convert('RGB')
    m = np.array(mask_gray, dtype=np.float32) / 255.0
    rgb = np.array(src, dtype=np.float32)
    keep = np.array([34, 197, 94], dtype=np.float32)
    remove = np.array([239, 68, 68], dtype=np.float32)
    overlay_color = keep[None, None, :] * m[:, :, None] + remove[None, None, :] * (1.0 - m[:, :, None])
    overlay = np.clip(rgb * 0.55 + overlay_color * 0.45, 0, 255).astype(np.uint8)
    overlay_img = Image.fromarray(overlay, 'RGB')
    return (
        pil_to_qimage(mask_bw.convert('RGB')),
        pil_to_qimage(mask_gray.convert('RGB')),
        pil_to_qimage(overlay_img),
    )


def inspect_mask_quality(mask):
    """Return lightweight preview metrics for a single L-mode mask."""
    arr = np.array(mask.convert('L'), dtype=np.float32) / 255.0
    if arr.size == 0:
        return {
            'foreground_pct': 0.0,
            'transparent_pct': 0.0,
            'transition_pct': 0.0,
            'edge_density_pct': 0.0,
            'jitter_risk': 'unknown',
            'warnings': [{'key': 'mask_quality.warn.empty', 'default': 'Mask preview is empty.'}],
        }
    foreground_pct = float((arr >= 0.50).mean() * 100.0)
    transparent_pct = float((arr <= 0.05).mean() * 100.0)
    transition_pct = float(((arr > 0.05) & (arr < 0.95)).mean() * 100.0)
    if arr.shape[0] > 1 and arr.shape[1] > 1:
        gy, gx = np.gradient(arr)
        edge_strength = np.hypot(gx, gy)
        edge_density_pct = float((edge_strength > 0.08).mean() * 100.0)
    else:
        edge_density_pct = 0.0
    if edge_density_pct > 18.0 or transition_pct > 28.0:
        jitter_risk = 'high'
    elif edge_density_pct > 10.0 or transition_pct > 14.0:
        jitter_risk = 'medium'
    else:
        jitter_risk = 'low'

    warnings = []
    if foreground_pct < 1.0:
        warnings.append({
            'key': 'mask_quality.warn.tiny_subject',
            'default': 'Subject coverage is very small; choose an ROI or try a portrait/general model.',
        })
    elif foreground_pct > 96.0:
        warnings.append({
            'key': 'mask_quality.warn.full_frame',
            'default': 'Mask covers almost the entire frame; try another model or invert only when intentional.',
        })
    if transition_pct > 28.0:
        warnings.append({
            'key': 'mask_quality.warn.soft_mask',
            'default': 'Large semi-transparent area detected; reduce edge softness or inspect Mask Gray before export.',
        })
    if edge_density_pct > 18.0:
        warnings.append({
            'key': 'mask_quality.warn.edge_noise',
            'default': 'Busy mask edge detected; try temporal smoothing, ROI, or a higher-quality model.',
        })

    return {
        'foreground_pct': foreground_pct,
        'transparent_pct': transparent_pct,
        'transition_pct': transition_pct,
        'edge_density_pct': edge_density_pct,
        'jitter_risk': jitter_risk,
        'warnings': warnings,
    }


def format_mask_quality_summary(metrics):
    risk = str(metrics.get('jitter_risk', 'unknown'))
    risk_label = _tr(f"mask_quality.risk.{risk}", risk.upper())
    return _trf(
        "mask_quality.summary",
        "Mask: foreground {foreground:.0f}% | transparent {transparent:.0f}% | transition {transition:.1f}% | edge {edge:.1f}% | jitter risk {risk}",
        foreground=metrics.get('foreground_pct', 0.0),
        transparent=metrics.get('transparent_pct', 0.0),
        transition=metrics.get('transition_pct', 0.0),
        edge=metrics.get('edge_density_pct', 0.0),
        risk=risk_label,
    )


def mask_quality_warning_texts(metrics):
    return [_tr(item.get('key', ''), item.get('default', '')) for item in metrics.get('warnings', [])]


def _ftime(s):
    if s < 60: return f"{s:.0f}s"
    if s < 3600: return f"{s/60:.1f}m"
    return f"{s/3600:.1f}h"


# ═══════════════════════════════════════════════════════════════════════════════
# MEMORY MONITORING
# ═══════════════════════════════════════════════════════════════════════════════
def get_memory_usage():
    """Return dict with ram_used_mb, ram_total_mb, ram_pct. Cross-platform."""
    try:
        import psutil
        vm = psutil.virtual_memory()
        return {'ram_used_mb': vm.used / (1024*1024), 'ram_total_mb': vm.total / (1024*1024),
                'ram_pct': vm.percent}
    except ImportError:
        pass
    # Fallback: /proc/meminfo on Linux
    if os.path.isfile('/proc/meminfo'):
        try:
            with open('/proc/meminfo') as f:
                lines = f.readlines()
            info = {}
            for line in lines:
                parts = line.split()
                if len(parts) >= 2:
                    info[parts[0].rstrip(':')] = int(parts[1])
            total = info.get('MemTotal', 0) / 1024
            avail = info.get('MemAvailable', info.get('MemFree', 0)) / 1024
            used = total - avail
            return {'ram_used_mb': used, 'ram_total_mb': total,
                    'ram_pct': (used / total * 100) if total > 0 else 0}
        except Exception:
            pass
    # Fallback: Windows GlobalMemoryStatusEx
    if sys.platform == 'win32':
        try:
            import ctypes
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            mem = MEMORYSTATUSEX(); mem.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
            total = mem.ullTotalPhys / (1024*1024)
            avail = mem.ullAvailPhys / (1024*1024)
            return {'ram_used_mb': total - avail, 'ram_total_mb': total,
                    'ram_pct': mem.dwMemoryLoad}
        except Exception:
            pass
    return {'ram_used_mb': 0, 'ram_total_mb': 0, 'ram_pct': 0}


def suggest_resolution(video_info, model_key):
    """Suggest optimal resolution based on model input size and video dimensions."""
    if not video_info:
        return 0, ""
    w, h = video_info['width'], video_info['height']
    cfg = MODELS.get(model_key, {})
    model_size = cfg.get('size', (320, 320))[0]  # model input resolution

    # If video is already at or below model input, no downscale needed
    if max(w, h) <= model_size:
        return 0, f"Video is {w}x{h}, model input is {model_size}px: no downscale needed"

    # Suggested tiers based on model input size
    # For 320px models: 1080p is the sweet spot; higher res wastes memory with no quality gain
    # For 1024px models: 1440p is the sweet spot; can benefit from more detail
    if model_size <= 320:
        sweet_spot = 1080
    else:
        sweet_spot = 1440

    # Only suggest downscale if video exceeds the sweet spot
    if max(w, h) <= sweet_spot:
        suggested = 0
    else:
        suggested = sweet_spot

    if suggested == 0:
        return 0, f"Resolution OK for {model_size}px model"

    # Calculate memory estimate
    ratio = suggested / max(w, h)
    sw, sh = int(w * ratio), int(h * ratio)
    est_ram_per_frame = sw * sh * 4 * 3 / (1024 * 1024)  # RGBA * 3 copies
    msg = (f"Video is {w}x{h}, model input is {model_size}px. "
           f"Suggest {suggested}px ({sw}x{sh}): saves ~{est_ram_per_frame:.0f} MB/frame RAM")
    return suggested, msg


# ═══════════════════════════════════════════════════════════════════════════════
# FRAME PIPES: video frames in and out of FFmpeg without temporary images
# ═══════════════════════════════════════════════════════════════════════════════
class JobError(RuntimeError):
    """A failure whose message is written for the user."""


class JobCancelled(Exception):
    """The user stopped the job."""


class _MessageTail:
    """Reads a process's messages while it runs, because a full pipe would stall it."""

    def __init__(self, stream, keep=20):
        self._lines = deque(maxlen=keep)
        self._thread = threading.Thread(target=self._read, args=(stream,), daemon=True)
        self._thread.start()

    def _read(self, stream):
        for line in stream:
            self._lines.append(line.decode('utf-8', 'replace').strip())

    def text(self):
        """Return the last messages. Call it once the process has ended."""
        self._thread.join(5)
        return '\n'.join(self._lines) or 'FFmpeg gave no reason.'


class FrameReader:
    """Iterates over a video's frames as RGB images."""

    def __init__(self, ffmpeg, path, info, max_res=0, seconds=None):
        self.size = scaled_size(info['width'], info['height'], max_res)
        cmd = [ffmpeg, '-nostdin', '-v', 'warning']
        if seconds:
            cmd += ['-t', f'{seconds:.3f}']
        cmd += [*input_args(path), '-map', '0:v:0', '-r', str(info['fps']), *decode_filter_args(info, max_res),
                '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1']
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      creationflags=_SUBPROCESS_FLAGS)
        self._messages = _MessageTail(self._proc.stderr)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self._proc.poll() is None:
            self._proc.kill()
        self._proc.stdout.close()
        self._proc.wait()

    def __iter__(self):
        frame_bytes = self.size[0] * self.size[1] * 3
        while len(data := self._proc.stdout.read(frame_bytes)) == frame_bytes:
            yield Image.frombytes('RGB', self.size, data)
        if self._proc.wait() != 0:
            raise JobError(f"FFmpeg could not read the video.\n{self._messages.text()}")


def _patiently(action, *paths):
    """Move or delete a file that was just written. A virus scanner can hold it for a moment, so try for 2 seconds."""
    for wait in (0.1, 0.2, 0.4, 0.6, 0.7):
        try:
            return action(*paths)
        except PermissionError:
            time.sleep(wait)
    return action(*paths)


class FrameWriter:
    """Encodes images sent to it. The file gets its real name only once it is complete."""

    def __init__(self, ffmpeg, path, mode, size, fps, video_args, audio_path=None, audio_args=()):
        base, ext = os.path.splitext(path)
        self.path = path
        self._part = f'{base}.part{ext}'
        cmd = [ffmpeg, '-y', '-v', 'warning', '-f', 'rawvideo', '-pix_fmt', {'RGBA': 'rgba', 'RGB': 'rgb24'}[mode],
               '-s', f'{size[0]}x{size[1]}', '-framerate', str(fps), '-i', 'pipe:0']
        if audio_path:
            cmd += ['-i', audio_path]
        cmd += ['-map', '0:v', *video_args]
        if audio_path:
            cmd += ['-map', '1:a', *audio_args]
        self._proc = subprocess.Popen([*cmd, self._part], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                      stderr=subprocess.PIPE, creationflags=_SUBPROCESS_FLAGS)
        self._messages = _MessageTail(self._proc.stderr)

    def write(self, img):
        try:
            self._proc.stdin.write(img.tobytes())
        except OSError:
            self._proc.wait()
            raise JobError(self._reason()) from None

    def _reason(self):
        return f"Encoding failed for {os.path.basename(self.path)}.\n{self._messages.text()}"

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type and self._proc.poll() is None:
            self._proc.kill()
        try:
            self._proc.stdin.close()
        except OSError:
            pass  # FFmpeg has already gone, and its exit code tells the rest.
        failed = self._proc.wait() != 0
        if exc_type or failed:
            try: _patiently(os.remove, self._part)
            except OSError: pass
            if not exc_type:
                raise JobError(self._reason())
        else:
            _patiently(os.replace, self._part, self.path)


def _has_clear_parts(frame):
    """Return whether at least 1% of an RGBA frame is mostly see-through."""
    return sum(frame.getchannel('A').histogram()[:128]) > 0.01 * frame.width * frame.height


def transparency_survived(ffmpeg, path, number, size):
    """Read back frame *number* of a finished export and look for its clear parts. None means it couldn't be read."""
    try:
        if path.lower().endswith(('.webp', '.gif')):  # these merge frames that look the same, so numbers can shift
            with Image.open(path) as img:
                return any(_has_clear_parts(frame.convert('RGBA')) for frame in ImageSequence.Iterator(img))
        # FFmpeg's own VP9 decoder ignores transparency.
        decoder = ['-c:v', 'libvpx-vp9'] if path.lower().endswith('.webm') else []
        width, height = size
        done = subprocess.run([ffmpeg, '-nostdin', '-v', 'error', *decoder, '-i', path, '-frames:v', '1',
                               '-vf', f'select=eq(n\\,{number}),format=rgba,crop={width}:{height}:0:0',
                               '-f', 'rawvideo', 'pipe:1'],
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=_SUBPROCESS_FLAGS)
        return _has_clear_parts(Image.frombytes('RGBA', size, done.stdout))
    except (OSError, ValueError):
        return None


def _with_last_flag(items):
    """Yield (item, is_last) pairs."""
    items = iter(items)
    for item in items:
        for following in items:
            yield item, False
            item = following
        yield item, True


def _save_json(path, data):
    """Write JSON so a crash or full disk leaves the old file, never half of the new one."""
    part = f'{path}.part'
    with open(part, 'w', encoding='utf-8') as f:
        json.dump(data, f)
    _patiently(os.replace, part, path)


def _file_stamp(path):
    stats = [os.stat(name) for name in (_SEQUENCES[path]['files'] if path in _SEQUENCES else [path])]
    return [os.path.abspath(path), sum(st.st_size for st in stats), max(st.st_mtime_ns for st in stats)]


def _mask_path(folder, index):
    return os.path.join(folder, f'mask_{index + 1:06d}.png')

MASK_BYTES_PER_PIXEL = 0.15  # soft-edged masks from film footage measured 0.12

def _lock_folder(folder):
    """Hold *folder* for this job. Returns None while another job, here or in another window, has it."""
    os.makedirs(os.path.dirname(folder), exist_ok=True)
    lock = open(folder + '.lock', 'a')
    try:
        if sys.platform == 'win32':
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return lock
    except OSError:
        lock.close()
        return None

def _unlock_folder(lock):
    lock.close()  # closing gives the lock up
    try:
        os.remove(lock.name)
    except OSError:
        pass


def _frame_durations(count, fps, step_ms):
    """Return per-frame times in ms that add up to the real length. Formats round each one to *step_ms*."""
    ends = [round(i * 1000 / fps / step_ms) * step_ms for i in range(count + 1)]
    return [max(step_ms, b - a) for a, b in zip(ends, ends[1:])]


# ═══════════════════════════════════════════════════════════════════════════════
# PROCESSING WORKER (single video): masks first, then the finished frames
# ═══════════════════════════════════════════════════════════════════════════════
class ProcessingWorker(QThread):
    progress = pyqtSignal(int)
    frame_info = pyqtSignal(int, int)
    status = pyqtSignal(str)
    log = pyqtSignal(str)
    preview = pyqtSignal(object)
    memory_update = pyqtSignal(float)   # RAM %
    finished = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, input_path, output_path, model_key, output_format, max_res,
                 edge_softness=0, mask_shift=0, temporal_smooth=0, keep_audio=True,
                 frame_skip=1, invert_mask=False, spill_strength=0, spill_color='green',
                 shadow_strength=0, clean_edges=False, bg_color=None, bg_image_path=None,
                 quality=70, roi=None, mask_edits=None, gpu_device=-1,
                 limit_seconds=None, allow_large_animation=False, chroma=None):
        super().__init__()
        self.input_path = input_path; self.output_path = output_path
        self.model_key = model_key; self.output_format = output_format
        self.max_res = max_res; self.edge_softness = edge_softness
        self.mask_shift = mask_shift; self.temporal_smooth = temporal_smooth
        self.keep_audio = keep_audio; self.frame_skip = max(1, frame_skip)
        self.invert_mask = invert_mask; self.spill_strength = spill_strength
        self.spill_color = spill_color; self.shadow_strength = shadow_strength; self.clean_edges = clean_edges
        self.bg_color = bg_color; self.bg_image_path = bg_image_path
        self.quality = max(0, min(100, quality))
        self.roi = roi
        self.mask_edits = mask_edits or []
        self.gpu_device = int(gpu_device) if gpu_device is not None else -1
        self.limit_seconds = limit_seconds
        self.allow_large_animation = bool(allow_large_animation)
        self.chroma = chroma   # result of detect_chroma_background(), or None to use the AI model
        self._bg_image = None
        self._cancelled = False

    def cancel(self): self._cancelled = True

    def run(self):
        try: self._process()
        except Exception as e:
            if not self._cancelled:
                self.error.emit(f"{type(e).__name__}: {e}\n{traceback.format_exc()}")

    def _process(self):
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            self.error.emit("FFmpeg not found!\nInstall from: https://ffmpeg.org/download.html"); return
        self.status.emit("Analyzing video...")
        self.log.emit(f"Input: {self.input_path}")
        info = get_video_info(self.input_path)
        if not info:
            self.error.emit("Could not read video."); return
        if self.limit_seconds:
            limit = max(0.1, min(float(self.limit_seconds), info.get('duration', float(self.limit_seconds)) or float(self.limit_seconds)))
            info = dict(info)
            info['duration'] = limit
            info['total_frames'] = max(1, int(info['fps'] * limit))
            self.log.emit(f"Preview duration: {limit:.1f}s")
        fps = info['fps']; w, h = info['width'], info['height']
        self.log.emit(f"{w}x{h} @ {fps}fps | ~{info['total_frames']} frames | {info['duration']:.1f}s")
        if hdr_note(info):
            self.log.emit(hdr_note(info))
        if info.get('has_audio'):
            self.log.emit(f"Audio: {'passthrough' if self.keep_audio else 'stripped'}")
        sw, sh = scaled_size(w, h, self.max_res)
        if (sw, sh) != (w, h):
            self.log.emit(f"Scaling to {sw}x{sh}")
        if self.frame_skip > 1:
            self.log.emit(f"Frame skip: every {self.frame_skip} frames (mask interpolation)")

        # Memory check before starting
        mem = get_memory_usage()
        if mem['ram_pct'] > 0:
            self.log.emit(f"RAM: {mem['ram_used_mb']:.0f}/{mem['ram_total_mb']:.0f} MB ({mem['ram_pct']:.0f}%)")
            if mem['ram_pct'] > 85:
                self.log.emit("WARNING: High memory usage: consider lowering resolution")

        # Masks live in a folder named after the input, so an interrupted job can carry on.
        # A preview gets its own folder and leaves that one alone.
        masks_dir = os.path.join(APP_DIR, f"wip_{_stable_resume_id(self.input_path)}")
        lock = None if self.limit_seconds else _lock_folder(masks_dir)
        if not lock and not self.limit_seconds:
            self.log.emit("Another job is working on this video, so this one keeps its masks separate and can't be resumed.")
        self._clear_frame = None  # the first frame with see-through parts, for checking the finished file
        private_dir = None if lock else tempfile.mkdtemp(prefix='alphacut_')
        masks_dir = private_dir or masks_dir
        self._encode_error = None
        try:
            self._load_background((sw, sh))
            total = self._make_masks(ffmpeg, masks_dir, info)
            self.status.emit("Encoding output...")
            try:
                out = self._encode(ffmpeg, masks_dir, fps, info, total)
            except JobError as e:
                if self.output_format not in HARDWARE_ENCODERS:
                    raise
                self.log.emit(f"WARNING: The graphics card could not encode this video, so the processor does it instead.\n{e}")
                self.output_format = normalize_encoder_format(self.output_format)
                out = self._encode(ffmpeg, masks_dir, fps, info, total)
            if out and self._clear_frame is not None:
                self._check_transparency(ffmpeg, out, (sw, sh))
            if out and (os.path.isfile(out) or os.path.isdir(out)):
                shutil.rmtree(masks_dir, ignore_errors=True)
                self.progress.emit(100)
                if os.path.isfile(out): self.log.emit(f"Output: {out} ({os.path.getsize(out)/(1024*1024):.1f} MB)")
                else: self.log.emit(f"Output: {out}")
                self.finished.emit(out)
            elif not self._encode_error:
                self.error.emit("Encoding failed.")
        except JobCancelled:
            self.log.emit("Cancelled")
        except (JobError, OSError) as e:
            if os.path.isfile(_mask_path(masks_dir, 0)) and not private_dir:
                self.log.emit("Finished masks are kept. Start the same job again to continue from there.")
            self.error.emit(str(e))
        finally:
            if private_dir: shutil.rmtree(private_dir, ignore_errors=True)
            if lock: _unlock_folder(lock)

    def _check_transparency(self, ffmpeg, path, size):
        self.status.emit("Checking transparency...")
        survived = transparency_survived(ffmpeg, path, self._clear_frame, size)
        if survived is None:
            self.log.emit("The transparency couldn't be checked, because this FFmpeg can't read the file back.")
        elif survived:
            self.log.emit("Transparency checked: the finished file has it.")
        else:
            raise JobError(f"{os.path.basename(path)} was written, but its background is solid. "
                           "Choose PNG Image Sequence or try another FFmpeg build.")

    def _load_background(self, size):
        picture = open_background(self.bg_image_path)
        if picture:
            self._bg_image = picture.resize(size, Image.Resampling.LANCZOS)
            self.log.emit(f"Background image: {os.path.basename(self.bg_image_path)}")

    def _mask_settings(self):
        """Everything that changes a mask. Saved masks are reused only when all of it matches."""
        settings = {
            'version': APP_VERSION, 'source': _file_stamp(self.input_path),
            'model': None if self.chroma else self.model_key, 'chroma': self.chroma,
            'max_res': self.max_res, 'edge': self.edge_softness, 'shift': self.mask_shift,
            'temporal': self.temporal_smooth, 'frame_skip': self.frame_skip,
            'roi': self.roi, 'mask_edits': self.mask_edits,
        }
        return json.loads(json.dumps(settings, default=str))

    def _saved_masks(self, masks_dir, settings):
        """Return (finished masks, frame total) from an earlier run. The total is 0 until all are done."""
        try:
            with open(os.path.join(masks_dir, 'job.json'), encoding='utf-8') as f:
                saved = json.load(f)
        except (OSError, ValueError):
            return 0, 0
        if saved.get('settings') != settings:
            self.log.emit("The source or settings changed since this job was interrupted, so it starts over.")
            return 0, 0
        done = 0
        while os.path.isfile(_mask_path(masks_dir, done)):
            done += 1
        # A power cut can leave the newest files empty.
        while done:
            try:
                self._open_mask(masks_dir, done - 1); break
            except JobError:
                done -= 1
        total = saved.get('total', 0)
        return done, total if done == total else 0

    def _open_mask(self, masks_dir, index):
        path = _mask_path(masks_dir, index)
        try:
            with Image.open(path) as img:
                return img.convert('L')
        except OSError:
            try: os.remove(path)
            except OSError: pass
            raise JobError(f"The saved mask for frame {index + 1} is damaged. Start the job again to redo it.") from None

    def _render(self, img, mask):
        flatten = FLATTEN_COLORS.get(normalize_encoder_format(self.output_format))
        result, final_mask = AlphaCutEngine.render(
            img, mask, self.shadow_strength, self.invert_mask, self.spill_strength,
            self.spill_color, self.bg_color, self._bg_image, flatten, self.clean_edges, self.chroma)
        return final_mask.convert('RGB') if self.output_format == 'matte' else result

    def _make_masks(self, ffmpeg, masks_dir, info):
        """Save one mask per frame and return the number of frames."""
        settings = self._mask_settings()
        done, total = self._saved_masks(masks_dir, settings)
        if not done:
            shutil.rmtree(masks_dir, ignore_errors=True)
        width, height = scaled_size(info['width'], info['height'], self.max_res)
        left = 0 if total else max(0, info['total_frames'] - done)
        check_disk_space([
            (masks_dir, left * width * height * MASK_BYTES_PER_PIXEL / (1024 * 1024)),
            (os.path.dirname(os.path.abspath(self.output_path)),
             estimate_output_size({**info, 'width': width, 'height': height}, self.output_format, self.quality)),
        ])
        if total:
            self.log.emit(f"All {total} masks are already finished, going straight to encoding")
            return total
        if done:
            self.log.emit(f"Continuing after frame {done}")
        os.makedirs(masks_dir, exist_ok=True)
        job_file = os.path.join(masks_dir, 'job.json')
        _save_json(job_file, {'settings': settings})

        self.status.emit("Loading AI model..." if not self.chroma else "Reading the screen color...")
        self.progress.emit(1)
        engine = job_engine(self.model_key, self.chroma, self.log.emit, self.gpu_device)
        engine.reset_temporal()
        self.progress.emit(5)

        refine = self.edge_softness > 0 or self.mask_shift != 0 or self.temporal_smooth > 0
        if refine:
            self.log.emit(f"Refinement: edge={self.edge_softness} shift={self.mask_shift} temporal={self.temporal_smooth}")
        if self.invert_mask:
            self.log.emit("Mask inversion: ON")
        if self.spill_strength > 0:
            self.log.emit(f"Spill suppression: {self.spill_strength}% ({self.spill_color})")
        if self.shadow_strength > 0:
            self.log.emit(f"Shadow preservation: {self.shadow_strength}%")
        if self.bg_color is not None:
            self.log.emit(f"Background color: {self.bg_color}")
        if self.roi:
            self.log.emit("ROI selection: ON")
        if self.mask_edits:
            self.log.emit(f"Manual mask edits: {len(self.mask_edits)} stroke(s)")

        mask = None
        if done:
            # Pick up the state the interrupted run had, so the join doesn't show.
            mask = self._open_mask(masks_dir, done - 1)
            if self.temporal_smooth > 0:
                inferred = range(0, done, self.frame_skip)[-self.temporal_smooth:]
                engine.remember_masks([self._open_mask(masks_dir, i) for i in inferred])

        self.status.emit("Removing backgrounds...")
        started = time.time(); inferred = 0
        expected = info['total_frames']; preview_every = max(1, expected // 30)
        with FrameReader(ffmpeg, self.input_path, info, self.max_res, self.limit_seconds and info['duration']) as reader:
            for index, (img, is_last) in enumerate(_with_last_flag(reader)):
                if self._cancelled: raise JobCancelled
                total = index + 1
                expected = max(expected, total)
                if index < done:
                    continue
                if mask is None or is_last or index % self.frame_skip == 0:
                    mask = engine.predict_mask(img, self.roi)
                    if refine:
                        mask = engine.refine_mask(mask, self.edge_softness, self.mask_shift, self.temporal_smooth)
                    if self.mask_edits:
                        mask = AlphaCutEngine.apply_mask_edits(mask, self.mask_edits)
                    inferred += 1
                path = _mask_path(masks_dir, index)
                mask.save(path + '.part', 'PNG', compress_level=1)
                _patiently(os.replace, path + '.part', path)

                self.progress.emit(5 + int(total / expected * 75)); self.frame_info.emit(total, expected)
                made = total - done
                if made > 3:
                    speed = made / max(time.time() - started, 0.001)
                    skip_tag = f" [skip {self.frame_skip}x]" if self.frame_skip > 1 else ""
                    self.status.emit(f"Frame {total}/{expected} | {speed:.1f} fps on {engine.device}{skip_tag} | "
                                     f"ETA {_ftime((expected - total) / speed)}")
                if _HAS_QT and index % preview_every == 0:
                    self.preview.emit(pil_to_qimage(self._render(img, mask)))
                if index % 50 == 0:
                    mem = get_memory_usage()
                    if mem['ram_pct'] > 0:
                        self.memory_update.emit(mem['ram_pct'])
                        if mem['ram_pct'] > 90:
                            self.log.emit(f"WARNING: RAM at {mem['ram_pct']:.0f}%")
        if not total:
            raise JobError("No frames could be read from this video.")
        if total < info['total_frames'] * 0.95:
            self.log.emit(f"WARNING: The video ended early. {total} of about {info['total_frames']} frames could be read.")
        _save_json(job_file, {'settings': settings, 'total': total})
        elapsed = time.time() - started
        self.log.emit(f"Processed {total - done} frames ({inferred} inferred) in {_ftime(elapsed)} ({(total - done)/max(elapsed,0.1):.1f} fps)")
        return total

    def _finished_frames(self, ffmpeg, masks_dir, info, total):
        """Yield the finished frames, built from the source video and the saved masks."""
        count = 0
        with FrameReader(ffmpeg, self.input_path, info, self.max_res, self.limit_seconds and info['duration']) as reader:
            for img in reader:
                if self._cancelled: raise JobCancelled
                frame = self._render(img, self._open_mask(masks_dir, count))
                if self._clear_frame is None and self.output_format in ALPHA_FORMATS and _has_clear_parts(frame):
                    self._clear_frame = count
                yield frame
                count += 1
                self.progress.emit(80 + int(count / total * 19))
                self.status.emit(f"Encoding {self.output_format}... {count}/{total}")
                if count == total:
                    return
        raise JobError(f"Only {count} of {total} frames could be read again from the source video.")

    def _encode(self, ffmpeg, frames_dir, fps, info, total_frames=0):
        """Write the output file. *frames_dir* holds the saved masks."""
        fmt = self.output_format; q = self.quality  # 0-100 scale
        base = os.path.splitext(self.output_path)[0]
        size = scaled_size(info['width'], info['height'], self.max_res)
        frames = self._finished_frames(ffmpeg, frames_dir, info, total_frames)

        if fmt == 'png_seq':
            out_dir = self.output_path
            if os.path.splitext(out_dir)[1] != '': out_dir = base + '_frames'
            os.makedirs(out_dir, exist_ok=True)
            for i, frame in enumerate(frames):
                frame.save(os.path.join(out_dir, f'frame_{i+1:06d}.png'), 'PNG')
            return out_dir

        def _check_animation_memory_budget(label):
            estimate_mb = estimate_animation_memory_mb(total_frames, *size, fmt)
            limit_mb = animated_export_memory_limit_mb()
            msg = _trf(
                "error.animation_memory_limit",
                "{label} export would load about {estimate:.0f} MB of frames into RAM, above the {limit:.0f} MB safety limit. Use WebM VP9+Alpha or PNG sequence, lower resolution/duration, or rerun CLI with --allow-large-animation.",
                label=label,
                estimate=estimate_mb,
                limit=limit_mb,
            )
            if estimate_mb > limit_mb and not self.allow_large_animation:
                self._encode_error = msg
                self.log.emit(msg)
                self.error.emit(msg)
                return False
            if estimate_mb > limit_mb:
                self.log.emit(_trf(
                    "log.animation_memory_override",
                    "WARNING: Large {label} animation override enabled; estimated frame RAM is {estimate:.0f} MB.",
                    label=label,
                    estimate=estimate_mb,
                ))
            elif estimate_mb > limit_mb * 0.6:
                self.log.emit(_trf(
                    "log.animation_memory_estimate",
                    "{label} animation frame RAM estimate: {estimate:.0f} MB of {limit:.0f} MB limit.",
                    label=label,
                    estimate=estimate_mb,
                    limit=limit_mb,
                ))
            return True

        if fmt == 'webp_anim':
            if not _check_animation_memory_budget("Animated WebP"):
                return None
            if total_frames > 300:
                self.log.emit(f"INFO: Animated WebP with {total_frames} frames: large clips may use significant RAM. Consider WebM VP9+Alpha for videos > 10s.")
            frames_pil = [frame.convert('RGBA') for frame in frames]
            self.status.emit("Saving animated WebP...")
            frames_pil[0].save(
                base + '.webp', save_all=True, append_images=frames_pil[1:],
                duration=_frame_durations(total_frames, fps, 1), loop=0, lossless=False,
                quality=max(1, q), method=4)
            return base + '.webp'

        if fmt == 'gif_anim':
            if not _check_animation_memory_budget("Animated GIF"):
                return None
            if total_frames > 150:
                self.log.emit(f"INFO: Animated GIF with {total_frames} frames: GIF is limited to 256 colours; consider WebM VP9+Alpha for longer clips.")
            frames_gif = [_rgba_to_gif_frame(frame.convert('RGBA')) for frame in frames]
            self.status.emit("Saving animated GIF...")
            frames_gif[0].save(
                base + '.gif', save_all=True, append_images=frames_gif[1:],
                duration=_frame_durations(total_frames, fps, 10), loop=0, disposal=2, optimize=False)
            return base + '.gif'

        try:
            codec_args, pix_fmt, note = video_codec_args('mp4' if fmt == 'fg_alpha' else fmt, q)
        except ValueError as e:
            raise JobError(str(e)) from None
        self.log.emit(f"Encoding: {fmt} ({note})")
        video_args = ['-vf', encode_color_filter(pix_fmt, size), *codec_args]
        audio = {}
        if self.keep_audio and info.get('has_audio') and fmt != 'matte':
            audio = {'audio_path': self.input_path,
                     'audio_args': [*audio_codec_args(fmt, info['audio_codecs']), '-t', f"{total_frames / fps:.6f}"]}

        if fmt == 'fg_alpha':
            with (FrameWriter(ffmpeg, base + '_fg.mp4', 'RGB', size, fps, video_args, **audio) as fg,
                  FrameWriter(ffmpeg, base + '_alpha.mp4', 'RGB', size, fps, video_args) as alpha):
                for frame in frames:
                    fg.write(frame.convert('RGB'))
                    alpha.write(frame.getchannel('A').convert('RGB'))
            self.log.emit(f"FG+Alpha pair: {os.path.basename(base)}_fg.mp4 + {os.path.basename(base)}_alpha.mp4")
            return base + '_fg.mp4'

        out_file = base + format_extension(fmt)
        with FrameWriter(ffmpeg, out_file, 'RGB' if fmt == 'matte' else 'RGBA', size, fps, video_args, **audio) as writer:
            for frame in frames:
                writer.write(frame)
        return out_file


# ═══════════════════════════════════════════════════════════════════════════════
# BATCH WORKER: sequential queue of ProcessingWorkers
# ═══════════════════════════════════════════════════════════════════════════════
def _batch_error_summary(message, limit=90):
    """Return a compact first-line batch error for table display."""
    text = str(message or "Unknown error").strip()
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "Unknown error")
    first_line = " ".join(first_line.split())
    if len(first_line) <= limit:
        return first_line
    return first_line[:max(0, limit - 3)].rstrip() + "..."


class BatchWorker(QThread):
    """Processes a queue of jobs sequentially."""
    job_started = pyqtSignal(int, str)       # (index, filename)
    job_progress = pyqtSignal(int, int)      # (index, percent)
    job_status = pyqtSignal(int, str)        # (index, status_text)
    job_finished = pyqtSignal(int, str)      # (index, output_path)
    job_error = pyqtSignal(int, str)         # (index, error_msg)
    all_done = pyqtSignal(int, int)          # (completed, total)
    log = pyqtSignal(str)
    preview = pyqtSignal(object)

    record = None  # the output folder's FolderRecord. Jobs it lists as finished are skipped.

    def __init__(self, jobs):
        """jobs: list of dicts with keys: input, output, model_key, format, max_res, edge, shift, temporal, audio"""
        super().__init__()
        self.jobs = jobs
        self._cancelled = False

    def cancel(self): self._cancelled = True

    def run(self):
        completed = 0
        for i, job in enumerate(self.jobs):
            if self._cancelled: break
            self.job_started.emit(i, os.path.basename(job['input']))
            self.log.emit(f"\n{'='*40}\nBatch [{i+1}/{len(self.jobs)}]: {os.path.basename(job['input'])}")

            settings = {key: value for key, value in job.items() if key not in ('input', 'output')}
            earlier = self.record and self.record.finished(job['input'], job['output'], settings)
            if earlier:
                self.log.emit("Already finished with these settings, so it's skipped.")
                self.job_finished.emit(i, earlier)
                completed += 1
                continue
            if self.record:
                self.record.save(job['input'], job['output'], settings)

            image_job = job.get('type') == 'image'
            if image_job:
                worker = ImageProcessWorker(
                    job['input'], job['output'], job['model_key'], job['max_res'],
                    edge_softness=job['edge'], mask_shift=job['shift'],
                    invert_mask=job.get('invert_mask', False),
                    spill_strength=job.get('spill_strength', 0),
                    spill_color=job.get('spill_color', 'green'),
                    shadow_strength=job.get('shadow_strength', 0), clean_edges=job.get('clean_edges', False),
                    bg_color=job.get('bg_color'),
                    bg_image_path=job.get('bg_image_path'),
                    roi=job.get('roi'),
                    mask_edits=job.get('mask_edits'),
                    gpu_device=job.get('gpu_device', -1))
            else:
                worker = ProcessingWorker(
                    job['input'], job['output'], job['model_key'], job['format'],
                    job['max_res'], job['edge'], job['shift'], job['temporal'], job['audio'],
                    frame_skip=job.get('frame_skip', 1),
                    invert_mask=job.get('invert_mask', False),
                    spill_strength=job.get('spill_strength', 0),
                    spill_color=job.get('spill_color', 'green'),
                    shadow_strength=job.get('shadow_strength', 0), clean_edges=job.get('clean_edges', False),
                    bg_color=job.get('bg_color'),
                    bg_image_path=job.get('bg_image_path'),
                    quality=job.get('quality', 70),
                    roi=job.get('roi'),
                    mask_edits=job.get('mask_edits'),
                    gpu_device=job.get('gpu_device', -1),
                    allow_large_animation=job.get('allow_large_animation', False))

            worker_errors = []
            finished_paths = []
            worker.finished.connect(finished_paths.append)

            def _record_worker_error(msg, idx=i, errors=worker_errors):
                detail = str(msg)
                errors.append(detail)
                self.log.emit(f"Batch error [{idx+1}/{len(self.jobs)}]: {detail}")

            # Wire signals to batch relay
            worker.progress.connect(lambda pct, idx=i: self.job_progress.emit(idx, pct))
            worker.status.connect(lambda s, idx=i: self.job_status.emit(idx, s))
            worker.log.connect(self.log.emit)
            worker.error.connect(_record_worker_error)
            worker.preview.connect(self.preview.emit)
            # Sync cancel state: when batch is cancelled, propagate to worker via progress updates
            worker.progress.connect(lambda pct, w=worker: setattr(w, '_cancelled', True) if self._cancelled else None)

            # Run synchronously (we're already on a thread)
            try:
                worker.run() if image_job else worker._process()
                if self._cancelled:
                    self.job_error.emit(i, "Cancelled")
                else:
                    if worker_errors:
                        self.job_error.emit(i, worker_errors[-1])
                    elif finished_paths:
                        if self.record:
                            self.record.save(job['input'], job['output'], settings, finished_paths[-1])
                        self.job_finished.emit(i, finished_paths[-1])
                        completed += 1
                    else:
                        self.job_error.emit(i, "No output produced")
            except Exception as e:
                self.job_error.emit(i, str(e))

        self.all_done.emit(completed, len(self.jobs))


# ═══════════════════════════════════════════════════════════════════════════════
# THUMBNAIL LOADER
# ═══════════════════════════════════════════════════════════════════════════════
class ThumbnailLoader(QThread):
    """Extract small preview thumbnails from video files in a background thread."""
    thumbnail_ready = pyqtSignal(int, object)   # (row, QPixmap)

    def __init__(self, jobs, parent=None):
        """*jobs* is a list of (row, video_path) tuples."""
        super().__init__(parent)
        self._jobs      = list(jobs)
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        ffmpeg = find_ffmpeg()
        for row, path in self._jobs:
            if self._cancelled:
                break
            try:
                if is_image(path):
                    img = open_image(path)
                    img.thumbnail((80, 60), Image.Resampling.LANCZOS)
                    pixmap = QPixmap.fromImage(pil_to_qimage(img.convert('RGBA')))
                    if not pixmap.isNull():
                        self.thumbnail_ready.emit(row, pixmap)
                elif ffmpeg:
                    cmd = [ffmpeg, '-ss', '0.5', *input_args(path),
                           '-frames:v', '1', '-vf', 'scale=80:-1',
                           '-f', 'image2pipe', '-vcodec', 'png', 'pipe:1',
                           '-loglevel', 'quiet']
                    proc = subprocess.run(cmd, capture_output=True, timeout=10,
                                          creationflags=_SUBPROCESS_FLAGS)
                    if proc.returncode == 0 and proc.stdout:
                        pixmap = QPixmap()
                        pixmap.loadFromData(proc.stdout)
                        if not pixmap.isNull():
                            self.thumbnail_ready.emit(row, pixmap)
            except Exception as e:
                _log_warning(f"Thumbnail failed for {os.path.basename(path)}: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
# PREVIEW WORKER
# ═══════════════════════════════════════════════════════════════════════════════
class PreviewFrameWorker(QThread):
    result = pyqtSignal(object, object, object, object, object, object)
    status = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, input_path, model_key, max_res, edge_softness=0, mask_shift=0, seek_pct=0.1,
                 invert_mask=False, spill_strength=0, spill_color='green',
                 shadow_strength=0, clean_edges=False, bg_color=None, bg_image_path=None, roi=None, mask_edits=None,
                 gpu_device=-1, chroma=None):
        super().__init__()
        self.chroma = chroma
        self.input_path = input_path; self.model_key = model_key
        self.max_res = max_res; self.edge_softness = edge_softness
        self.mask_shift = mask_shift; self.seek_pct = seek_pct
        self.invert_mask = invert_mask; self.spill_strength = spill_strength
        self.spill_color = spill_color; self.shadow_strength = shadow_strength; self.clean_edges = clean_edges
        self.bg_color = bg_color; self.bg_image_path = bg_image_path
        self.roi = roi
        self.mask_edits = mask_edits or []
        self.gpu_device = int(gpu_device) if gpu_device is not None else -1
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        tmp = None
        try:
            if is_image(self.input_path):
                img = open_image(self.input_path)
                w, h = img.size
                if self.max_res > 0 and max(w, h) > self.max_res:
                    ratio = self.max_res / max(w, h)
                    img = img.resize((int(w * ratio), int(h * ratio)), Image.Resampling.LANCZOS)
            else:
                ffmpeg = find_ffmpeg()
                if not ffmpeg: self.error.emit("FFmpeg not found."); return
                info = get_video_info(self.input_path)
                if not info: self.error.emit("Could not read video info."); return
                seek_sec = max(0, info['duration'] * self.seek_pct)
                w, h = info['width'], info['height']
                fd, tmp = tempfile.mkstemp(suffix='.bmp', prefix='alphacut_preview_'); os.close(fd)
                cmd = [ffmpeg, '-ss', f'{seek_sec:.2f}', *input_args(self.input_path), '-frames:v', '1', '-y',
                       *decode_filter_args(info, self.max_res), tmp]
                proc = subprocess.run(cmd, capture_output=True, encoding='utf-8', errors='replace', timeout=_FFMPEG_TIMEOUT, creationflags=_SUBPROCESS_FLAGS)
                if proc.returncode != 0 or not os.path.isfile(tmp): self.error.emit("Failed to extract frame."); return
                img = Image.open(tmp)
            self.status.emit("Running AI model..." if not self.chroma else "Keying the screen...")
            engine = job_engine(self.model_key, self.chroma, lambda m: self.status.emit(m),
                                self.gpu_device)

            # Full compositing pipeline (mirrors ProcessingWorker)
            mask = engine.predict_mask(img, self.roi)
            if self.edge_softness > 0 or self.mask_shift != 0:
                mask = engine.refine_mask(mask, self.edge_softness, self.mask_shift, 0)
            if self.mask_edits:
                mask = AlphaCutEngine.apply_mask_edits(mask, self.mask_edits)
            bg_image = open_background(self.bg_image_path)
            result, current_mask = AlphaCutEngine.render(
                img, mask, self.shadow_strength, self.invert_mask, self.spill_strength,
                self.spill_color, self.bg_color, bg_image, clean_edges=self.clean_edges, chroma=self.chroma)

            mask_metrics = inspect_mask_quality(current_mask)
            mask_bw, mask_gray, mask_overlay = build_mask_preview_qimages(img, current_mask)
            self.result.emit(pil_to_qimage(img.convert('RGBA')), pil_to_qimage(result),
                             mask_bw, mask_gray, mask_overlay, mask_metrics)
        except Exception as e: self.error.emit(f"{type(e).__name__}: {e}")
        finally:
            if tmp and os.path.isfile(tmp):
                try: os.remove(tmp)
                except Exception: pass


# ═══════════════════════════════════════════════════════════════════════════════
# IMAGE PROCESS WORKER: single-image background removal
# ═══════════════════════════════════════════════════════════════════════════════
class ImageProcessWorker(QThread):
    progress = pyqtSignal(int)
    status = pyqtSignal(str)
    log = pyqtSignal(str)
    preview = pyqtSignal(object)
    finished = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, input_path, output_path, model_key, max_res=0,
                 edge_softness=0, mask_shift=0, invert_mask=False,
                 spill_strength=0, spill_color='green', shadow_strength=0, clean_edges=False,
                 bg_color=None, bg_image_path=None, roi=None, mask_edits=None,
                 gpu_device=-1):
        super().__init__()
        self.input_path = input_path; self.output_path = output_path
        self.model_key = model_key; self.max_res = max_res
        self.edge_softness = edge_softness; self.mask_shift = mask_shift
        self.invert_mask = invert_mask; self.spill_strength = spill_strength
        self.spill_color = spill_color; self.shadow_strength = shadow_strength; self.clean_edges = clean_edges
        self.bg_color = bg_color; self.bg_image_path = bg_image_path
        self.roi = roi; self.mask_edits = mask_edits or []
        self.gpu_device = int(gpu_device) if gpu_device is not None else -1
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            self.status.emit("Loading image...")
            self.progress.emit(10)
            img = open_image(self.input_path)
            bg_image = open_background(self.bg_image_path)
            w, h = img.size
            self.log.emit(f"Image: {w}x{h} | {os.path.basename(self.input_path)}")
            if self.max_res > 0 and max(w, h) > self.max_res:
                ratio = self.max_res / max(w, h)
                nw, nh = int(w * ratio), int(h * ratio)
                img = img.resize((nw, nh), Image.Resampling.LANCZOS)
                self.log.emit(f"Scaled to {nw}x{nh}")
            self.status.emit("Loading AI model...")
            self.progress.emit(20)
            engine = get_engine(self.model_key, log_fn=self.log.emit,
                                gpu_device=self.gpu_device)
            if self._cancelled:
                return
            self.status.emit("Removing background...")
            self.progress.emit(40)
            mask = engine.predict_mask(img, self.roi)
            if self._cancelled:
                return
            if self.edge_softness > 0 or self.mask_shift != 0:
                mask = engine.refine_mask(mask, self.edge_softness, self.mask_shift, 0)
            if self.mask_edits:
                mask = AlphaCutEngine.apply_mask_edits(mask, self.mask_edits)
            self.progress.emit(70)
            result, _ = AlphaCutEngine.render(
                img, mask, self.shadow_strength, self.invert_mask, self.spill_strength,
                self.spill_color, self.bg_color, bg_image, clean_edges=self.clean_edges)
            self.status.emit("Saving...")
            self.progress.emit(90)
            if self._cancelled:
                return
            out = self.output_path
            if not out.lower().endswith('.png'):
                out = os.path.splitext(out)[0] + '.png'
            result.save(out, 'PNG')
            try:
                self.preview.emit(pil_to_qimage(result))
            except Exception:
                pass
            self.progress.emit(100)
            self.log.emit(f"Output: {out} ({os.path.getsize(out)/(1024*1024):.1f} MB)")
            self.finished.emit(out)
        except Exception as e:
            self.error.emit(f"{type(e).__name__}: {e}\n{traceback.format_exc()}")


# ═══════════════════════════════════════════════════════════════════════════════
# BENCHMARK WORKER: estimate processing time from N sample frames
# ═══════════════════════════════════════════════════════════════════════════════
class BenchmarkWorker(QThread):
    result = pyqtSignal(dict)   # {fps, eta_sec, eta_str, frames_tested, total_frames, ram_pct}
    status = pyqtSignal(str)
    error = pyqtSignal(str)

    SAMPLE_FRAMES = 10

    def __init__(self, input_path, model_key, max_res, edge_softness=0, mask_shift=0,
                 invert_mask=False, spill_strength=0, spill_color='green',
                 shadow_strength=0, clean_edges=False, bg_color=None, bg_image_path=None, roi=None, mask_edits=None,
                 gpu_device=-1):
        super().__init__()
        self.input_path = input_path; self.model_key = model_key
        self.max_res = max_res; self.edge_softness = edge_softness
        self.mask_shift = mask_shift
        self.invert_mask = invert_mask; self.spill_strength = spill_strength
        self.spill_color = spill_color; self.shadow_strength = shadow_strength; self.clean_edges = clean_edges
        self.bg_color = bg_color; self.bg_image_path = bg_image_path
        self.roi = roi
        self.mask_edits = mask_edits or []
        self.gpu_device = int(gpu_device) if gpu_device is not None else -1

    def run(self):
        tmp_dir = None
        try:
            ffmpeg = find_ffmpeg()
            if not ffmpeg: self.error.emit("FFmpeg not found."); return
            info = get_video_info(self.input_path)
            if not info: self.error.emit("Could not read video."); return

            total = info['total_frames']
            n = min(self.SAMPLE_FRAMES, total)
            w, h = info['width'], info['height']

            self.status.emit(_trf("status.benchmark_extracting", "Benchmark: extracting {count} sample frames...", count=n))
            tmp_dir = tempfile.mkdtemp(prefix='alphacut_bench_')

            bg_image = open_background(self.bg_image_path)

            # Extract N evenly spaced frames
            frames = []
            for i in range(n):
                seek = info['duration'] * (i + 0.5) / n
                fd, tmp = tempfile.mkstemp(suffix='.bmp', dir=tmp_dir); os.close(fd)
                cmd = [ffmpeg, '-ss', f'{seek:.2f}', *input_args(self.input_path), '-frames:v', '1', '-y',
                       *decode_filter_args(info, self.max_res), tmp]
                proc = subprocess.run(cmd, capture_output=True, encoding='utf-8', errors='replace', timeout=_FFMPEG_TIMEOUT,
                                      creationflags=_SUBPROCESS_FLAGS)
                if proc.returncode == 0 and os.path.isfile(tmp):
                    frames.append(tmp)

            if not frames: self.error.emit("No frames extracted."); return

            self.status.emit(_trf("status.benchmark_processing", "Benchmark: running AI + compositing on {count} frames...", count=len(frames)))
            engine = get_engine(self.model_key, log_fn=lambda m: self.status.emit(m),
                                gpu_device=self.gpu_device)

            t0 = time.time()
            for fpath in frames:
                img = Image.open(fpath)
                # Full compositing pipeline to get accurate timing
                mask = engine.predict_mask(img, self.roi)
                if self.edge_softness > 0 or self.mask_shift != 0:
                    mask = engine.refine_mask(mask, self.edge_softness, self.mask_shift, 0)
                if self.mask_edits:
                    mask = AlphaCutEngine.apply_mask_edits(mask, self.mask_edits)
                AlphaCutEngine.render(
                    img, mask, self.shadow_strength, self.invert_mask, self.spill_strength,
                    self.spill_color, self.bg_color, bg_image, clean_edges=self.clean_edges)
            elapsed = time.time() - t0

            fps = len(frames) / max(elapsed, 0.001)
            eta_sec = total / fps
            mem = get_memory_usage()

            self.result.emit({
                'fps': fps, 'eta_sec': eta_sec, 'eta_str': _ftime(eta_sec),
                'frames_tested': len(frames), 'total_frames': total,
                'ram_pct': mem.get('ram_pct', 0),
                'elapsed': elapsed,
            })
        except Exception as e:
            self.error.emit(f"{type(e).__name__}: {e}")
        finally:
            if tmp_dir: shutil.rmtree(tmp_dir, ignore_errors=True)


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL DOWNLOAD WORKER: cancellable download with progress signals
# ═══════════════════════════════════════════════════════════════════════════════
class QuickPreviewWorker(QThread):
    progress = pyqtSignal(int)
    status = pyqtSignal(str)
    log = pyqtSignal(str)
    preview = pyqtSignal(object)
    finished = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, input_path, output_path, model_key, output_format, max_res,
                 edge_softness=0, mask_shift=0, temporal_smooth=0, keep_audio=False,
                 frame_skip=1, invert_mask=False, spill_strength=0, spill_color='green',
                 shadow_strength=0, clean_edges=False, bg_color=None, bg_image_path=None, quality=70,
                 roi=None, mask_edits=None, gpu_device=-1, duration=10, chroma=None):
        super().__init__()
        self.input_path = input_path; self.output_path = output_path
        self.model_key = model_key; self.output_format = output_format
        self.max_res = max_res; self.edge_softness = edge_softness
        self.mask_shift = mask_shift; self.temporal_smooth = temporal_smooth
        self.keep_audio = keep_audio; self.frame_skip = frame_skip
        self.invert_mask = invert_mask; self.spill_strength = spill_strength
        self.spill_color = spill_color; self.shadow_strength = shadow_strength; self.clean_edges = clean_edges
        self.bg_color = bg_color; self.bg_image_path = bg_image_path
        self.quality = quality; self.roi = roi; self.mask_edits = mask_edits or []
        self.gpu_device = int(gpu_device) if gpu_device is not None else -1
        self.duration = duration
        self.chroma = chroma
        self._cancelled = False
        self._worker = None

    def cancel(self):
        self._cancelled = True
        if self._worker:
            self._worker.cancel()

    def run(self):
        try:
            fmt = self.output_format
            if fmt == 'png_seq':
                fmt = 'mp4'
            worker = ProcessingWorker(
                self.input_path, self.output_path, self.model_key, fmt, self.max_res,
                edge_softness=self.edge_softness, mask_shift=self.mask_shift,
                temporal_smooth=self.temporal_smooth, keep_audio=self.keep_audio,
                frame_skip=self.frame_skip, invert_mask=self.invert_mask,
                spill_strength=self.spill_strength, spill_color=self.spill_color,
                shadow_strength=self.shadow_strength, clean_edges=self.clean_edges, bg_color=self.bg_color,
                bg_image_path=self.bg_image_path, quality=self.quality,
                roi=self.roi, mask_edits=self.mask_edits, gpu_device=self.gpu_device, limit_seconds=self.duration, chroma=self.chroma)
            self._worker = worker
            if self._cancelled: return
            worker.progress.connect(self.progress.emit)
            worker.status.connect(self.status.emit)
            worker.log.connect(self.log.emit)
            worker.preview.connect(self.preview.emit)
            worker.error.connect(self.error.emit)
            worker.finished.connect(self.finished.emit)
            worker._process()
        except Exception as e:
            if not self._cancelled:
                self.error.emit(f"{type(e).__name__}: {e}")


class ModelDownloadWorker(QThread):
    progress = pyqtSignal(int, int)   # (downloaded_bytes, total_bytes)
    finished = pyqtSignal(str)        # model_path
    error = pyqtSignal(str)

    def __init__(self, model_key, gpu_device=-1, parent=None):
        super().__init__(parent)
        self.model_key = model_key
        self.gpu_device = int(gpu_device) if gpu_device is not None else -1
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            engine = AlphaCutEngine(self.model_key, log_fn=lambda m: None,
                                     gpu_device=self.gpu_device)
            path = engine._ensure_model(
                progress_fn=lambda dl, tot: self.progress.emit(dl, tot),
                cancel_check=lambda: self._cancelled)
            if not self._cancelled:
                self.finished.emit(path)
        except RuntimeError as e:
            if not self._cancelled:
                self.error.emit(str(e))
        except Exception as e:
            if not self._cancelled:
                self.error.emit(f"{type(e).__name__}: {e}")


def _model_needs_download(model_key):
    """Check if a model needs downloading (not cached locally)."""
    cfg = MODELS.get(model_key)
    if not cfg:
        return False
    path = os.path.join(MODELS_DIR, os.path.basename(cfg['file']))
    return not (os.path.isfile(path) and os.path.getsize(path) > 1_000_000)


# ═══════════════════════════════════════════════════════════════════════════════
# WIDGETS
# ═══════════════════════════════════════════════════════════════════════════════
class DropZone(QLabel):
    file_dropped = pyqtSignal(str)
    files_dropped = pyqtSignal(object)

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True); self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumHeight(60); self._set_style(False)
        self.setText(_tr("drop.hint", "Drop videos, images or a folder here, or click Browse"))
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(_tr("access.drop_zone", "Input drop zone"))
        self.setAccessibleDescription(_tr(
            "access.drop_zone.desc",
            "Drop one or more supported media files here, or use the Browse buttons below."
        ))

    def _set_style(self, active):
        bc = '#6c5ce7' if active else '#1e2230'
        bg = '#0f0a1a' if active else '#0a0c10'
        tc = '#a855f7' if active else '#3d4455'
        self.setStyleSheet(f"QLabel {{ background-color: {bg}; border: 2px dashed {bc}; border-radius: 12px; color: {tc}; font-size: 12px; padding: 10px; }}")

    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile():
                    path = url.toLocalFile()
                    if is_image(path) or is_video(path) or os.path.isdir(path):
                        event.acceptProposedAction(); self._set_style(True); return
        event.ignore()

    def dragLeaveEvent(self, event): self._set_style(False)

    def dropEvent(self, event: QDropEvent):
        self._set_style(False)
        dropped = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        files = batch_files(dropped)
        if len(files) == 1:
            self.file_dropped.emit(next(iter(files)))
        elif files:
            self.files_dropped.emit(files)


def batch_files(paths):
    """Return {file: subfolder for its output} for *paths*, looking inside the folders among them."""
    files = {}
    for path in paths:
        if os.path.isdir(path):
            top = os.path.basename(os.path.abspath(path)) if len(paths) > 1 else ''
            for name in media_files(path):
                files[name] = os.path.normpath(os.path.join(top, os.path.relpath(os.path.dirname(name), path)))
        elif is_image(path) or is_video(path):
            files[path] = '.'
    return files


class SplitPreviewWidget(QWidget):
    edits_changed = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setMinimumSize(320, 160)
        self._original = None; self._processed = None
        self._mask_bw = None; self._mask_gray = None; self._mask_overlay = None
        self._view_mode = 'compare'
        self._split_pos = 0.5; self._dragging = False; self._show_split = False
        self._edit_mode = 'compare'
        self._brush_size = 32
        self._roi = None
        self._roi_anchor = None
        self._drawing_roi = False
        self._drawing_stroke = False
        self._mask_strokes = []
        self.setMouseTracking(True)

    def set_images(self, orig, proc, mask_bw=None, mask_gray=None, mask_overlay=None):
        self._original = orig; self._processed = proc
        self._mask_bw = mask_bw; self._mask_gray = mask_gray; self._mask_overlay = mask_overlay
        self._show_split = orig is not None and proc is not None
        self._split_pos = 0.5; self.update()

    def set_frame(self, qimage):
        self._processed = qimage; self._original = None
        self._mask_bw = None; self._mask_gray = None; self._mask_overlay = None
        self._show_split = False; self.update()

    def set_view_mode(self, mode):
        self._view_mode = mode or 'compare'
        self.update()

    def set_edit_mode(self, mode):
        self._edit_mode = mode
        if mode == 'compare':
            self.setCursor(Qt.CursorShape.SplitHCursor if self._show_split else Qt.CursorShape.ArrowCursor)
        else:
            self.setCursor(Qt.CursorShape.CrossCursor)
        self.update()

    def set_brush_size(self, size):
        self._brush_size = max(1, int(size))
        self.update()

    def undo_last_stroke(self):
        if self._mask_strokes:
            self._mask_strokes.pop()
            self.update()
            self.edits_changed.emit()
            return True
        return False

    def clear_mask_edits(self):
        self._roi = None
        self._mask_strokes.clear()
        self._drawing_roi = False
        self._drawing_stroke = False
        self.update()
        self.edits_changed.emit()

    def get_roi(self):
        return dict(self._roi) if self._roi else None

    def get_mask_edits(self):
        return [{'mode': s['mode'], 'size': s['size'], 'points': list(s['points'])}
                for s in self._mask_strokes if s.get('points')]

    def edit_summary(self):
        parts = []
        if self._roi:
            parts.append(_tr("mask_tool.roi", "ROI"))
        if self._mask_strokes:
            parts.append(_trf("mask_edits.strokes", "{count} stroke(s)", count=len(self._mask_strokes)))
        return " + ".join(parts) if parts else _tr("mask_edits.none", "No mask edits")

    def paintEvent(self, event):
        p = QPainter(self); p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor(10, 12, 16))
        image = self._image_for_view_mode()
        if self._view_mode == 'compare' and self._show_split and self._original and self._processed: self._paint_split(p)
        elif image: self._paint_single(p, image)
        else:
            p.setPen(QColor(61, 68, 85))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, _tr("preview.empty", "Preview appears here"))
        if self._processed and self._view_mode in ('compare', 'original', 'result'):
            self._paint_edit_overlay(p)
        p.end()

    def _image_for_view_mode(self):
        if self._view_mode == 'original':
            return self._original or self._processed
        if self._view_mode == 'mask_bw':
            return self._mask_bw or self._processed
        if self._view_mode == 'mask_gray':
            return self._mask_gray or self._processed
        if self._view_mode == 'mask_overlay':
            return self._mask_overlay or self._processed
        return self._processed

    def _image_rect_for(self, iw, ih):
        w, h = self.width(), self.height()
        if iw <= 0 or ih <= 0:
            return (0, 0, w, h, 1.0)
        scale = min(w / iw, h / ih)
        dw, dh = int(iw * scale), int(ih * scale)
        return ((w - dw) // 2, (h - dh) // 2, dw, dh, scale)

    def _current_image_size(self):
        qi = self._processed if self._processed is not None else self._original
        if qi is None:
            return (0, 0)
        return (qi.width(), qi.height())

    def _display_rect(self):
        iw, ih = self._current_image_size()
        return self._image_rect_for(iw, ih)

    def _paint_split(self, p):
        iw, ih = self._processed.width(), self._processed.height()
        if iw == 0 or ih == 0: return
        ox, oy, dw, dh, _ = self._image_rect_for(iw, ih)
        checker = self._checkerboard(dw, dh); p.drawImage(ox, oy, checker)
        sx = ox + int(dw * self._split_pos)
        orig_s = self._original.scaled(dw, dh, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        p.setClipRect(ox, oy, sx - ox, dh); p.drawImage(ox, oy, orig_s)
        proc_s = self._processed.scaled(dw, dh, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        p.setClipRect(sx, oy, ox + dw - sx, dh); p.drawImage(ox, oy, proc_s); p.setClipping(False)
        pen = QPen(QColor(108, 92, 231), 2); p.setPen(pen); p.drawLine(sx, oy, sx, oy + dh)
        hy = oy + dh // 2; p.setBrush(QColor(108, 92, 231)); p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(sx - 10, hy - 10, 20, 20)
        p.setPen(QPen(QColor(255, 255, 255), 2))
        p.drawLine(sx-5, hy, sx-2, hy-3); p.drawLine(sx-5, hy, sx-2, hy+3)
        p.drawLine(sx+5, hy, sx+2, hy-3); p.drawLine(sx+5, hy, sx+2, hy+3)
        p.setPen(QColor(200, 200, 220, 180)); f = p.font(); f.setPointSize(9); f.setBold(True); p.setFont(f)
        p.drawText(ox + 8, oy + 18, _tr("preview.original", "ORIGINAL"))
        p.drawText(ox + dw - 75, oy + 18, _tr("preview.result", "RESULT"))

    def _paint_single(self, p, qi):
        w, h = self.width(), self.height()
        iw, ih = qi.width(), qi.height()
        if iw == 0 or ih == 0: return
        ox, oy, dw, dh, _ = self._image_rect_for(iw, ih)
        p.drawImage(ox, oy, self._checkerboard(dw, dh))
        p.drawImage(ox, oy, qi.scaled(dw, dh, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def _paint_edit_overlay(self, p):
        iw, ih = self._current_image_size()
        if iw <= 0 or ih <= 0:
            return
        ox, oy, dw, dh, scale = self._display_rect()
        if self._roi:
            x = ox + int(self._roi['x'] * dw)
            y = oy + int(self._roi['y'] * dh)
            rw = int(self._roi['w'] * dw)
            rh = int(self._roi['h'] * dh)
            p.setPen(QPen(QColor(245, 158, 11), 2, Qt.PenStyle.DashLine))
            p.setBrush(QColor(245, 158, 11, 32))
            p.drawRect(x, y, rw, rh)
        for stroke in self._mask_strokes:
            pts = stroke.get('points') or []
            if not pts:
                continue
            color = QColor(34, 197, 94, 190) if stroke.get('mode') == 'fg' else QColor(239, 68, 68, 190)
            width = max(2, int(stroke.get('size', 24) * scale))
            p.setPen(QPen(color, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            mapped = [(ox + int(x * dw), oy + int(y * dh)) for x, y in pts]
            if len(mapped) == 1:
                x, y = mapped[0]
                r = max(2, width // 2)
                p.setBrush(color)
                p.setPen(Qt.PenStyle.NoPen)
                p.drawEllipse(x - r, y - r, r * 2, r * 2)
            else:
                for a, b in zip(mapped, mapped[1:]):
                    p.drawLine(a[0], a[1], b[0], b[1])

    def _map_to_norm(self, pos):
        ox, oy, dw, dh, _ = self._display_rect()
        x = float(pos.x()); y = float(pos.y())
        if x < ox or y < oy or x > ox + dw or y > oy + dh:
            return None
        return ((x - ox) / max(dw, 1), (y - oy) / max(dh, 1))

    @staticmethod
    def _roi_from_points(a, b):
        x1, y1 = a; x2, y2 = b
        x = max(0.0, min(x1, x2)); y = max(0.0, min(y1, y2))
        w = min(1.0, max(x1, x2)) - x; h = min(1.0, max(y1, y2)) - y
        if w < 0.01 or h < 0.01:
            return None
        return {'x': x, 'y': y, 'w': w, 'h': h}

    def mousePressEvent(self, e):
        if e.button() != Qt.MouseButton.LeftButton:
            return
        if self._edit_mode == 'compare':
            if self._show_split:
                self._dragging = True; self._update_split(e.position().x())
            return
        if self._processed is None and self._original is None:
            return
        pt = self._map_to_norm(e.position())
        if pt is None:
            return
        if self._edit_mode == 'roi':
            self._roi_anchor = pt
            self._roi = {'x': pt[0], 'y': pt[1], 'w': 0.0, 'h': 0.0}
            self._drawing_roi = True
            self.update()
        elif self._edit_mode in ('fg', 'bg'):
            self._mask_strokes.append({'mode': self._edit_mode, 'size': self._brush_size, 'points': [pt]})
            self._drawing_stroke = True
            self.update()

    def mouseMoveEvent(self, e):
        if self._edit_mode == 'compare':
            if self._show_split: self.setCursor(Qt.CursorShape.SplitHCursor)
            if self._dragging: self._update_split(e.position().x())
            return
        self.setCursor(Qt.CursorShape.CrossCursor)
        pt = self._map_to_norm(e.position())
        if pt is None:
            return
        if self._drawing_roi and self._roi_anchor:
            self._roi = self._roi_from_points(self._roi_anchor, pt)
            self.update()
        elif self._drawing_stroke and self._mask_strokes:
            self._mask_strokes[-1]['points'].append(pt)
            self.update()

    def mouseReleaseEvent(self, e):
        if self._edit_mode == 'compare':
            self._dragging = False
            return
        changed = self._drawing_roi or self._drawing_stroke
        self._drawing_roi = False
        self._drawing_stroke = False
        self._roi_anchor = None
        if changed:
            self.update()
            self.edits_changed.emit()

    def _update_split(self, mx):
        w = self.width(); iw = self._processed.width() if self._processed else w
        ih = self._processed.height() if self._processed else self.height()
        scale = min(w/iw, self.height()/ih); dw = int(iw*scale); ox = (w-dw)//2
        self._split_pos = max(0.02, min(0.98, (mx - ox) / max(dw, 1))); self.update()

    @staticmethod
    def _checkerboard(w, h, cell=12):
        img = QImage(w, h, QImage.Format.Format_RGB32); p = QPainter(img)
        c1, c2 = QColor(45,45,55), QColor(30,30,40)
        for y in range(0, h, cell):
            for x in range(0, w, cell):
                p.fillRect(x, y, cell, cell, c1 if (x//cell+y//cell)%2==0 else c2)
        p.end(); return img


class ToastWidget(QLabel):
    def __init__(self, parent):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter); self.setFixedHeight(36)
        self.setStyleSheet("QLabel { background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #6c5ce7, stop:1 #a855f7); color: #fff; font-weight: 700; font-size: 12px; border-radius: 18px; padding: 0 20px; }")
        self._effect = QGraphicsOpacityEffect(self); self.setGraphicsEffect(self._effect)
        self._effect.setOpacity(0); self.hide()
        self._timer = QTimer(self); self._timer.setSingleShot(True); self._timer.timeout.connect(self._fade_out)

    def show_toast(self, text, duration=3000):
        self.setText(text); self.adjustSize()
        if self.parent():
            pw = self.parent().width()
            self.setFixedWidth(min(self.sizeHint().width() + 40, pw - 40))
            self.move((pw - self.width()) // 2, 20)
        self.show(); self.raise_()
        anim = QPropertyAnimation(self._effect, b"opacity", self)
        anim.setDuration(200); anim.setStartValue(0.0); anim.setEndValue(1.0); anim.start()
        self._fade_in_anim = anim; self._timer.start(duration)

    def _fade_out(self):
        anim = QPropertyAnimation(self._effect, b"opacity", self)
        anim.setDuration(500); anim.setStartValue(1.0); anim.setEndValue(0.0)
        anim.finished.connect(self.hide); anim.start(); self._fade_out_anim = anim


class StatusLabel(QLabel):
    """Status text that keeps a visible non-color cue in sync."""
    _STYLES = {
        "READY": "background: #151f18; color: #bbf7d0; border: 1px solid #166534;",
        "RUNNING": "background: #161b2f; color: #c7d2fe; border: 1px solid #4338ca;",
        "DONE": "background: #11231c; color: #a7f3d0; border: 1px solid #047857;",
        "WARN": "background: #2a1d0a; color: #fde68a; border: 1px solid #92400e;",
        "ERROR": "background: #2b1117; color: #fecaca; border: 1px solid #991b1b;",
        "CANCELLED": "background: #211a2e; color: #ddd6fe; border: 1px solid #6d28d9;",
        "INFO": "background: #151922; color: #c8ccd4; border: 1px solid #2a2e40;",
    }

    def __init__(self, text=""):
        super().__init__("")
        self._cue_label = None
        self.setWordWrap(True)
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.setAccessibleName(_tr("access.status", "Processing status"))
        self.setText(text)

    def bind_cue_label(self, cue_label):
        self._cue_label = cue_label
        self._cue_label.setObjectName("statusCue")
        self._cue_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._cue_label.setAccessibleName(_tr("access.status_cue", "Status cue"))
        self._sync_cue(self.text())

    def setText(self, text):
        value = str(text or "")
        super().setText(value)
        self.setToolTip(value)
        self.setAccessibleDescription(value)
        self._sync_cue(value)

    @classmethod
    def _classify(cls, text):
        lower = str(text or "").lower()
        if any(word in lower for word in ("error", "failed", "not found", "could not", "cannot", "required")):
            return "ERROR"
        if "cancel" in lower:
            return "CANCELLED"
        if any(word in lower for word in ("warning", "high memory", "low disk")):
            return "WARN"
        if any(word in lower for word in ("complete", "done", "ready:", "preview ready", "up to date")):
            return "DONE"
        if lower.strip() == "ready" or lower.startswith("ready "):
            return "READY"
        if any(word in lower for word in (
            "analyzing", "extracting", "loading", "removing", "encoding",
            "processing", "rendering", "benchmark", "starting", "checking",
            "downloading", "saving", "building", "splitting"
        )):
            return "RUNNING"
        return "INFO"

    def _sync_cue(self, text):
        if not self._cue_label:
            return
        cue = self._classify(text)
        self._cue_label.setText(cue)
        self._cue_label.setStyleSheet(f"QLabel#statusCue {{ {self._STYLES.get(cue, self._STYLES['INFO'])} }}")
        self._cue_label.setAccessibleDescription(f"{cue}: {text}")


class JobTable(QTableWidget):
    """Batch job queue table with thumbnail previews."""
    # Column indices
    COL_THUMB    = 0
    COL_FILE     = 1
    COL_SETTINGS = 2
    COL_STATUS   = 3
    COL_PROGRESS = 4
    COL_OUTPUT   = 5

    def __init__(self):
        super().__init__(0, 6)
        self.setHorizontalHeaderLabels([
            "",
            _tr("table.file", "File"),
            _tr("table.settings", "Settings"),
            _tr("table.status", "Status"),
            _tr("table.progress", "Progress"),
            _tr("table.output", "Output"),
        ])
        self.horizontalHeader().setSectionResizeMode(self.COL_THUMB,    QHeaderView.ResizeMode.Fixed)
        self.horizontalHeader().setSectionResizeMode(self.COL_FILE,     QHeaderView.ResizeMode.Stretch)
        self.horizontalHeader().setSectionResizeMode(self.COL_SETTINGS, QHeaderView.ResizeMode.ResizeToContents)
        self.horizontalHeader().setSectionResizeMode(self.COL_STATUS,   QHeaderView.ResizeMode.ResizeToContents)
        self.horizontalHeader().setSectionResizeMode(self.COL_PROGRESS, QHeaderView.ResizeMode.ResizeToContents)
        self.horizontalHeader().setSectionResizeMode(self.COL_OUTPUT,   QHeaderView.ResizeMode.Stretch)
        self.horizontalHeader().resizeSection(self.COL_THUMB, 88)
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setDefaultSectionSize(52)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setMaximumHeight(260)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)

    def add_job(self, filename, settings=""):
        row = self.rowCount(); self.insertRow(row)
        # Placeholder thumbnail cell
        thumb_lbl = QLabel(); thumb_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        thumb_lbl.setStyleSheet("background: transparent;")
        self.setCellWidget(row, self.COL_THUMB, thumb_lbl)
        self.setItem(row, self.COL_FILE,     QTableWidgetItem(filename))
        self.setItem(row, self.COL_SETTINGS, QTableWidgetItem(settings))
        self.setItem(row, self.COL_STATUS,   QTableWidgetItem(_tr("status.queued", "Queued")))
        self.setItem(row, self.COL_PROGRESS, QTableWidgetItem("0%"))
        self.setItem(row, self.COL_OUTPUT,   QTableWidgetItem("--"))
        return row

    def set_thumbnail(self, row, pixmap):
        """Attach a scaled thumbnail to the thumb column of *row*."""
        lbl = self.cellWidget(row, self.COL_THUMB)
        if lbl is None:
            lbl = QLabel(); lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setStyleSheet("background: transparent;")
            self.setCellWidget(row, self.COL_THUMB, lbl)
        scaled = pixmap.scaledToHeight(48, Qt.TransformationMode.SmoothTransformation)
        lbl.setPixmap(scaled)

    def update_status(self, row, status):
        item = self.item(row, self.COL_STATUS)
        if item: item.setText(status)

    def update_error(self, row, message):
        item = self.item(row, self.COL_STATUS)
        if item:
            summary = _batch_error_summary(message)
            item.setText(_trf("status.error_detail", "Error: {message}", message=summary))
            item.setToolTip(str(message or "Unknown error"))

    def update_settings(self, row, settings):
        item = self.item(row, self.COL_SETTINGS)
        if item: item.setText(settings)

    def update_progress(self, row, pct):
        item = self.item(row, self.COL_PROGRESS)
        if item: item.setText(f"{pct}%")

    def update_output(self, row, path):
        item = self.item(row, self.COL_OUTPUT)
        if item: item.setText(os.path.basename(path))

    def clear_all(self):
        self.setRowCount(0)


class DragOutButton(QPushButton):
    """Button that initiates a file drag when the user drags from it."""
    def __init__(self, text, parent=None):
        super().__init__(text, parent)
        self._file_path = None
        self._drag_start = None

    def set_file(self, path):
        self._file_path = path
        self.setToolTip(f"Drag to NLE: {os.path.basename(path)}" if path else "")

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self._drag_start = e.position().toPoint()
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if (self._drag_start is not None and self._file_path
                and os.path.isfile(self._file_path)
                and (e.position().toPoint() - self._drag_start).manhattanLength() > 10):
            drag = QDrag(self)
            mime = QMimeData()
            mime.setUrls([QUrl.fromLocalFile(self._file_path)])
            drag.setMimeData(mime)
            drag.exec(Qt.DropAction.CopyAction)
            self._drag_start = None
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        self._drag_start = None
        super().mouseReleaseEvent(e)


class ThumbnailGrid(QScrollArea):
    """Visual grid of batch file thumbnails for quick preview scanning."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setMaximumHeight(140)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setStyleSheet("QScrollArea { background: #0a0c10; border: 1px solid #1a1d28; border-radius: 8px; }")
        self._container = QWidget()
        self._layout = QGridLayout(self._container)
        self._layout.setContentsMargins(6, 6, 6, 6)
        self._layout.setSpacing(6)
        self.setWidget(self._container)
        self._cells = []
        self._cols = 6

    def set_files(self, filenames):
        for w in self._cells:
            self._layout.removeWidget(w)
            w.deleteLater()
        self._cells.clear()
        for i, name in enumerate(filenames):
            cell = QWidget()
            cell_lay = QVBoxLayout(cell)
            cell_lay.setContentsMargins(2, 2, 2, 2)
            cell_lay.setSpacing(2)
            thumb = QLabel()
            thumb.setFixedSize(80, 60)
            thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
            thumb.setStyleSheet("background: #13161d; border-radius: 4px;")
            thumb.setObjectName(f"thumb_{i}")
            cell_lay.addWidget(thumb)
            lbl = QLabel(os.path.basename(name))
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setStyleSheet("color: #6e7a94; font-size: 9px;")
            lbl.setMaximumWidth(86)
            lbl.setWordWrap(False)
            cell_lay.addWidget(lbl)
            row, col = divmod(i, self._cols)
            self._layout.addWidget(cell, row, col)
            self._cells.append(cell)

    def set_thumbnail(self, index, pixmap):
        if index < len(self._cells):
            cell = self._cells[index]
            thumb = cell.findChild(QLabel, f"thumb_{index}")
            if thumb:
                scaled = pixmap.scaled(76, 56, Qt.AspectRatioMode.KeepAspectRatio,
                                       Qt.TransformationMode.SmoothTransformation)
                thumb.setPixmap(scaled)

    def clear_all(self):
        for w in self._cells:
            self._layout.removeWidget(w)
            w.deleteLater()
        self._cells.clear()


class NoScrollFilter(QObject):
    """Eats scroll-wheel events on combo boxes, sliders, and spin boxes
    so the left panel scrolls instead of accidentally changing values."""
    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Wheel:
            if not obj.hasFocus():
                event.ignore()
                return True  # block the event from reaching the widget
        return super().eventFilter(obj, event)


def make_slider(label_text, min_val, max_val, default, suffix=""):
    w = QWidget(); lay = QHBoxLayout(w); lay.setContentsMargins(0,0,0,0); lay.setSpacing(6)
    lbl = QLabel(label_text); lbl.setMinimumWidth(88); lbl.setWordWrap(True); lay.addWidget(lbl)
    slider = QSlider(Qt.Orientation.Horizontal); slider.setRange(min_val, max_val); slider.setValue(default)
    lay.addWidget(slider, stretch=1)
    val_lbl = QLabel(f"{default}{suffix}"); val_lbl.setObjectName("sliderVal")
    val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    lay.addWidget(val_lbl)
    slider.valueChanged.connect(lambda v: val_lbl.setText(f"{v}{suffix}"))
    return w, slider, val_lbl


# ═══════════════════════════════════════════════════════════════════════════════
# UPDATE CHECKER
# ═══════════════════════════════════════════════════════════════════════════════
class EncoderTrialWorker(QThread):
    """Asks FFmpeg for its version and tries the hardware encoders. It can take seconds, so the window doesn't wait."""
    flawed = pyqtSignal(str)
    found = pyqtSignal(dict)

    def run(self):
        ffmpeg = find_ffmpeg()
        release = flawed_ffmpeg(ffmpeg_version(ffmpeg)) if ffmpeg else ''
        if release:
            self.flawed.emit(release)
        self.found.emit(available_output_formats())


class UpdateChecker(QThread):
    result = pyqtSignal(dict)   # {available, tag, url, current, body}
    error = pyqtSignal(str)

    def run(self):
        try:
            req = urllib.request.Request(GITHUB_RELEASES_URL,
                headers={'User-Agent': f'AlphaCut/{__version__}', 'Accept': 'application/json'})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode())
            tag = data.get('tag_name', '').lstrip('vV')
            url = data.get('html_url', '')
            body = data.get('body', '')[:500]
            # Simple version compare
            def ver_tuple(v):
                try: return tuple(int(x) for x in v.split('.'))
                except Exception: return (0,)
            available = ver_tuple(tag) > ver_tuple(__version__)
            self.result.emit({'available': available, 'tag': tag, 'url': url,
                              'current': __version__, 'body': body})
        except Exception as e:
            self.error.emit(str(e))


# ═══════════════════════════════════════════════════════════════════════════════
# ABOUT DIALOG
# ═══════════════════════════════════════════════════════════════════════════════
class AboutDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(_trf("dialog.about.title", "About {app}", app=APP_NAME))
        self.setFixedSize(560, 520)
        lay = QVBoxLayout(self); lay.setSpacing(12)

        # Header
        hdr = QLabel(f"<h2>{APP_NAME}</h2>"); hdr.setAlignment(Qt.AlignmentFlag.AlignCenter); lay.addWidget(hdr)
        ver = QLabel(_trf("about.version", "Version {version}", version=APP_VERSION)); ver.setObjectName("subtitle")
        ver.setAlignment(Qt.AlignmentFlag.AlignCenter); lay.addWidget(ver)

        # Description
        desc = QLabel(_tr("about.description", "Local image and video background removal.\nONNX inference with mask editing and compositing."))
        desc.setAlignment(Qt.AlignmentFlag.AlignCenter); desc.setWordWrap(True); lay.addWidget(desc)

        # System info
        runtime_info = _format_runtime_diagnostics(include_notes=True)
        info_text = (f"Python {sys.version.split()[0]}\n"
                     f"{runtime_info}\n"
                     f"{_tr('about.platform', 'Platform')}: {sys.platform}\n"
                     f"{_tr('about.models', 'Models')}: {MODELS_DIR}")
        info = QLabel(info_text); info.setObjectName("subtitle"); info.setWordWrap(True)
        info.setAlignment(Qt.AlignmentFlag.AlignLeft); lay.addWidget(info)

        # Links
        links_row = QHBoxLayout()
        btn_github = QPushButton(_tr("btn.github", "GitHub")); btn_github.setObjectName("secondary")
        btn_github.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(f"https://github.com/{GITHUB_REPO}")))
        links_row.addWidget(btn_github)
        btn_issues = QPushButton(_tr("btn.report_bug", "Report Bug")); btn_issues.setObjectName("secondary")
        btn_issues.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(f"https://github.com/{GITHUB_REPO}/issues")))
        links_row.addWidget(btn_issues)
        lay.addLayout(links_row)

        # Credits
        credits = QLabel('AlphaCut source: MIT. PyQt6: GPLv3. Qt: LGPLv3.\n'
                         f'<a href="https://github.com/{GITHUB_REPO}/blob/main/docs/distribution/NOTICE.txt">'
                         'Licenses and corresponding source</a>')
        credits.setOpenExternalLinks(True)
        credits.setObjectName("subtitle"); credits.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(credits)
        lay.addStretch()

        btn_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok)
        btn_box.accepted.connect(self.accept); lay.addWidget(btn_box)


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL MANAGER DIALOG
# ═══════════════════════════════════════════════════════════════════════════════
class ModelManagerDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(_tr("dialog.model_manager.title", "Model Manager"))
        self.setMinimumSize(560, 420)
        lay = QVBoxLayout(self); lay.setSpacing(10)

        hdr = QLabel(f"<h3>{_tr('model_manager.heading', 'AI Models')}</h3>"); lay.addWidget(hdr)
        desc = QLabel(_tr("model_manager.description", "Manage downloaded ONNX models. Models are cached locally after first use."))
        desc.setWordWrap(True); desc.setObjectName("subtitle"); lay.addWidget(desc)

        # Model table
        self.table = QTableWidget(len(MODELS), 5); lay.addWidget(self.table)
        self.table.setHorizontalHeaderLabels([
            _tr("table.model", "Model"),
            _tr("table.input", "Input"),
            _tr("table.status", "Status"),
            _tr("table.size", "Size"),
            "",
        ])
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)

        for i, (name, cfg) in enumerate(MODELS.items()):
            short = name.split('(')[0].strip()
            self.table.setItem(i, 0, QTableWidgetItem(short))
            self.table.setItem(i, 1, QTableWidgetItem(f"{cfg['size'][0]}px"))

            model_path = os.path.join(MODELS_DIR, os.path.basename(cfg['file']))
            if os.path.isfile(model_path):
                size_mb = os.path.getsize(model_path) / (1024 * 1024)
                sidecar = model_path + '.sha256'
                verified = False
                if os.path.isfile(sidecar):
                    try:
                        with open(sidecar, 'r') as f:
                            verified = f.read().strip().lower() == cfg.get('sha256', '').lower()
                    except OSError:
                        verified = False
                status = _tr("status.model_verified", "Verified") if verified else _tr("status.needs_verification", "Needs verification")
                self.table.setItem(i, 2, QTableWidgetItem(status))
                self.table.setItem(i, 3, QTableWidgetItem(f"{size_mb:.1f} MB"))
                btn = QPushButton(_tr("btn.delete", "Delete")); btn.setObjectName("danger")
                btn.setFixedWidth(70)
                btn.clicked.connect(lambda _, r=i, f=os.path.basename(cfg['file']): self._delete_model(r, f))
                self.table.setCellWidget(i, 4, btn)
            else:
                self.table.setItem(i, 2, QTableWidgetItem(_tr("status.not_downloaded_hash_pinned", "Not downloaded - hash pinned")))
                self.table.setItem(i, 3, QTableWidgetItem("--"))
                self.table.setItem(i, 4, QTableWidgetItem(""))

        self.table.resizeColumnsToContents()

        # Total size
        total_mb = 0
        if os.path.isdir(MODELS_DIR):
            for f in os.listdir(MODELS_DIR):
                fp = os.path.join(MODELS_DIR, f)
                if os.path.isfile(fp): total_mb += os.path.getsize(fp) / (1024 * 1024)
        self.lbl_total = QLabel(_trf("model_manager.total_cached", "Total cached: {mb:.1f} MB", mb=total_mb))
        self.lbl_total.setObjectName("subtitle"); lay.addWidget(self.lbl_total)

        # Buttons
        btn_row = QHBoxLayout()
        btn_clear = QPushButton(_tr("btn.delete_all_models", "Delete All Models")); btn_clear.setObjectName("danger")
        btn_clear.clicked.connect(self._clear_all); btn_row.addWidget(btn_clear)
        btn_row.addStretch()
        btn_close = QPushButton(_tr("btn.close", "Close")); btn_close.clicked.connect(self.accept)
        btn_row.addWidget(btn_close); lay.addLayout(btn_row)

    def _delete_model(self, row, filename):
        filename = os.path.basename(filename)
        path = os.path.join(MODELS_DIR, filename)
        try:
            if os.path.isfile(path): os.remove(path)
            sidecar = path + '.sha256'
            if os.path.isfile(sidecar): os.remove(sidecar)
            self.table.setItem(row, 2, QTableWidgetItem(_tr("status.not_downloaded_hash_pinned", "Not downloaded - hash pinned")))
            self.table.setItem(row, 3, QTableWidgetItem("--"))
            self.table.removeCellWidget(row, 4)
            self.table.setItem(row, 4, QTableWidgetItem(""))
            # Clear engine cache if this model was loaded
            if _engine_cache.get('engine') and hasattr(_engine_cache['engine'], 'config'):
                if _engine_cache['engine'].config.get('file') == filename:
                    _engine_cache['key'] = None; _engine_cache['engine'] = None
            self._update_total()
        except Exception as e:
            print(f"Delete error: {e}")

    def _clear_all(self):
        if os.path.isdir(MODELS_DIR):
            for f in os.listdir(MODELS_DIR):
                try: os.remove(os.path.join(MODELS_DIR, f))
                except Exception: pass
        _engine_cache['key'] = None; _engine_cache['engine'] = None
        for i in range(self.table.rowCount()):
            self.table.setItem(i, 2, QTableWidgetItem(_tr("status.not_downloaded_hash_pinned", "Not downloaded - hash pinned")))
            self.table.setItem(i, 3, QTableWidgetItem("--"))
            self.table.removeCellWidget(i, 4)
            self.table.setItem(i, 4, QTableWidgetItem(""))
        self._update_total()

    def _update_total(self):
        total_mb = 0
        if os.path.isdir(MODELS_DIR):
            for f in os.listdir(MODELS_DIR):
                fp = os.path.join(MODELS_DIR, f)
                if os.path.isfile(fp): total_mb += os.path.getsize(fp) / (1024 * 1024)
        self.lbl_total.setText(_trf("model_manager.total_cached", "Total cached: {mb:.1f} MB", mb=total_mb))


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN WINDOW
# ═══════════════════════════════════════════════════════════════════════════════
class AlphaCutWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} v{APP_VERSION}")
        self.setMinimumSize(900, 650); self.resize(1180, 860)
        self.setWindowIcon(get_app_icon())
        self._worker = None; self._batch_worker = None; self._preview_worker = None; self._quick_preview_worker = None; self._model_dl_worker = None
        self._benchmark_worker = None
        self._input_path = None; self._video_info = None; self._is_image = False
        self._last_output = None; self._batch_jobs = []; self._batch_job_settings = {}
        self._bg_custom_color = None; self._bg_image_path = None
        self._update_checker = None
        self._chroma_result = None; self._chroma_detect_worker = None
        self._thumbnail_loader = None
        self._build_menu_bar(); self._build_ui(); self._setup_tray()
        self._wanted_format = None
        self._check_ffmpeg(); self._load_settings()
        self._encoder_trial = EncoderTrialWorker()
        self._encoder_trial.flawed.connect(self._show_ffmpeg_notice)
        self._encoder_trial.found.connect(self._add_formats)
        self._encoder_trial.start()
        # The app's only automatic network request
        if self.act_auto_update.isChecked():
            self._check_updates_silent()

    def _build_menu_bar(self):
        mb = self.menuBar()
        # File menu
        file_menu = mb.addMenu(_tr("menu.file", "File"))
        act_browse = QAction(_tr("menu.open_video", "Open..."), self)
        act_browse.setShortcut(QKeySequence.StandardKey.Open)
        act_browse.triggered.connect(self._browse); file_menu.addAction(act_browse)
        act_batch = QAction(_tr("menu.open_batch", "Open Batch..."), self)
        act_batch.setShortcut(QKeySequence("Ctrl+Shift+O"))
        act_batch.triggered.connect(self._browse_batch); file_menu.addAction(act_batch)
        act_folder = QAction(_tr("menu.open_folder", "Open Folder..."), self)
        act_folder.triggered.connect(self._browse_folder); file_menu.addAction(act_folder)
        act_sequence = QAction(_tr("menu.open_sequence", "Open Image Sequence..."), self)
        act_sequence.triggered.connect(self._browse_sequence); file_menu.addAction(act_sequence)
        file_menu.addSeparator()
        act_quit = QAction(_tr("menu.quit", "Quit"), self)
        act_quit.setShortcut(QKeySequence.StandardKey.Quit)
        act_quit.triggered.connect(self.close); file_menu.addAction(act_quit)
        # Tools menu
        tools_menu = mb.addMenu(_tr("menu.tools", "Tools"))
        act_models = QAction(_tr("menu.model_manager", "Model Manager..."), self)
        act_models.triggered.connect(self._show_model_manager); tools_menu.addAction(act_models)
        act_presets_dir = QAction(_tr("menu.open_settings", "Open Settings Folder"), self)
        act_presets_dir.triggered.connect(lambda: reveal_in_explorer(APP_DIR))
        tools_menu.addAction(act_presets_dir)
        # Help menu
        help_menu = mb.addMenu(_tr("menu.help", "Help"))
        act_update = QAction(_tr("menu.check_updates", "Check for Updates..."), self)
        act_update.triggered.connect(self._check_updates_manual); help_menu.addAction(act_update)
        self.act_auto_update = QAction(_tr("menu.auto_update", "Check for Updates at Startup"), self, checkable=True, checked=True)
        self.act_auto_update.triggered.connect(lambda: self._save_settings()); help_menu.addAction(self.act_auto_update)
        help_menu.addSeparator()
        act_github = QAction(_tr("menu.github", "GitHub Repository"), self)
        act_github.triggered.connect(lambda: QDesktopServices.openUrl(QUrl(f"https://github.com/{GITHUB_REPO}")))
        help_menu.addAction(act_github)
        act_about = QAction(_tr("menu.about", "About AlphaCut..."), self)
        act_about.triggered.connect(self._show_about); help_menu.addAction(act_about)

    def _setup_tray(self):
        self._tray = None
        if QSystemTrayIcon.isSystemTrayAvailable():
            self._tray = QSystemTrayIcon(get_app_icon(), self)
            menu = QMenu()
            show = QAction(_tr("menu.show", "Show"), self); show.triggered.connect(self._tray_show); menu.addAction(show)
            quit_a = QAction("Quit", self); quit_a.triggered.connect(self.close); menu.addAction(quit_a)
            self._tray.setContextMenu(menu)
            self._tray.activated.connect(lambda r: self._tray_show() if r == QSystemTrayIcon.ActivationReason.DoubleClick else None)

    def _tray_show(self): self.showNormal(); self.activateWindow()

    def _build_ui(self):
        central = QWidget(); self.setCentralWidget(central)
        root = QHBoxLayout(central); root.setContentsMargins(10,10,10,10); root.setSpacing(12)

        # ── LEFT PANEL ──
        left = QWidget(); left.setMinimumWidth(340); left.setMaximumWidth(420)
        ll = QVBoxLayout(left); ll.setContentsMargins(0,0,0,0); ll.setSpacing(4)

        self.ffmpeg_notice = QWidget(); nl = QHBoxLayout(self.ffmpeg_notice); nl.setContentsMargins(0,0,0,4)
        self.lbl_ffmpeg = QLabel(); self.lbl_ffmpeg.setWordWrap(True); self.lbl_ffmpeg.setOpenExternalLinks(True)
        self.lbl_ffmpeg.setStyleSheet("color: #fde68a;"); nl.addWidget(self.lbl_ffmpeg, 1)
        btn_notice = QPushButton(_tr("btn.dismiss", "Dismiss")); btn_notice.setObjectName("secondary")
        btn_notice.clicked.connect(self._dismiss_ffmpeg_notice); nl.addWidget(btn_notice)
        self.ffmpeg_notice.setVisible(False); ll.addWidget(self.ffmpeg_notice)

        # Input
        grp_in = QGroupBox(_tr("group.input", "INPUT")); gl = QVBoxLayout(grp_in); gl.setSpacing(4)
        gl.setContentsMargins(10, 16, 10, 8)
        self.drop_zone = DropZone()
        self.drop_zone.file_dropped.connect(self._load_video)
        self.drop_zone.files_dropped.connect(self._load_batch)
        gl.addWidget(self.drop_zone)

        btn_row = QHBoxLayout(); btn_row.setSpacing(4)
        self.btn_browse = QPushButton(_tr("btn.browse", "Browse")); self.btn_browse.setObjectName("secondary"); self.btn_browse.clicked.connect(self._browse)
        self.btn_browse.setAccessibleName(_tr("access.browse", "Browse for input file"))
        btn_row.addWidget(self.btn_browse)
        self.btn_batch = QPushButton(_tr("btn.browse_batch", "Browse Batch")); self.btn_batch.setObjectName("secondary"); self.btn_batch.clicked.connect(self._browse_batch)
        self.btn_batch.setAccessibleName(_tr("access.browse_batch", "Browse for batch input files"))
        btn_row.addWidget(self.btn_batch)
        self.btn_recent = QPushButton(_tr("btn.recent", "Recent")); self.btn_recent.setObjectName("secondary")
        self.btn_recent.setAccessibleName(_tr("access.recent", "Open recent files menu"))
        self.btn_recent.clicked.connect(self._show_recent); btn_row.addWidget(self.btn_recent)
        gl.addLayout(btn_row)

        self.info_w = QWidget(); ig = QGridLayout(self.info_w); ig.setContentsMargins(0,2,0,0); ig.setSpacing(4)
        self.s_res = self._stat("--", _tr("stat.resolution", "Resolution")); self.s_fps = self._stat("--", _tr("stat.fps", "FPS"))
        self.s_dur = self._stat("--", _tr("stat.duration", "Duration")); self.s_frm = self._stat("--", _tr("stat.frames", "Frames"))
        ig.addWidget(self.s_res, 0, 0); ig.addWidget(self.s_fps, 0, 1)
        ig.addWidget(self.s_dur, 1, 0); ig.addWidget(self.s_frm, 1, 1)
        self.info_w.setVisible(False); gl.addWidget(self.info_w); ll.addWidget(grp_in)

        # Settings
        grp_set = QGroupBox(_tr("group.settings", "SETTINGS")); sl = QVBoxLayout(grp_set); sl.setSpacing(2)
        sl.setContentsMargins(10, 16, 10, 8)
        lbl_smart = QLabel(_tr("label.processing_type", "What are you processing?")); lbl_smart.setObjectName("accent"); sl.addWidget(lbl_smart)
        self.combo_smart = QComboBox()
        self.combo_smart.addItem(_tr("combo.processing_placeholder", "-- Choose preset or pick model below --"))
        for p in SMART_PRESETS:
            self.combo_smart.addItem(_tr(f"preset.{SMART_PRESET_LOCALE_KEYS[p]}", p))
        self.combo_smart.currentIndexChanged.connect(self._smart_pick); sl.addWidget(self.combo_smart)
        sl.addWidget(QLabel(_tr("label.ai_model", "AI Model")))
        self.combo_model = QComboBox()
        for name in MODELS: self.combo_model.addItem(name)
        self.combo_model.currentIndexChanged.connect(self._update_res_suggestion)
        self.combo_model.currentIndexChanged.connect(self._refresh_batch_settings_display)
        sl.addWidget(self.combo_model)
        self.dest_row = QWidget(); dest = QHBoxLayout(self.dest_row); dest.setContentsMargins(0, 0, 0, 0)
        dest.addWidget(QLabel(_tr("label.destination", "For use in")))
        self.combo_dest = QComboBox(); self.combo_dest.addItem(_tr("combo.any_destination", "Any program"), '')
        for key, (name, fmt_id) in DESTINATIONS.items():
            self.combo_dest.addItem(_tr("destination.web", name) if key == 'web' else name, fmt_id)
        self.combo_dest.setToolTip(_tr("tip.destination", "Picks the format this program opens with the background gone"))
        self.combo_dest.activated.connect(self._destination_picked)
        dest.addWidget(self.combo_dest, stretch=1); sl.addWidget(self.dest_row)
        lbl2 = QLabel(_tr("label.output_format", "Output Format")); lbl2.setObjectName("accent"); sl.addWidget(lbl2)
        self.combo_fmt = QComboBox()
        for name, fmt_id in OUTPUT_FORMATS.items():  # hardware encoders join once they pass a trial
            self.combo_fmt.addItem(name, fmt_id)
        self.combo_fmt.currentIndexChanged.connect(self._format_changed); sl.addWidget(self.combo_fmt)
        self.lbl_estimate = QLabel(""); self.lbl_estimate.setObjectName("subtitle"); sl.addWidget(self.lbl_estimate)
        w_qual, self.sl_quality, self.lbl_quality = make_slider(_tr("label.quality", "Quality"), 0, 100, 70, "%"); sl.addWidget(w_qual)
        self.sl_quality.valueChanged.connect(self._update_estimate)
        self.quality_control = w_qual
        row = QHBoxLayout(); row.addWidget(QLabel(_tr("label.max_resolution", "Max Resolution")))
        self.spin_res = QSpinBox(); self.spin_res.setRange(0, 7680); self.spin_res.setSingleStep(240)
        self.spin_res.setValue(0); self.spin_res.setSpecialValueText("Original"); self.spin_res.setSuffix("px")
        self.spin_res.valueChanged.connect(self._update_estimate)
        row.addWidget(self.spin_res); sl.addLayout(row)
        gpu_row = QHBoxLayout(); gpu_row.addWidget(QLabel(_tr("label.gpu_device", "GPU Device")))
        self.spin_gpu = QSpinBox(); self.spin_gpu.setRange(-1, 16); self.spin_gpu.setValue(-1)
        self.spin_gpu.setSpecialValueText("Auto")
        gpu_row.addWidget(self.spin_gpu); sl.addLayout(gpu_row)
        self.chk_audio = QCheckBox(_tr("chk.keep_audio", "Keep original audio")); self.chk_audio.setChecked(True); sl.addWidget(self.chk_audio)

        # Naming pattern
        name_row = QHBoxLayout(); name_row.addWidget(QLabel(_tr("label.naming", "Naming")))
        self.combo_naming = QComboBox()
        for pat in NAMING_PATTERNS: self.combo_naming.addItem(pat)
        name_row.addWidget(self.combo_naming, stretch=1); sl.addLayout(name_row)

        # Presets
        preset_row = QHBoxLayout()
        self.combo_presets = QComboBox(); self.combo_presets.addItem(_tr("combo.presets_placeholder", "-- Presets --"))
        self._refresh_presets(); self.combo_presets.currentIndexChanged.connect(self._load_preset)
        preset_row.addWidget(self.combo_presets, stretch=1)
        self.btn_save_preset = QPushButton(_tr("btn.save", "Save")); self.btn_save_preset.setObjectName("small")
        self.btn_save_preset.setAccessibleName(_tr("access.save_preset", "Save current settings as preset"))
        self.btn_save_preset.clicked.connect(self._save_preset); preset_row.addWidget(self.btn_save_preset)
        sl.addLayout(preset_row)
        ll.addWidget(grp_set)

        # Refinement
        grp_ref = QGroupBox(_tr("group.refinement", "REFINEMENT")); rl2 = QVBoxLayout(grp_ref); rl2.setSpacing(2)
        rl2.setContentsMargins(10, 16, 10, 8)
        w1, self.sl_edge, _ = make_slider(_tr("label.edge_softness", "Edge Softness"), 0, 100, 0); rl2.addWidget(w1)
        w2, self.sl_shift, _ = make_slider(_tr("label.mask_shift", "Mask Shift"), -20, 20, 0); rl2.addWidget(w2)
        w3, self.sl_temporal, _ = make_slider(_tr("label.temporal_smooth", "Temporal Smooth"), 0, 7, 0, "f"); rl2.addWidget(w3)
        w4, self.sl_frame_skip, _ = make_slider(_tr("label.frame_skip", "Frame Skip"), 1, 10, 1, "x"); rl2.addWidget(w4)
        ll.addWidget(grp_ref)

        # Compositing
        grp_comp = QGroupBox(_tr("group.compositing", "COMPOSITING")); cl = QVBoxLayout(grp_comp); cl.setSpacing(2)
        cl.setContentsMargins(10, 16, 10, 8)

        self.chk_invert = QCheckBox(_tr("chk.invert_mask", "Invert mask (remove subject)")); cl.addWidget(self.chk_invert)

        self.chk_clean = QCheckBox(_tr("chk.clean_edges", "Clean edge colors"))
        self.chk_clean.setToolTip(_tr("tip.clean_edges", "Takes the old background's color out of hair and other soft edges"))
        cl.addWidget(self.chk_clean)

        w5, self.sl_spill, _ = make_slider(_tr("label.spill_suppress", "Spill Suppress"), 0, 100, 0, "%"); cl.addWidget(w5)
        spill_row = QHBoxLayout(); spill_row.addWidget(QLabel(_tr("label.spill_color", "Spill Color")))
        self.combo_spill = QComboBox()
        for sc in SPILL_COLORS:
            self.combo_spill.addItem(_tr(f"color.{sc}", sc.capitalize()), sc)
        spill_row.addWidget(self.combo_spill); cl.addLayout(spill_row)

        w6, self.sl_shadow, _ = make_slider(_tr("label.shadow_preserve", "Shadow Preserve"), 0, 100, 0, "%"); cl.addWidget(w6)

        bg_row = QHBoxLayout(); bg_row.addWidget(QLabel(_tr("label.background", "Background")))
        self.combo_bg = QComboBox()
        for name in BG_COLORS:
            self.combo_bg.addItem(_tr(f"bg.{BG_COLOR_LOCALE_KEYS[name]}", name))
        self.combo_bg.currentIndexChanged.connect(self._bg_changed)
        bg_row.addWidget(self.combo_bg, stretch=1); cl.addLayout(bg_row)

        self.lbl_bg_info = QLabel(""); self.lbl_bg_info.setObjectName("subtitle"); cl.addWidget(self.lbl_bg_info)

        # Chroma-key detection hint + checkbox (hidden until detection runs)
        self.lbl_chroma_hint = QLabel(""); self.lbl_chroma_hint.setObjectName("subtitle")
        self.lbl_chroma_hint.setWordWrap(True); self.lbl_chroma_hint.setVisible(False); cl.addWidget(self.lbl_chroma_hint)
        self.chk_use_chroma = QCheckBox(_tr("chk.use_chroma", "Use chroma-key (faster, better edges)"))
        self.chk_use_chroma.setVisible(False); cl.addWidget(self.chk_use_chroma)

        ll.addWidget(grp_comp)

        # Resolution suggestion
        self.lbl_res_suggest = QLabel("")
        self.lbl_res_suggest.setObjectName("subtitle")
        self.lbl_res_suggest.setWordWrap(True)
        ll.addWidget(self.lbl_res_suggest)

        # Actions
        action_panel = QWidget()
        action_layout = QVBoxLayout(action_panel)
        action_layout.setContentsMargins(0, 6, 0, 0)
        action_layout.setSpacing(6)
        act_row = QHBoxLayout(); act_row.setSpacing(4)
        self.btn_preview = QPushButton(_tr("btn.preview", "Preview")); self.btn_preview.setObjectName("secondary")
        self.btn_preview.setAccessibleName(_tr("access.preview_frame", "Preview current frame"))
        self.btn_preview.setEnabled(False); self.btn_preview.setMinimumHeight(30)
        self.btn_preview.setShortcut(QKeySequence("Ctrl+P"))
        self.btn_preview.clicked.connect(self._preview_frame); act_row.addWidget(self.btn_preview)
        self.btn_quick_preview = QPushButton(_tr("btn.preview_10s", "Preview 10s")); self.btn_quick_preview.setObjectName("secondary")
        self.btn_quick_preview.setAccessibleName(_tr("access.preview_clip", "Render ten second preview clip"))
        self.btn_quick_preview.setEnabled(False); self.btn_quick_preview.setMinimumHeight(30)
        self.btn_quick_preview.clicked.connect(self._preview_clip); act_row.addWidget(self.btn_quick_preview)
        self.btn_benchmark = QPushButton(_tr("btn.benchmark", "Benchmark")); self.btn_benchmark.setObjectName("secondary")
        self.btn_benchmark.setAccessibleName(_tr("access.benchmark", "Benchmark processing speed"))
        self.btn_benchmark.setEnabled(False); self.btn_benchmark.setMinimumHeight(30)
        self.btn_benchmark.clicked.connect(self._run_benchmark); act_row.addWidget(self.btn_benchmark)
        action_layout.addLayout(act_row)
        self.btn_start = QPushButton(_tr("btn.start", "Start Processing")); self.btn_start.setEnabled(False)
        self.btn_start.setAccessibleName(_tr("access.start_processing", "Start processing"))
        self.btn_start.setMinimumHeight(36); self.btn_start.setStyleSheet("font-size: 13px;")
        self.btn_start.setShortcut(QKeySequence("Ctrl+Return"))
        self.btn_start.clicked.connect(self._start); action_layout.addWidget(self.btn_start)
        self.btn_cancel = QPushButton(_tr("btn.cancel", "Cancel")); self.btn_cancel.setObjectName("danger")
        self.btn_cancel.setAccessibleName(_tr("access.cancel_processing", "Cancel processing"))
        self.btn_cancel.setShortcut(QKeySequence("Escape"))
        self.btn_cancel.setVisible(False); self.btn_cancel.clicked.connect(self._cancel); action_layout.addWidget(self.btn_cancel)

        # Output actions
        out_row = QHBoxLayout()
        self.btn_copy_path = QPushButton(_tr("btn.copy_path", "Copy Path"))
        self.btn_copy_path.setObjectName("small"); self.btn_copy_path.setVisible(False)
        self.btn_copy_path.setAccessibleName(_tr("access.copy_output_path", "Copy output path"))
        self.btn_copy_path.clicked.connect(self._copy_path); out_row.addWidget(self.btn_copy_path)
        self.btn_open_folder = QPushButton(_tr("btn.open_folder", "Open Folder")); self.btn_open_folder.setObjectName("small")
        self.btn_open_folder.setVisible(False)
        self.btn_open_folder.setAccessibleName(_tr("access.open_output_folder", "Open output folder"))
        self.btn_open_folder.clicked.connect(self._open_folder); out_row.addWidget(self.btn_open_folder)
        self.btn_drag_out = DragOutButton(_tr("btn.drag_out", "Drag to NLE"))
        self.btn_drag_out.setObjectName("small"); self.btn_drag_out.setVisible(False)
        self.btn_drag_out.setAccessibleName(_tr("access.drag_output", "Drag output file to another application"))
        out_row.addWidget(self.btn_drag_out)
        action_layout.addLayout(out_row)
        ll.addStretch()

        # ── RIGHT PANEL ──
        right = QWidget(); rl = QVBoxLayout(right); rl.setContentsMargins(0,0,0,0); rl.setSpacing(10)

        grp_prev = QGroupBox(_tr("group.preview", "PREVIEW")); pl = QVBoxLayout(grp_prev)
        self.preview = SplitPreviewWidget()
        self.preview.edits_changed.connect(self._sync_edit_summary)
        pl.addWidget(self.preview, stretch=1)
        view_row = QHBoxLayout(); view_row.addWidget(QLabel(_tr("label.view", "View")))
        self.combo_preview_view = QComboBox()
        self.combo_preview_view.addItem(_tr("preview_mode.compare", "Compare"), "compare")
        self.combo_preview_view.addItem(_tr("preview_mode.original", "Original"), "original")
        self.combo_preview_view.addItem(_tr("preview_mode.result", "Result"), "result")
        self.combo_preview_view.addItem(_tr("preview_mode.mask_bw", "Mask B/W"), "mask_bw")
        self.combo_preview_view.addItem(_tr("preview_mode.mask_gray", "Mask Gray"), "mask_gray")
        self.combo_preview_view.addItem(_tr("preview_mode.mask_overlay", "Mask Overlay"), "mask_overlay")
        self.combo_preview_view.currentIndexChanged.connect(self._preview_view_changed)
        view_row.addWidget(self.combo_preview_view, stretch=1)
        pl.addLayout(view_row)
        scrub_row = QHBoxLayout(); scrub_row.addWidget(QLabel(_tr("label.position", "Position")))
        self.sl_scrub = QSlider(Qt.Orientation.Horizontal); self.sl_scrub.setRange(0, 100); self.sl_scrub.setValue(10)
        self.sl_scrub.setEnabled(False); scrub_row.addWidget(self.sl_scrub, stretch=1)
        self.lbl_scrub = QLabel("10%"); self.lbl_scrub.setObjectName("sliderVal"); scrub_row.addWidget(self.lbl_scrub)
        self.sl_scrub.valueChanged.connect(lambda v: self.lbl_scrub.setText(f"{v}%"))
        pl.addLayout(scrub_row)
        edit_row = QHBoxLayout(); edit_row.addWidget(QLabel(_tr("label.mask_tool", "Mask Tool")))
        self.combo_mask_tool = QComboBox()
        self.combo_mask_tool.addItem(_tr("mask_tool.compare", "Compare"), "compare")
        self.combo_mask_tool.addItem(_tr("mask_tool.roi", "ROI"), "roi")
        self.combo_mask_tool.addItem(_tr("mask_tool.paint_keep", "Paint Keep"), "fg")
        self.combo_mask_tool.addItem(_tr("mask_tool.paint_remove", "Paint Remove"), "bg")
        self.combo_mask_tool.currentIndexChanged.connect(self._preview_tool_changed)
        edit_row.addWidget(self.combo_mask_tool, stretch=1)
        self.spin_brush = QSpinBox(); self.spin_brush.setRange(4, 256); self.spin_brush.setValue(32); self.spin_brush.setSuffix("px")
        self.spin_brush.valueChanged.connect(self._brush_size_changed)
        edit_row.addWidget(self.spin_brush)
        self.btn_undo_stroke = QPushButton(_tr("btn.undo", "Undo")); self.btn_undo_stroke.setObjectName("small")
        self.btn_undo_stroke.setAccessibleName(_tr("access.undo_mask_edit", "Undo last mask edit"))
        self.btn_undo_stroke.setShortcut(QKeySequence.StandardKey.Undo)
        self.btn_undo_stroke.clicked.connect(self._undo_stroke)
        edit_row.addWidget(self.btn_undo_stroke)
        self.btn_clear_edits = QPushButton(_tr("btn.clear", "Clear")); self.btn_clear_edits.setObjectName("small")
        self.btn_clear_edits.setAccessibleName(_tr("access.clear_mask_edits", "Clear mask edits"))
        self.btn_clear_edits.clicked.connect(self._clear_mask_edits)
        edit_row.addWidget(self.btn_clear_edits)
        pl.addLayout(edit_row)
        self.lbl_edit_summary = QLabel(_tr("mask_edits.none", "No mask edits")); self.lbl_edit_summary.setObjectName("subtitle")
        pl.addWidget(self.lbl_edit_summary)
        self.lbl_mask_quality = QLabel(_tr("mask_quality.placeholder", "Mask quality appears after preview"))
        self.lbl_mask_quality.setObjectName("subtitle")
        self.lbl_mask_quality.setWordWrap(True)
        self.lbl_mask_quality.setAccessibleName(_tr("access.mask_quality", "Mask quality summary"))
        pl.addWidget(self.lbl_mask_quality)
        grp_prev.setMinimumHeight(370)
        self._preview_tool_changed(0)
        rl.addWidget(grp_prev, stretch=3)

        # Batch table
        grp_batch = QGroupBox(_tr("group.batch", "BATCH QUEUE")); bl = QVBoxLayout(grp_batch)
        self.thumb_grid = ThumbnailGrid(); bl.addWidget(self.thumb_grid)
        self.job_table = JobTable(); bl.addWidget(self.job_table)
        self.job_table.customContextMenuRequested.connect(self._job_context_menu)
        self.grp_batch = grp_batch; grp_batch.setVisible(False); rl.addWidget(grp_batch)

        grp_prog = QGroupBox(_tr("group.progress", "PROGRESS")); prl = QVBoxLayout(grp_prog); prl.setSpacing(6)
        status_row = QHBoxLayout(); status_row.setSpacing(8)
        self.lbl_status_cue = QLabel("")
        self.lbl_status = StatusLabel(_tr("status.ready", "Ready"))
        self.lbl_status.bind_cue_label(self.lbl_status_cue)
        status_row.addWidget(self.lbl_status_cue)
        status_row.addWidget(self.lbl_status, stretch=1)
        prl.addLayout(status_row)
        self.progress_bar = QProgressBar(); self.progress_bar.setRange(0, 100)
        self.progress_bar.setFormat("%p%"); prl.addWidget(self.progress_bar)
        prog_row = QHBoxLayout()
        self.lbl_frame = QLabel(""); self.lbl_frame.setObjectName("subtitle"); prog_row.addWidget(self.lbl_frame)
        self.lbl_memory = QLabel(""); self.lbl_memory.setObjectName("subtitle"); prog_row.addWidget(self.lbl_memory)
        prl.addLayout(prog_row)
        rl.addWidget(grp_prog)

        grp_log = QGroupBox(_tr("group.log", "LOG")); lgl = QVBoxLayout(grp_log)
        self.log_view = QTextEdit(); self.log_view.setReadOnly(True); self.log_view.setMaximumHeight(130)
        lgl.addWidget(self.log_view); rl.addWidget(grp_log, stretch=1)

        # Accessibility: name interactive widgets for screen readers
        self.combo_smart.setAccessibleName("Processing preset")
        self.combo_model.setAccessibleName("AI model")
        self.combo_fmt.setAccessibleName("Output format")
        self.sl_quality.setAccessibleName("Output quality")
        self.spin_res.setAccessibleName("Max resolution")
        self.spin_gpu.setAccessibleName("GPU device")
        self.sl_edge.setAccessibleName("Edge softness")
        self.sl_shift.setAccessibleName("Mask shift")
        self.sl_temporal.setAccessibleName("Temporal smoothing")
        self.sl_frame_skip.setAccessibleName("Frame skip")
        self.sl_spill.setAccessibleName("Spill suppression")
        self.combo_spill.setAccessibleName("Spill color")
        self.sl_shadow.setAccessibleName("Shadow preservation")
        self.combo_bg.setAccessibleName("Background")
        self.combo_naming.setAccessibleName("Output naming pattern")
        self.combo_presets.setAccessibleName("Preset")
        self.btn_quick_preview.setAccessibleName("Preview ten second sample")
        self.sl_scrub.setAccessibleName("Preview position")
        self.combo_preview_view.setAccessibleName("Preview view mode")
        self.combo_mask_tool.setAccessibleName("Mask editing tool")
        self.spin_brush.setAccessibleName("Brush size")
        self.preview.setAccessibleName("Preview display")
        self.chk_audio.setAccessibleName("Keep original audio")
        self.combo_dest.setAccessibleName("Program the export is for")
        self.chk_invert.setAccessibleName("Invert mask")
        self.chk_clean.setAccessibleName("Clean edge colors")
        self.chk_use_chroma.setAccessibleName("Use chroma-key")
        self.lbl_edit_summary.setAccessibleName("Mask edit summary")
        self.lbl_mask_quality.setAccessibleName("Mask quality summary")
        self.progress_bar.setAccessibleName("Processing progress")
        self.log_view.setAccessibleName("Processing log")
        self.job_table.setAccessibleName("Batch job queue")
        self.thumb_grid.setAccessibleName("Batch thumbnail grid")

        # Prevent scroll-wheel from changing settings: requires click-to-focus
        self._no_scroll = NoScrollFilter(self)
        for widget in left.findChildren((QComboBox, QSlider, QSpinBox)):
            widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            widget.installEventFilter(self._no_scroll)

        left_scroll = QScrollArea()
        left_scroll.setObjectName("leftPanelScroll")
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        left_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        left_scroll.setMinimumWidth(360)
        left_scroll.setMaximumWidth(440)
        left_scroll.setWidget(left)
        self.left_scroll = left_scroll
        left_rail = QWidget()
        left_rail.setMinimumWidth(360); left_rail.setMaximumWidth(440)
        rail_layout = QVBoxLayout(left_rail); rail_layout.setContentsMargins(0, 0, 0, 0)
        rail_layout.addWidget(left_scroll, stretch=1); rail_layout.addWidget(action_panel)
        right.setMinimumHeight(700)
        right_scroll = QScrollArea()
        right_scroll.setObjectName('previewPanelScroll')
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        right_scroll.setWidget(right)
        root.addWidget(left_rail); root.addWidget(right_scroll, stretch=1)
        self._configure_focus_order()
        self._toast = ToastWidget(central)
        self._glow_timer = QTimer(self); self._glow_timer.setInterval(80); self._glow_phase = 0.0
        self._glow_timer.timeout.connect(self._animate_progress)

    def _configure_focus_order(self):
        order = [
            self.drop_zone, self.btn_browse, self.btn_batch, self.btn_recent,
            self.combo_smart, self.combo_model, self.combo_dest, self.combo_fmt, self.sl_quality,
            self.spin_res, self.spin_gpu, self.chk_audio,
            self.combo_naming, self.combo_presets, self.btn_save_preset,
            self.sl_edge, self.sl_shift, self.sl_temporal, self.sl_frame_skip,
            self.chk_invert, self.chk_clean, self.sl_spill, self.combo_spill, self.sl_shadow,
            self.combo_bg, self.chk_use_chroma, self.btn_preview,
            self.btn_quick_preview, self.btn_benchmark, self.btn_start,
            self.btn_cancel, self.combo_preview_view, self.sl_scrub,
            self.combo_mask_tool, self.spin_brush, self.btn_undo_stroke,
            self.btn_clear_edits, self.job_table, self.log_view,
        ]
        for first, second in zip(order, order[1:]):
            self.setTabOrder(first, second)

    # ── Helpers ──
    def _stat(self, val, label):
        w = QWidget(); lay = QVBoxLayout(w); lay.setContentsMargins(6,4,6,4); lay.setSpacing(1)
        v = QLabel(val); v.setObjectName("statValue"); v.setAlignment(Qt.AlignmentFlag.AlignCenter); lay.addWidget(v)
        l = QLabel(label); l.setObjectName("statLabel"); l.setAlignment(Qt.AlignmentFlag.AlignCenter); lay.addWidget(l)
        w.setStyleSheet("background: #0f1118; border-radius: 8px;"); w._val = v; return w

    def _log(self, msg): self.log_view.append(msg)
    def _toast_msg(self, text, duration=3000): self._toast.show_toast(text, duration)

    def _has_ffmpeg(self):
        """Return whether FFmpeg is installed, and say so when it isn't."""
        if find_ffmpeg():
            return True
        text = _tr("toast.ffmpeg_missing", "Video needs FFmpeg, and it isn't installed. The log has the link.")
        self._toast_msg(text, 6000)
        self._log(f"ERROR: {text}\nhttps://ffmpeg.org/download.html")
        return False

    def _smart_pick(self, index):
        if index <= 0: return
        name = list(SMART_PRESETS.keys())[index - 1]
        label = _tr(f"preset.{SMART_PRESET_LOCALE_KEYS[name]}", name)
        self.combo_model.setCurrentText(SMART_PRESETS[name]); self._log(_trf("log.preset", "Preset: {name}", name=label))

    def _animate_progress(self):
        self._glow_phase += 0.12; pulse = 0.5 + 0.5 * math.sin(self._glow_phase)
        r1, g1, b1 = int(108+30*pulse), int(92+20*pulse), int(231+24*pulse)
        r2, g2, b2 = int(168+30*pulse), int(85+20*pulse), int(247+8*pulse)
        self.progress_bar.setStyleSheet(f"QProgressBar {{ background-color: #13161d; border: 1px solid #1e2230; border-radius: 6px; text-align: center; color: #c8ccd4; font-size: 11px; font-weight: 600; min-height: 22px; }} QProgressBar::chunk {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 rgb({r1},{g1},{b1}), stop:1 rgb({r2},{g2},{b2})); border-radius: 5px; }}")

    def _start_glow(self): self._glow_phase = 0.0; self._glow_timer.start()
    def _stop_glow(self): self._glow_timer.stop(); self.progress_bar.setStyleSheet("")

    def _update_tray_progress(self, pct):
        if self._tray and self._tray.isVisible(): self._tray.setToolTip(_trf("tray.progress", "{app}: {pct}%", app=APP_NAME, pct=pct))

    def _update_memory_display(self, ram_pct):
        color = '#ef4444' if ram_pct > 85 else '#f59e0b' if ram_pct > 70 else '#9ca6bd'
        label = "RAM HIGH" if ram_pct > 85 else "RAM WARN" if ram_pct > 70 else "RAM"
        self.lbl_memory.setText(f"{label}: {ram_pct:.0f}%")
        self.lbl_memory.setStyleSheet(f"color: {color};")
        self.lbl_memory.setAccessibleDescription(self.lbl_memory.text())

    def _update_res_suggestion(self):
        if not self._video_info: self.lbl_res_suggest.setText(""); return
        model_key = self._model_key()
        suggested, msg = suggest_resolution(self._video_info, model_key)
        self.lbl_res_suggest.setText(msg)

    # ── Benchmark ──
    def _run_benchmark(self):
        if not self._input_path or not self._has_ffmpeg(): return
        model_key = self._model_key()
        comp = self._get_compositing_params()
        roi, mask_edits = self._mask_controls()
        self.btn_benchmark.setEnabled(False); self.btn_benchmark.setText(_tr("status.running", "Running..."))
        self.lbl_status.setText(_tr("status.benchmarking", "Benchmarking..."))
        self._benchmark_worker = BenchmarkWorker(
            self._input_path, model_key, self.spin_res.value(),
            edge_softness=self.sl_edge.value(), mask_shift=self.sl_shift.value(),
            invert_mask=comp['invert_mask'], spill_strength=comp['spill_strength'],
            spill_color=comp['spill_color'], shadow_strength=comp['shadow_strength'], clean_edges=comp['clean_edges'],
            bg_color=comp['bg_color'], bg_image_path=comp['bg_image_path'],
            roi=roi, mask_edits=mask_edits, gpu_device=self.spin_gpu.value())
        self._benchmark_worker.status.connect(lambda s: self.lbl_status.setText(s))
        self._benchmark_worker.result.connect(self._benchmark_done)
        self._benchmark_worker.error.connect(self._benchmark_err)
        self._benchmark_worker.start()

    def _benchmark_done(self, data):
        self.btn_benchmark.setEnabled(True); self.btn_benchmark.setText(_tr("btn.benchmark", "Benchmark"))
        fps = data['fps']; eta = data['eta_str']; n = data['frames_tested']; total = data['total_frames']
        self.lbl_status.setText(_trf("status.benchmark_result", "Benchmark: {fps:.1f} fps | ETA {eta} for {total} frames", fps=fps, eta=eta, total=total))
        self._log(_trf("log.benchmark_result", "\nBenchmark ({count} frames): {fps:.2f} fps | Estimated total: {eta}", count=n, fps=fps, eta=eta))
        self._log(_trf("log.inference_time", "  Inference: {seconds:.1f}s for {count} frames", seconds=data['elapsed'], count=n))
        if data['ram_pct'] > 0:
            self._log(_trf("log.ram", "  RAM: {ram:.0f}%", ram=data['ram_pct']))
            self._update_memory_display(data['ram_pct'])
        self._toast_msg(_trf("toast.benchmark_result", "Benchmark: {fps:.1f} fps | ETA {eta}", fps=fps, eta=eta))

    def _benchmark_err(self, msg):
        self.btn_benchmark.setEnabled(True); self.btn_benchmark.setText(_tr("btn.benchmark", "Benchmark"))
        self._log(_trf("log.benchmark_error", "Benchmark error: {message}", message=msg)); self._toast_msg(_tr("toast.benchmark_failed", "Benchmark failed"))

    # ── Dialogs ──
    def _show_about(self):
        dlg = AboutDialog(self); dlg.exec()

    def _show_model_manager(self):
        dlg = ModelManagerDialog(self); dlg.exec()

    def _check_updates_silent(self):
        """Check for updates on startup without bothering the user unless available."""
        self._update_checker = UpdateChecker()
        self._update_checker.result.connect(self._update_result_silent)
        self._update_checker.start()

    def _check_updates_manual(self):
        """User-initiated update check with feedback."""
        self._update_checker = UpdateChecker()
        self._update_checker.result.connect(self._update_result_manual)
        self._update_checker.error.connect(lambda e: self._toast_msg(f"Update check failed: {e}"))
        self.lbl_status.setText(_tr("status.checking_updates", "Checking for updates..."))
        self._update_checker.start()

    def _update_result_silent(self, data):
        if data.get('available'):
            self._toast_msg(f"Update available: v{data['tag']}", 5000)
            self._log(f"Update available: v{data['tag']} (current: v{data['current']})")

    def _update_result_manual(self, data):
        if data.get('available'):
            self._toast_msg(f"Update available: v{data['tag']}", 5000)
            self._log(f"\nUpdate available: v{data['tag']}")
            if data.get('body'):
                self._log(f"Release notes:\n{data['body']}")
            self.lbl_status.setText(_trf("status.update_available", "Update v{tag} available", tag=data['tag']))
            url = data.get('url', '')
            if url.startswith(f"https://github.com/{GITHUB_REPO}"):
                QDesktopServices.openUrl(QUrl(url))
            else:
                QDesktopServices.openUrl(QUrl(f"https://github.com/{GITHUB_REPO}/releases"))
        else:
            self._toast_msg(f"You're up to date (v{data['current']})")
            self.lbl_status.setText(_tr("status.up_to_date", "Ready: up to date"))

    def _check_ffmpeg(self):
        ff = find_ffmpeg()
        if ff: self._log(f"FFmpeg: {ff}")
        else: self._log(_tr("log.ffmpeg_not_found", "FFmpeg not found!")); self.lbl_status.setText(_tr("status.ffmpeg_required", "FFmpeg required"))

    def _show_ffmpeg_notice(self, release):
        self._flawed_ffmpeg = release
        if load_settings().get('ffmpeg_notice_dismissed') == release:
            return
        text = _trf("notice.ffmpeg_flawed", "FFmpeg {version} has known security flaws. Update it before you open videos from "
                    "people you don't know.", version=release)
        self.lbl_ffmpeg.setText(f'{text} <a style="color:#c7d2fe" href="https://ffmpeg.org/download.html">'
                                f'{_tr("notice.ffmpeg_link", "Get FFmpeg")}</a>')
        self.ffmpeg_notice.setVisible(True)
        self._log(text)

    def _dismiss_ffmpeg_notice(self):
        self.ffmpeg_notice.setVisible(False)
        save_settings({**load_settings(), 'ffmpeg_notice_dismissed': self._flawed_ffmpeg})

    def _bg_changed(self, index):
        key = list(BG_COLORS.keys())[index]
        val = BG_COLORS[key]
        if val == "custom":
            color = QColorDialog.getColor(QColor(0, 128, 0), self, _tr("dialog.pick_background", "Pick Background Color"))
            if color.isValid():
                self._bg_custom_color = (color.red(), color.green(), color.blue())
                self.lbl_bg_info.setText(_trf("label.custom_color", "Custom: {color}", color=color.name()))
            else:
                self.combo_bg.setCurrentIndex(0)
                self.lbl_bg_info.setText("")
        elif val == "image":
            exts = " ".join(f"*{e}" for e in IMAGE_EXTENSIONS)
            path, _ = QFileDialog.getOpenFileName(self, _tr("dialog.select_background_image", "Select Background Image"), "",
                                                   f"Images ({exts});;All (*)")
            if path and os.path.isfile(path):
                self._bg_image_path = path
                self.lbl_bg_info.setText(os.path.basename(path))
            else:
                self.combo_bg.setCurrentIndex(0)
                self.lbl_bg_info.setText("")
        else:
            self._bg_custom_color = None
            self._bg_image_path = None
            self.lbl_bg_info.setText("")

    def _get_compositing_params(self):
        """Get current compositing settings as dict."""
        bg_key = list(BG_COLORS.keys())[self.combo_bg.currentIndex()]
        bg_val = BG_COLORS[bg_key]
        bg_color = None; bg_image_path = None
        if bg_val == "custom":
            bg_color = self._bg_custom_color
        elif bg_val == "image":
            bg_image_path = self._bg_image_path
        elif isinstance(bg_val, tuple):
            bg_color = bg_val
        return {
            'invert_mask': self.chk_invert.isChecked(),
            'spill_strength': self.sl_spill.value(),
            'spill_color': self.combo_spill.currentData() or 'green',
            'shadow_strength': self.sl_shadow.value(),
            'clean_edges': self.chk_clean.isChecked(),
            'bg_color': bg_color,
            'bg_image_path': bg_image_path,
        }

    # ── Presets ──
    def _refresh_presets(self):
        self.combo_presets.clear(); self.combo_presets.addItem(_tr("combo.presets_placeholder", "-- Presets --"))
        for name in load_presets(): self.combo_presets.addItem(name)

    def _save_preset(self):
        from PyQt6.QtWidgets import QInputDialog
        name, ok = QInputDialog.getText(self, _tr("dialog.save_preset", "Save Preset"), _tr("label.preset_name", "Preset name:"))
        if not ok or not name.strip(): return
        presets = load_presets()
        presets[name.strip()] = self._current_choices()
        save_presets(presets); self._refresh_presets(); self._toast_msg(_trf("toast.preset_saved", "Preset saved: {name}", name=name.strip()))

    def _load_preset(self, index):
        if index <= 0: return
        name = self.combo_presets.itemText(index); presets = load_presets()
        p = presets.get(name, {})
        if not p: return
        self._apply_choices(p)
        self._toast_msg(_trf("toast.preset_loaded", "Loaded: {name}", name=name))

    # ── Settings ──
    def _model_key(self):
        return list(MODELS)[self.combo_model.currentIndex()]

    def _current_choices(self):
        """Every control's value, with list choices by name so a changed list can't shift them."""
        comp = self._get_compositing_params()
        return {
            'model': self._model_key(), 'format': self._wanted_format or self._current_format(),
            'naming': self.combo_naming.currentText(),
            'max_res': self.spin_res.value(), 'edge_softness': self.sl_edge.value(),
            'mask_shift': self.sl_shift.value(), 'temporal_smooth': self.sl_temporal.value(),
            'keep_audio': self.chk_audio.isChecked(), 'frame_skip': self.sl_frame_skip.value(),
            'gpu_device': self.spin_gpu.value(), 'invert_mask': self.chk_invert.isChecked(),
            'spill_strength': self.sl_spill.value(), 'spill_color': comp['spill_color'],
            'shadow_strength': self.sl_shadow.value(), 'clean_edges': self.chk_clean.isChecked(), 'quality': self.sl_quality.value(),
            'background': list(BG_COLORS)[self.combo_bg.currentIndex()],
            'bg_color': comp['bg_color'], 'bg_image_path': comp['bg_image_path'],
        }

    def _apply_choices(self, saved):
        """Set the controls from a preset or the settings file. A choice that no longer exists is left alone."""
        def pick(combo, position):
            if position >= 0: combo.setCurrentIndex(position)
        if 'model' in saved: pick(self.combo_model, self.combo_model.findText(str(saved['model'])))
        if 'format' in saved:
            pick(self.combo_fmt, self.combo_fmt.findData(saved['format']))
            # A hardware format may still be on trial. It's picked when it arrives, unless the user chooses another first.
            self._wanted_format = saved['format'] if self.combo_fmt.findData(saved['format']) < 0 else None
        if 'naming' in saved: pick(self.combo_naming, self.combo_naming.findText(str(saved['naming'])))
        if 'spill_color' in saved: pick(self.combo_spill, self.combo_spill.findData(saved['spill_color']))
        for name, control in (
                ('max_res', self.spin_res), ('edge_softness', self.sl_edge), ('mask_shift', self.sl_shift),
                ('temporal_smooth', self.sl_temporal), ('frame_skip', self.sl_frame_skip), ('gpu_device', self.spin_gpu),
                ('spill_strength', self.sl_spill), ('shadow_strength', self.sl_shadow), ('quality', self.sl_quality),
                ('brush_size', self.spin_brush)):
            try:
                if name in saved: control.setValue(max(control.minimum(), min(int(saved[name]), control.maximum())))
            except (TypeError, ValueError):
                pass
        if 'keep_audio' in saved: self.chk_audio.setChecked(bool(saved['keep_audio']))
        if 'invert_mask' in saved: self.chk_invert.setChecked(bool(saved['invert_mask']))
        if 'clean_edges' in saved: self.chk_clean.setChecked(bool(saved['clean_edges']))
        if saved.get('background') in BG_COLORS:
            self._restore_background(saved['background'], saved.get('bg_color'), saved.get('bg_image_path'))

    def _restore_background(self, name, color, image):
        """Select a background without opening the color or file picker."""
        kind, note = BG_COLORS[name], ''
        if kind == 'custom' and isinstance(color, (list, tuple)) and len(color) == 3:
            self._bg_custom_color = tuple(color)
            note = _trf("label.custom_color", "Custom: {color}", color=QColor(*color).name())
        elif kind == 'image' and image and os.path.isfile(image):
            self._bg_image_path = image
            note = os.path.basename(image)
        elif kind in ('custom', 'image'):
            return
        self.combo_bg.blockSignals(True)
        self.combo_bg.setCurrentIndex(list(BG_COLORS).index(name))
        self.combo_bg.blockSignals(False)
        self.lbl_bg_info.setText(note)

    def _load_settings(self):
        saved = load_settings()
        self._apply_choices(saved)
        self.act_auto_update.setChecked(saved.get('check_updates', True) is not False)

    def _save_settings(self):
        save_settings({**load_settings(), **self._current_choices(), 'brush_size': self.spin_brush.value(),
                       'check_updates': self.act_auto_update.isChecked()})

    # ── Input ──
    def _browse(self):
        v_exts = " ".join(f"*{e}" for e in VIDEO_EXTENSIONS)
        i_exts = " ".join(f"*{e}" for e in IMAGE_EXTENSIONS)
        path, _ = QFileDialog.getOpenFileName(self, _tr("dialog.select_media", "Select Video or Image"), "",
                                               f"Media ({v_exts} {i_exts});;Video ({v_exts});;Images ({i_exts});;All (*)")
        if path: self._load_video(path)

    def _browse_batch(self):
        v_exts = " ".join(f"*{e}" for e in VIDEO_EXTENSIONS)
        i_exts = " ".join(f"*{e}" for e in IMAGE_EXTENSIONS)
        paths, _ = QFileDialog.getOpenFileNames(self, _tr("dialog.select_files", "Select Files"), "",
                                                 f"Media ({v_exts} {i_exts});;All (*)")
        if paths:
            if len(paths) == 1: self._load_video(paths[0])
            else: self._load_batch(paths)

    def _browse_folder(self):
        folder = QFileDialog.getExistingDirectory(self, _tr("dialog.select_folder", "Select a Folder of Videos and Images"))
        if folder:
            files = batch_files([folder])
            self._load_video(next(iter(files))) if len(files) == 1 else self._load_batch(files)

    def _browse_sequence(self):
        exts = " ".join(f"*{e}" for e in sorted(SEQUENCE_EXTENSIONS))
        path, _ = QFileDialog.getOpenFileName(self, _tr("dialog.select_sequence", "Select Any Frame of the Sequence"), "",
                                              f"{_tr('dialog.frames', 'Frames')} ({exts})")
        if not path: return
        from PyQt6.QtWidgets import QInputDialog
        fps, ok = QInputDialog.getDouble(self, _tr("dialog.frame_rate", "Frame Rate"),
                                         _tr("label.frame_rate", "Frames per second:"), 24, 0.1, 1000, 3)
        if not ok or not self._has_ffmpeg(): return
        try:
            self._load_video(open_sequence(path, fps))
        except JobError as error:
            self._toast_msg(str(error), 6000); self._log(f"ERROR: {error}")

    def _show_recent(self):
        recent = get_recent_files()
        if not recent: self._toast_msg(_tr("toast.no_recent_files", "No recent files")); return
        menu = QMenu(self)
        for p in recent[:15]:
            if os.path.isfile(p):
                action = menu.addAction(os.path.basename(p))
                action.setToolTip(p)
                action.triggered.connect(lambda checked, path=p: self._load_video(path))
        menu.exec(self.btn_recent.mapToGlobal(self.btn_recent.rect().bottomLeft()))

    def _load_video(self, path):
        if not source_exists(path): return
        self._input_path = path; self._batch_jobs = []
        self._batch_job_settings = {}
        self._is_image = is_image(path)
        self.combo_fmt.setVisible(not self._is_image); self.dest_row.setVisible(not self._is_image)
        self.quality_control.setVisible(not self._is_image)
        self.grp_batch.setVisible(False); self.job_table.clear_all(); self.thumb_grid.clear_all()
        self.preview.clear_mask_edits()
        if path not in _SEQUENCES: add_recent_file(path)
        self._log(f"\nLoaded: {os.path.basename(path)}")
        self.lbl_status.setText(f"Loaded: {os.path.basename(path)}")
        self.drop_zone.setText(os.path.basename(path))
        self.progress_bar.setValue(0); self.lbl_frame.setText("")
        self.btn_copy_path.setVisible(False); self.btn_open_folder.setVisible(False); self.btn_drag_out.setVisible(False)
        # Reset chroma state
        self._chroma_result = None
        self.lbl_chroma_hint.setVisible(False); self.chk_use_chroma.setVisible(False)
        self.chk_use_chroma.setChecked(False)
        if self._chroma_detect_worker:
            self._chroma_detect_worker.cancel()
            self._chroma_detect_worker.wait()
            self._chroma_detect_worker = None

        if self._is_image:
            try:
                w, h = open_image(path).size
                self.s_res._val.setText(f"{w}x{h}")
                self.s_fps._val.setText("n/a"); self.s_dur._val.setText(_tr("media.image", "image"))
                self.s_frm._val.setText("1"); self.info_w.setVisible(True)
                self._video_info = None
            except Exception:
                self.info_w.setVisible(False); self._video_info = None
            self.lbl_estimate.setText(_tr("label.png_output", "PNG image (.png)"))
            self.chk_audio.setEnabled(False); self.chk_audio.setChecked(False)
            self.sl_scrub.setEnabled(False)
            self.btn_start.setEnabled(True); self.btn_preview.setEnabled(True)
            self.btn_quick_preview.setEnabled(False)
            self.btn_benchmark.setEnabled(False)
            self._update_res_suggestion()
            return

        info = get_video_info(path); self._video_info = info
        if info:
            self.s_res._val.setText(f"{info['width']}x{info['height']}")
            self.s_fps._val.setText(f"{info['fps']}"); self.s_dur._val.setText(f"{info['duration']:.1f}s")
            self.s_frm._val.setText(str(info['total_frames'])); self.info_w.setVisible(True)
            self._update_estimate()
            self.chk_audio.setEnabled(info.get('has_audio', False))
            if not info.get('has_audio'): self.chk_audio.setChecked(False)
            self._chroma_detect_worker = ChromaDetectWorker(path)
            self._chroma_detect_worker.result.connect(self._chroma_detected)
            self._chroma_detect_worker.start()
        else: self.info_w.setVisible(False)
        self.btn_start.setEnabled(True); self.btn_preview.setEnabled(True); self.btn_quick_preview.setEnabled(True)
        self.btn_benchmark.setEnabled(True); self.sl_scrub.setEnabled(True)
        self._update_res_suggestion()

    def _short_model_name(self, model_key):
        return model_key.split('(')[0].strip()

    def _format_label(self, fmt):
        for i in range(self.combo_fmt.count()):
            if self.combo_fmt.itemData(i) == fmt:
                return self.combo_fmt.itemText(i).split('(')[0].strip()
        return fmt

    def _batch_settings_text(self, row):
        if row < 0 or row >= len(self._batch_jobs):
            return ""
        settings = self._batch_job_settings.get(row, {})
        model_key = settings.get('model_key') or self._model_key()
        path = self._batch_jobs[row]
        if is_image(path):
            fmt_label = "PNG"
        else:
            fmt_label = self._format_label(settings.get('format') or self._current_format())
        return f"{self._short_model_name(model_key)} / {fmt_label}"

    def _refresh_batch_settings_display(self, *args):
        if not hasattr(self, 'job_table'):
            return
        for row in range(min(self.job_table.rowCount(), len(self._batch_jobs))):
            self.job_table.update_settings(row, self._batch_settings_text(row))

    def _job_context_menu(self, pos):
        row = self.job_table.rowAt(pos.y())
        if row < 0 or row >= len(self._batch_jobs):
            return
        menu = QMenu(self)
        edit_action = menu.addAction(_tr("menu.edit_job_settings", "Edit Job Settings..."))
        reset_action = menu.addAction(_tr("menu.use_global_settings", "Use Global Settings"))
        action = menu.exec(self.job_table.viewport().mapToGlobal(pos))
        if action == edit_action:
            self._edit_batch_job_settings(row)
        elif action == reset_action:
            self._batch_job_settings.pop(row, None)
            self.job_table.update_settings(row, self._batch_settings_text(row))
            self._toast_msg(_tr("toast.job_settings_reset", "Job settings reset"))

    def _edit_batch_job_settings(self, row):
        if row < 0 or row >= len(self._batch_jobs):
            return
        path = self._batch_jobs[row]
        image_job = is_image(path)
        current = self._batch_job_settings.get(row, {})
        dlg = QDialog(self)
        dlg.setWindowTitle(_tr("dialog.job_settings.title", "Job Settings"))
        lay = QVBoxLayout(dlg)
        lay.addWidget(QLabel(os.path.basename(path)))
        lay.addWidget(QLabel(_tr("label.ai_model", "AI Model")))
        model_combo = QComboBox()
        for name in MODELS:
            model_combo.addItem(name, name)
        model_value = current.get('model_key') or self._model_key()
        model_combo.setCurrentIndex(max(0, model_combo.findData(model_value)))
        lay.addWidget(model_combo)
        lay.addWidget(QLabel(_tr("label.output_format", "Output Format")))
        fmt_combo = QComboBox()
        for i in range(self.combo_fmt.count()):
            fmt_combo.addItem(self.combo_fmt.itemText(i), self.combo_fmt.itemData(i))
        fmt_value = current.get('format') or self._current_format()
        fmt_combo.setCurrentIndex(max(0, fmt_combo.findData(fmt_value)))
        fmt_combo.setEnabled(not image_job)
        if image_job:
            fmt_combo.setToolTip(_tr("tip.image_batch_png", "Image batch jobs export transparent PNG files."))
        lay.addWidget(fmt_combo)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(dlg.accept); btns.rejected.connect(dlg.reject)
        lay.addWidget(btns)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._batch_job_settings[row] = {
                'model_key': model_combo.currentData(),
                'format': fmt_combo.currentData(),
            }
            self.job_table.update_settings(row, self._batch_settings_text(row))
            self._toast_msg(_tr("toast.job_settings_updated", "Job settings updated"))

    def _load_batch(self, paths):
        """Queue *paths*. A dictionary also gives each file its subfolder in the output folder."""
        jobs = [p for p in paths if os.path.isfile(p) and (is_image(p) or is_video(p))]
        if not jobs:
            self._toast_msg(_tr("toast.no_media", "No videos or images were found there")); return
        self._batch_folders = dict(paths) if isinstance(paths, dict) else {}
        self._batch_jobs = jobs
        self.combo_fmt.setVisible(True); self.dest_row.setVisible(True)
        self.quality_control.setVisible(True)
        self._batch_job_settings = {}
        self._input_path = self._batch_jobs[0]
        self._is_image = is_image(self._input_path)
        self.preview.clear_mask_edits()
        # Batch-update recent files in a single read-modify-write
        s = load_settings()
        recent = s.get('recent_files', [])
        for p in self._batch_jobs:
            if p in recent: recent.remove(p)
            recent.insert(0, p)
        s['recent_files'] = recent[:20]
        save_settings(s)
        self.grp_batch.setVisible(True); self.job_table.clear_all()
        self.thumb_grid.set_files(self._batch_jobs)
        for i, p in enumerate(self._batch_jobs):
            self.job_table.add_job(os.path.basename(p), self._batch_settings_text(i))
        video_count = sum(1 for p in self._batch_jobs if is_video(p))
        image_count = len(self._batch_jobs) - video_count
        batch_label = f"{len(self._batch_jobs)} files queued ({video_count} video, {image_count} image)"
        self.drop_zone.setText(batch_label)
        self._log(f"\nBatch loaded: {batch_label}")
        self.lbl_status.setText(f"Batch: {batch_label}")
        self.info_w.setVisible(False)
        self.btn_start.setEnabled(True); self.btn_start.setText(f"Start Batch ({len(self._batch_jobs)})")
        self.btn_preview.setEnabled(True); self.btn_quick_preview.setEnabled(video_count > 0)
        self.btn_benchmark.setEnabled(video_count > 0); self.sl_scrub.setEnabled(video_count > 0)
        # Start thumbnail loader
        if self._thumbnail_loader:
            self._thumbnail_loader.cancel()
            self._thumbnail_loader.wait()
        jobs = [(i, p) for i, p in enumerate(self._batch_jobs)]
        self._thumbnail_loader = ThumbnailLoader(jobs)
        self._thumbnail_loader.thumbnail_ready.connect(
            lambda row, pixmap: (self.job_table.set_thumbnail(row, pixmap), self.thumb_grid.set_thumbnail(row, pixmap)))
        self._thumbnail_loader.start()

    def _update_estimate(self):
        if not self._video_info: return
        fmt = self._current_format()
        width, height = scaled_size(self._video_info['width'], self._video_info['height'], self.spin_res.value())
        est = estimate_output_size({**self._video_info, 'width': width, 'height': height}, fmt, self.sl_quality.value())
        self.lbl_estimate.setText(f"~{_size_text(est)}" if est > 0 else "")

    def _current_format(self):
        return self.combo_fmt.currentData() or 'mp4'

    def _add_formats(self, formats):
        wanted = self._wanted_format
        for name, fmt_id in formats.items():
            if self.combo_fmt.findData(fmt_id) < 0:
                self.combo_fmt.addItem(name, fmt_id)
        if wanted and self.combo_fmt.findData(wanted) >= 0:
            self.combo_fmt.setCurrentIndex(self.combo_fmt.findData(wanted))

    def _destination_picked(self, index):
        if self.combo_dest.currentData():
            self.combo_fmt.setCurrentIndex(self.combo_fmt.findData(self.combo_dest.currentData()))

    def _format_changed(self, index):
        self._wanted_format = None
        if self.combo_dest.currentData() != self._current_format():
            self.combo_dest.setCurrentIndex(0)
        self._update_estimate()
        self._refresh_batch_settings_display()

    def _preview_view_changed(self, index):
        self.preview.set_view_mode(self.combo_preview_view.currentData() or 'compare')

    def _preview_tool_changed(self, index):
        mode = self.combo_mask_tool.currentData() or 'compare'
        self.preview.set_edit_mode(mode)
        self.spin_brush.setEnabled(mode in ('fg', 'bg'))

    def _brush_size_changed(self, value):
        self.preview.set_brush_size(value)

    def _undo_stroke(self):
        if self.preview.undo_last_stroke():
            self._sync_edit_summary()
            self._toast_msg("Stroke undone")

    def _clear_mask_edits(self):
        self.preview.clear_mask_edits()
        self._sync_edit_summary()
        self._toast_msg("Mask edits cleared")

    def _sync_edit_summary(self):
        self.lbl_edit_summary.setText(self.preview.edit_summary())

    def _mask_controls(self):
        return self.preview.get_roi(), self.preview.get_mask_edits()

    # ── Preview ──
    def _preview_frame(self):
        if not self._input_path: return
        if is_video(self._input_path) and not self._has_ffmpeg(): return
        model_key = self._model_key()
        comp = self._get_compositing_params()
        roi, mask_edits = self._mask_controls()
        self.btn_preview.setEnabled(False); self.btn_preview.setText(_tr("status.previewing", "Previewing..."))
        self._preview_worker = PreviewFrameWorker(
            self._input_path, model_key, self.spin_res.value(),
            edge_softness=self.sl_edge.value(), mask_shift=self.sl_shift.value(),
            seek_pct=self.sl_scrub.value() / 100.0,
            invert_mask=comp['invert_mask'], spill_strength=comp['spill_strength'],
            spill_color=comp['spill_color'], shadow_strength=comp['shadow_strength'], clean_edges=comp['clean_edges'],
            bg_color=comp['bg_color'], bg_image_path=comp['bg_image_path'],
            roi=roi, mask_edits=mask_edits, gpu_device=self.spin_gpu.value(), chroma=self._active_chroma())
        self._preview_worker.status.connect(lambda s: self.lbl_status.setText(s))
        self._preview_worker.result.connect(self._preview_done)
        self._preview_worker.error.connect(self._preview_err)
        self._preview_worker.start()

    def _preview_done(self, orig, proc, mask_bw, mask_gray, mask_overlay, mask_metrics):
        self.preview.set_images(orig, proc, mask_bw, mask_gray, mask_overlay)
        self._update_mask_quality(mask_metrics)
        self.btn_preview.setEnabled(True); self.btn_preview.setText(_tr("btn.preview", "Preview"))
        self.lbl_status.setText(_tr("status.preview_ready", "Preview ready: drag divider to compare"))
        self._toast_msg(_tr("toast.preview_ready", "Preview ready: drag to compare"))

    def _preview_err(self, msg):
        self.btn_preview.setEnabled(True); self.btn_preview.setText(_tr("btn.preview", "Preview"))
        self.lbl_mask_quality.setText(_tr("mask_quality.placeholder", "Mask quality appears after preview"))
        self._log(f"Preview error: {msg}"); self._toast_msg("Preview failed")

    def _update_mask_quality(self, metrics):
        summary = format_mask_quality_summary(metrics or {})
        warnings = mask_quality_warning_texts(metrics or {})
        if warnings:
            warning_detail = _trf("mask_quality.warning_prefix", "WARN: {message}", message="; ".join(warnings))
            text = summary + "\n" + _trf("mask_quality.warning_count", "WARN: {count} issue(s) - see log", count=len(warnings))
            tooltip = summary + "\n" + warning_detail
        else:
            text = summary + "\n" + _tr("mask_quality.ok", "OK: no obvious mask quality warnings.")
            tooltip = text
        self.lbl_mask_quality.setText(text)
        self.lbl_mask_quality.setToolTip(tooltip)
        self.lbl_mask_quality.setAccessibleDescription(tooltip)
        self._log(_trf("log.mask_quality", "\nMask quality: {summary}", summary=summary))
        for warning in warnings:
            self._log(_trf("log.mask_quality_warning", "Mask quality warning: {message}", message=warning))
        if warnings:
            self._toast_msg(_tr("toast.mask_quality_warning", "Mask quality warnings - see preview"), 5000)

    def _preview_clip(self):
        preview_path = self._input_path
        if self._batch_jobs:
            preview_path = next((p for p in self._batch_jobs if is_video(p)), self._input_path)
        if not preview_path or not is_video(preview_path):
            return
        if not self._has_ffmpeg(): return
        model_key = self._model_key()
        fmt = self._current_format()
        preview_fmt = 'mp4' if fmt in ('png_seq', 'fg_alpha') else fmt
        comp = self._get_compositing_params()
        roi, mask_edits = self._mask_controls()
        preview_dir = tempfile.mkdtemp(prefix='alphacut_preview_clip_')
        out = os.path.join(preview_dir, f"preview{format_extension(preview_fmt)}")
        self.btn_quick_preview.setEnabled(False); self.btn_quick_preview.setText(_tr("status.rendering", "Rendering..."))
        self.progress_bar.setValue(0); self.lbl_status.setText(_tr("status.rendering_preview", "Rendering 10s preview..."))
        self._quick_preview_worker = QuickPreviewWorker(
            preview_path, out, model_key, preview_fmt, self.spin_res.value(),
            edge_softness=self.sl_edge.value(), mask_shift=self.sl_shift.value(),
            temporal_smooth=self.sl_temporal.value(), keep_audio=False,
            frame_skip=self.sl_frame_skip.value(), invert_mask=comp['invert_mask'],
            spill_strength=comp['spill_strength'], spill_color=comp['spill_color'],
            shadow_strength=comp['shadow_strength'], clean_edges=comp['clean_edges'], bg_color=comp['bg_color'],
            bg_image_path=comp['bg_image_path'], quality=self.sl_quality.value(),
            roi=roi, mask_edits=mask_edits, gpu_device=self.spin_gpu.value(), duration=10,
            chroma=self._active_chroma() if preview_path == self._input_path else None)
        self._quick_preview_worker.progress.connect(self.progress_bar.setValue)
        self._quick_preview_worker.status.connect(self.lbl_status.setText)
        self._quick_preview_worker.log.connect(self._log)
        self._quick_preview_worker.preview.connect(self.preview.set_frame)
        self._quick_preview_worker.finished.connect(self._preview_clip_done)
        self._quick_preview_worker.error.connect(self._preview_clip_err)
        self._quick_preview_worker.start()

    def _preview_clip_done(self, path):
        self.btn_quick_preview.setEnabled(True); self.btn_quick_preview.setText(_tr("btn.preview_10s", "Preview 10s"))
        self.progress_bar.setValue(100)
        self.lbl_status.setText(_trf("status.preview_clip_ready", "Preview clip ready: {file}", file=os.path.basename(path)))
        self._toast_msg(_tr("toast.preview_clip_ready", "Preview clip ready"), 5000)
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def _preview_clip_err(self, msg):
        self.btn_quick_preview.setEnabled(True); self.btn_quick_preview.setText(_tr("btn.preview_10s", "Preview 10s"))
        self._log(f"Preview clip error: {msg}")
        self.lbl_status.setText(_tr("status.preview_clip_failed", "Preview clip failed"))
        self._toast_msg(_tr("toast.preview_clip_failed", "Preview clip failed"))

    def _chroma_detected(self, result):
        """Handle chroma-key detection result."""
        self._chroma_result = result
        if result:
            color = result.get('color', 'green').capitalize()
            hint = f"Detected {color}-screen background. Chroma-key is faster & better for synthetic backgrounds."
            self.lbl_chroma_hint.setText(hint)
            self.lbl_chroma_hint.setVisible(True)
            self.chk_use_chroma.setVisible(True)
        else:
            self.lbl_chroma_hint.setVisible(False)
            self.chk_use_chroma.setVisible(False)

    def _active_chroma(self):
        """Return the detected screen when the user chose to key it, else None."""
        return self._chroma_result if self.chk_use_chroma.isChecked() else None

    # ── Processing ──
    def _start(self):
        if not self._input_path: return
        needs_ffmpeg = (
            (self._batch_jobs and any(is_video(p) for p in self._batch_jobs))
            or (not self._batch_jobs and not self._is_image)
        )
        if needs_ffmpeg and not self._has_ffmpeg(): return
        self._save_settings()
        model_key = self._model_key()
        fmt = self._current_format()
        pattern = self.combo_naming.currentText()

        if not (self._active_chroma() and not self._batch_jobs) and _model_needs_download(model_key):
            self._download_model_then_start(model_key, fmt, pattern)
            return

        self._dispatch_start(model_key, fmt, pattern)

    def _download_model_then_start(self, model_key, fmt, pattern):
        cfg = MODELS.get(model_key, {})
        dlg = QProgressDialog(f"Downloading {cfg.get('file', 'model')}...", "Cancel", 0, 100, self)
        dlg.setWindowTitle("Model Download")
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(True)
        dlg.setAutoReset(False)
        worker = ModelDownloadWorker(model_key, gpu_device=self.spin_gpu.value(), parent=self)
        def _on_progress(dl, tot):
            if tot > 0:
                dlg.setValue(dl * 100 // tot)
                dlg.setLabelText(f"Downloading {cfg.get('file', 'model')}... "
                                 f"{dl/(1024*1024):.1f}/{tot/(1024*1024):.1f} MB")
            else:
                dlg.setLabelText(f"Downloading... {dl/(1024*1024):.1f} MB")
        def _on_finished(path):
            dlg.close()
            self._log(f"Model downloaded: {os.path.basename(path)}")
            self._dispatch_start(model_key, fmt, pattern)
        def _on_error(msg):
            dlg.close()
            self._log(f"Download error: {msg}")
            self._toast_msg("Model download failed: see log")
        worker.progress.connect(_on_progress)
        worker.finished.connect(_on_finished)
        worker.error.connect(_on_error)
        dlg.canceled.connect(worker.cancel)
        self._model_dl_worker = worker
        worker.start()

    def _dispatch_start(self, model_key, fmt, pattern):
        if self._batch_jobs:
            self._start_batch(model_key, fmt, pattern)
        elif self._is_image:
            self._start_image(model_key)
        else:
            self._start_single(model_key, fmt, pattern)

    def _start_single(self, model_key, fmt, pattern):
        if fmt == 'png_seq':
            out = QFileDialog.getExistingDirectory(self, _tr("dialog.select_output_folder", "Select Output Folder"))
            if not out: return
        else:
            default = generate_output_name(self._input_path, pattern, model_key, fmt)
            ext = format_extension(fmt)
            out, _ = QFileDialog.getSaveFileName(self, _tr("dialog.save_output", "Save Output"), default, f"*{ext};;All (*)")
            if not out: return
        self._begin_processing()
        roi, mask_edits = self._mask_controls()
        
        comp = self._get_compositing_params()
        self._worker = ProcessingWorker(
            self._input_path, out, model_key, fmt, self.spin_res.value(),
            edge_softness=self.sl_edge.value(), mask_shift=self.sl_shift.value(),
            temporal_smooth=self.sl_temporal.value(), keep_audio=self.chk_audio.isChecked(),
            frame_skip=self.sl_frame_skip.value(),
            invert_mask=comp['invert_mask'], spill_strength=comp['spill_strength'],
            spill_color=comp['spill_color'], shadow_strength=comp['shadow_strength'], clean_edges=comp['clean_edges'],
            bg_color=comp['bg_color'], bg_image_path=comp['bg_image_path'],
            quality=self.sl_quality.value(), roi=roi, mask_edits=mask_edits,
            gpu_device=self.spin_gpu.value(),
            chroma=self._active_chroma())
        self._worker.progress.connect(self.progress_bar.setValue)
        self._worker.progress.connect(self._update_tray_progress)
        self._worker.frame_info.connect(lambda c, t: self.lbl_frame.setText(f"Frame {c} / {t}"))
        self._worker.status.connect(self.lbl_status.setText)
        self._worker.log.connect(self._log)
        self._worker.preview.connect(self.preview.set_frame)
        self._worker.memory_update.connect(self._update_memory_display)
        self._worker.finished.connect(self._done)
        self._worker.error.connect(self._err)
        self._worker.start()

    def _start_image(self, model_key):
        base = os.path.splitext(os.path.basename(self._input_path))[0]
        default = os.path.join(os.path.dirname(self._input_path), f"{base}_alphacut.png")
        out, _ = QFileDialog.getSaveFileName(self, _tr("dialog.save_output", "Save Output"), default, "PNG (*.png);;All (*)")
        if not out: return
        self._begin_processing()
        comp = self._get_compositing_params()
        roi, mask_edits = self._mask_controls()
        self._worker = ImageProcessWorker(
            self._input_path, out, model_key, self.spin_res.value(),
            edge_softness=self.sl_edge.value(), mask_shift=self.sl_shift.value(),
            invert_mask=comp['invert_mask'], spill_strength=comp['spill_strength'],
            spill_color=comp['spill_color'], shadow_strength=comp['shadow_strength'], clean_edges=comp['clean_edges'],
            bg_color=comp['bg_color'], bg_image_path=comp['bg_image_path'],
            roi=roi, mask_edits=mask_edits, gpu_device=self.spin_gpu.value())
        self._worker.progress.connect(self.progress_bar.setValue)
        self._worker.progress.connect(self._update_tray_progress)
        self._worker.status.connect(self.lbl_status.setText)
        self._worker.log.connect(self._log)
        self._worker.preview.connect(self.preview.set_frame)
        self._worker.finished.connect(self._done)
        self._worker.error.connect(self._err)
        self._worker.start()

    def _start_batch(self, model_key, fmt, pattern):
        out_dir = QFileDialog.getExistingDirectory(self, _tr("dialog.select_output_folder", "Select Output Folder"))
        if not out_dir: return
        comp = self._get_compositing_params()
        roi, mask_edits = self._mask_controls()
        jobs, taken = [], {os.path.normcase(os.path.abspath(path)) for path in self._batch_jobs}
        folders = getattr(self, '_batch_folders', {})
        for row, path in enumerate(self._batch_jobs):
            overrides = self._batch_job_settings.get(row, {})
            job_model = overrides.get('model_key') or model_key
            image_job = is_image(path)
            job_fmt = 'png' if image_job else (overrides.get('format') or fmt)
            out_name = generate_output_name(path, pattern, job_model, job_fmt)
            job_dir = os.path.normpath(os.path.join(out_dir, folders.get(path, '.')))
            os.makedirs(job_dir, exist_ok=True)
            out_path = unique_output(os.path.join(job_dir, os.path.basename(out_name)), taken)
            jobs.append({'input': path, 'output': out_path, 'model_key': job_model, 'format': job_fmt,
                         'type': 'image' if image_job else 'video',
                         'max_res': self.spin_res.value(), 'edge': self.sl_edge.value(),
                         'shift': self.sl_shift.value(), 'temporal': self.sl_temporal.value(),
                         'audio': self.chk_audio.isChecked(), 'frame_skip': self.sl_frame_skip.value(),
                         'quality': self.sl_quality.value(),
                         'roi': roi, 'mask_edits': mask_edits,
                         'gpu_device': self.spin_gpu.value(),
                         **comp})
        self._begin_processing()
        self._batch_start_time = time.time()
        self._batch_total = len(jobs)
        self._batch_worker = BatchWorker(jobs)
        self._batch_worker.record = FolderRecord(out_dir)
        self._batch_worker.job_started.connect(lambda i, n: self.job_table.update_status(i, "Processing..."))
        self._batch_worker.job_progress.connect(self.job_table.update_progress)
        self._batch_worker.job_progress.connect(lambda i, p: self.progress_bar.setValue(p))
        self._batch_worker.job_progress.connect(lambda i, p: self._update_tray_progress(p))
        self._batch_worker.job_status.connect(self._batch_status_with_eta)
        self._batch_worker.job_finished.connect(lambda i, p: (self.job_table.update_status(i, "Done"), self.job_table.update_output(i, p)))
        self._batch_worker.job_error.connect(self._batch_job_error)
        self._batch_worker.log.connect(self._log)
        self._batch_worker.preview.connect(self.preview.set_frame)
        self._batch_worker.all_done.connect(self._batch_done)
        self._batch_worker.start()

    def _batch_job_error(self, idx, message):
        self.job_table.update_error(idx, message)
        self._log(f"\nBatch job {idx + 1} error:\n{message}")

    def _begin_processing(self):
        self.btn_start.setEnabled(False); self.btn_preview.setEnabled(False); self.btn_quick_preview.setEnabled(False)
        self.btn_benchmark.setEnabled(False); self.btn_cancel.setVisible(True)
        self.progress_bar.setValue(0); self._start_glow()
        self.lbl_status.setText(_tr("status.starting", "Starting...")); self.lbl_frame.setText("")
        self.btn_copy_path.setVisible(False); self.btn_open_folder.setVisible(False); self.btn_drag_out.setVisible(False)
        if self._tray: self._tray.show(); self._tray.setToolTip(_trf("tray.processing", "{app}: Processing...", app=APP_NAME))

    def _cancel(self):
        for w in [self._worker, self._batch_worker, self._preview_worker, self._quick_preview_worker, self._chroma_detect_worker, self._thumbnail_loader, self._model_dl_worker]:
            if w and w.isRunning(): w.cancel(); w.quit(); w.wait(5000)
        self._reset(); self.lbl_status.setText(_tr("status.cancelled", "Cancelled")); self._toast_msg(_tr("toast.cancelled", "Cancelled"))

    def _done(self, path):
        self._reset(); self._last_output = path
        self.lbl_status.setText(_trf("status.done_file", "Done: {file}", file=os.path.basename(path)))
        self._log(_trf("log.output", "\nOutput: {path}", path=path)); self._toast_msg(_trf("toast.done_file", "Done: {file}", file=os.path.basename(path)), 5000)
        self.btn_copy_path.setVisible(True); self.btn_open_folder.setVisible(True); self.btn_drag_out.setVisible(True); self.btn_drag_out.set_file(self._last_output)
        if self._tray and self._tray.isVisible():
            self._tray.showMessage(APP_NAME, _trf("toast.done_file", "Done: {file}", file=os.path.basename(path)), QSystemTrayIcon.MessageIcon.Information, 5000)

    def _batch_status_with_eta(self, idx, status_text):
        elapsed = time.time() - self._batch_start_time
        if idx > 0 and elapsed > 0:
            avg_per_job = elapsed / idx
            remaining = (self._batch_total - idx) * avg_per_job
            eta = _ftime(remaining)
            self.lbl_status.setText(f"[{idx+1}/{self._batch_total}] {status_text} | ETA {eta}")
        else:
            self.lbl_status.setText(f"[{idx+1}/{self._batch_total}] {status_text}")

    def _batch_done(self, completed, total):
        self._reset()
        self.lbl_status.setText(f"Batch complete: {completed}/{total}")
        self._toast_msg(_trf("toast.batch_done", "Batch done: {completed}/{total} files", completed=completed, total=total), 5000)
        self.btn_start.setText(_tr("btn.start", "Start Processing"))
        if self._tray and self._tray.isVisible():
            self._tray.showMessage(APP_NAME, _trf("toast.batch_complete", "Batch complete: {completed}/{total}", completed=completed, total=total), QSystemTrayIcon.MessageIcon.Information, 5000)

    def _err(self, msg):
        self._reset(); self.lbl_status.setText(_tr("status.error", "Error"))
        self._log(f"\nERROR:\n{msg}")
        self._toast_msg(_trf("toast.failed", "Failed: {reason}", reason=_batch_error_summary(msg)), 5000)

    def _reset(self):
        has_video = bool(self._batch_jobs and any(is_video(p) for p in self._batch_jobs))
        self.btn_start.setEnabled(True); self.btn_preview.setEnabled(True)
        self.btn_quick_preview.setEnabled((not self._batch_jobs and not self._is_image) or has_video)
        self.btn_benchmark.setEnabled((not self._batch_jobs and not self._is_image) or has_video)
        self.btn_cancel.setVisible(False); self._stop_glow()
        if self._tray: self._tray.hide()
        if self._batch_jobs: self.btn_start.setText(_trf("btn.start_batch", "Start Batch ({count})", count=len(self._batch_jobs)))
        else: self.btn_start.setText(_tr("btn.start", "Start Processing"))

    def _copy_path(self):
        if self._last_output:
            QApplication.clipboard().setText(self._last_output)
            self._toast_msg("Path copied to clipboard")

    def _open_folder(self):
        if self._last_output: reveal_in_explorer(self._last_output)

    def closeEvent(self, event):
        self._save_settings(); self._stop_glow()
        if self._tray: self._tray.hide()
        # Cancel all workers first, then wait (parallel cancel, sequential wait)
        workers = [self._worker, self._batch_worker, self._preview_worker, self._quick_preview_worker, self._benchmark_worker,
                   self._model_dl_worker, self._encoder_trial, self._update_checker]
        for w in workers:
            if w and w.isRunning() and hasattr(w, 'cancel'): w.cancel()
        for w in workers:
            if w and w.isRunning():
                w.quit(); w.wait(1500)
        event.accept()


# ═══════════════════════════════════════════════════════════════════════════════
# CLI MODE
# ═══════════════════════════════════════════════════════════════════════════════
def _cli_process_image(inp, out, model_key, args, bg_color, log_fn=print):
    """Process a single image in CLI mode."""
    if not out.lower().endswith('.png'):
        out = os.path.splitext(out)[0] + '.png'
    log_fn(f"\nProcessing image: {inp}")
    log_fn(f"  Model: {model_key}")
    log_fn(f"  Output: {out}")
    try:
        img = open_image(inp)
        bg_image = open_background(args.bg_image)
        w, h = img.size
        log_fn(f"  Size: {w}x{h}")
        if args.max_res > 0 and max(w, h) > args.max_res:
            ratio = args.max_res / max(w, h)
            img = img.resize((int(w * ratio), int(h * ratio)), Image.Resampling.LANCZOS)
            log_fn(f"  Scaled to {img.size[0]}x{img.size[1]}")
        engine = get_engine(model_key, log_fn=log_fn, gpu_device=args.gpu_device)
        mask = engine.predict_mask(img)
        if args.edge > 0 or args.shift != 0:
            mask = engine.refine_mask(mask, args.edge, args.shift, 0)
        result, _ = AlphaCutEngine.render(img, mask, args.shadow, args.invert, args.spill,
                                          args.spill_color, bg_color, bg_image, clean_edges=args.clean_edges)
        result.save(out, 'PNG')
        if not os.path.isfile(out):
            return {"ok": False, "output": out, "error": "No output produced."}
        log_fn(f"  Done: {out} ({os.path.getsize(out)/(1024*1024):.1f} MB)")
        return {"ok": True, "output": out}
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        log_fn(f"  ERROR: {msg}")
        return {"ok": False, "output": out, "error": msg}


def _json_line(obj):
    """Print a single JSON object as one line to stdout."""
    print(json.dumps(obj, ensure_ascii=False), flush=True)

def _resolve_model(requested):
    """Prefer a full model name, then accept only an unambiguous partial label."""
    query = str(requested).strip().casefold()
    for label, config in MODELS.items():
        name = label.split('(', 1)[0].strip().casefold()
        filename = os.path.splitext(os.path.basename(config['file']))[0].casefold()
        if query in (label.casefold(), name, filename):
            return label
    matches = [label for label in MODELS if query and query in label.casefold()]
    if len(matches) == 1:
        return matches[0]
    if matches:
        raise ValueError(f"Ambiguous model: {requested}. Choose: {', '.join(matches)}")
    raise ValueError(f"Unknown model: {requested}. Options: {', '.join(MODELS)}")


def run_cli(args):
    """Headless CLI processing."""
    if _HAS_QT:
        from PyQt6.QtCore import QCoreApplication
        cli_app = QCoreApplication.instance() or QCoreApplication(sys.argv)

    use_json = getattr(args, 'json', False)
    completed = 0
    failed = 0
    skipped = 0

    def _out(msg):
        if use_json: _json_line({"type": "log", "message": msg})
        else: print(msg)

    def _status(s):
        if use_json: _json_line({"type": "status", "message": s})
        else: print(f"  {s}")

    def _progress(p):
        if use_json: _json_line({"type": "progress", "percent": p})
        elif p % 10 == 0: print(f"  {p}%", end='\r')

    def _error(msg, input_path=None, output_path=None):
        nonlocal failed
        failed += 1
        event = {"type": "error", "message": str(msg)}
        if input_path is not None:
            event["input"] = input_path
        if output_path is not None:
            event["output"] = output_path
        if use_json:
            _json_line(event)
        else:
            print(f"ERROR: {msg}")

    def _done(input_path, output_path):
        nonlocal completed
        completed += 1
        if not use_json:
            return
        event = {"type": "done", "input": input_path, "output": output_path}
        if os.path.isfile(output_path):
            event["size_mb"] = round(os.path.getsize(output_path) / (1024 * 1024), 1)
        _json_line(event)

    def _finish():
        if failed:
            if use_json:
                _json_line({"type": "failed", "processed": completed, "failed": failed})
            else:
                print(f"Failed: {failed} error(s), {completed} completed.")
            sys.exit(1)
        if use_json:
            _json_line({"type": "complete", "processed": completed, "failed": 0, **({"skipped": skipped} if skipped else {})})
        else:
            print(f"Done. {skipped} finished earlier and skipped." if skipped else "Done.")

    try:
        model_key = _resolve_model(args.model)
    except ValueError as error:
        _error(error)
        _finish()
    fmt = args.format
    if fmt not in ALL_OUTPUT_FORMAT_VALUES:
        _error(f"Unknown format: {fmt}. Options: {', '.join(ALL_OUTPUT_FORMAT_VALUES)}")
        _finish()

    # Parse bg_color once
    bg_color = None
    try:
        bg_color = parse_bg_color(args.bg_color)
    except ValueError as error:
        _error(str(error))
        _finish()

    jobs = {}  # source -> (output, the record of the folder it belongs to)
    for inp in args.input:
        if args.fps:
            try:
                inp = open_sequence(inp, args.fps)
            except JobError as error:
                _error(str(error), input_path=inp)
                continue
        if not os.path.isdir(inp):
            jobs[inp] = args.output or generate_output_name(inp, "{name}_alphacut", model_key, 'png' if is_image(inp) else fmt), None
            continue
        top = os.path.abspath(inp)
        out_dir = os.path.abspath(args.output) if args.output else top + '_alphacut'
        if args.output and len(args.input) > 1:
            out_dir = os.path.join(out_dir, os.path.basename(top))
        files, record = media_files(top, skip=[out_dir]), FolderRecord(out_dir)
        if not files:
            _error(f"No videos or images in {inp}", input_path=inp)
        for path in files:
            name = generate_output_name(path, "{name}_alphacut", model_key, 'png' if is_image(path) else fmt)
            jobs[path] = os.path.join(out_dir, os.path.relpath(name, top)), record

    settings = {'model': model_key, 'bg_color': bg_color, **{name: getattr(args, name) for name in (
        'format', 'quality', 'max_res', 'edge', 'shift', 'temporal', 'frame_skip', 'invert', 'spill', 'spill_color', 'shadow',
        'clean_edges', 'bg_image', 'audio', 'chroma_key')}}
    taken = set()
    for inp, (out, record) in jobs.items():
        if not source_exists(inp):
            _error(f"File not found: {inp}", input_path=inp)
            continue
        if not is_image(inp) and not find_ffmpeg():
            _error("FFmpeg not found - required for video processing.", input_path=inp)
            continue
        out = planned = unique_output(out, taken)
        if record and (earlier := record.finished(inp, out, settings)):
            skipped += 1
            if use_json: _json_line({"type": "skipped", "input": inp, "output": earlier})
            else: print(f"Already finished: {inp}")
            continue
        if os.path.exists(out) and not args.overwrite and not (record and record.interrupted(out)):
            _error(f"Output exists: {out} (use -y to overwrite)", input_path=inp, output_path=out)
            continue
        if record:
            os.makedirs(os.path.dirname(out), exist_ok=True)
            record.save(inp, out, settings)

        if is_image(inp):
            if use_json: _json_line({"type": "start", "input": inp, "output": out, "model": model_key})
            result = _cli_process_image(inp, out, model_key, args, bg_color, log_fn=_out)
            out = result.get("output", out)
            if result.get("ok") and os.path.isfile(out):
                if record: record.save(inp, planned, settings, out)
                _done(inp, out)
            else:
                _error(result.get("error") or "No output produced.", input_path=inp, output_path=out)
            continue

        info = get_video_info(inp)
        if use_json:
            _json_line({"type": "start", "input": inp, "output": out, "model": model_key, "format": fmt})
        else:
            print(f"\nProcessing: {inp}")
            print(f"  Model: {model_key}")
            print(f"  Format: {fmt}")
            print(f"  Output: {out}")

        # Auto-detect or use --chroma-key flag
        chroma_result = None
        if args.chroma_key:
            chroma_result = detect_chroma_background(inp)
            if chroma_result:
                _out(f"Chroma-key detected: {chroma_result['color']}-screen")
            else:
                _out(f"--chroma-key set but no solid background detected; using AI")

        if not info:
            _error(f"Cannot read video: {inp}", input_path=inp, output_path=out)
            continue
        # Use processing worker synchronously
        worker = ProcessingWorker(
            inp, out, model_key, fmt, args.max_res,
            edge_softness=args.edge, mask_shift=args.shift,
            temporal_smooth=args.temporal, keep_audio=args.audio,
            frame_skip=args.frame_skip, invert_mask=args.invert,
            spill_strength=args.spill, spill_color=args.spill_color,
            shadow_strength=args.shadow, clean_edges=args.clean_edges, bg_color=bg_color,
            bg_image_path=args.bg_image, quality=args.quality,
            gpu_device=args.gpu_device,
            allow_large_animation=args.allow_large_animation, chroma=chroma_result)
        worker.log.connect(_out)
        worker.status.connect(_status)
        worker.progress.connect(_progress)
        worker_errors = []
        finished_paths = []
        worker.error.connect(lambda msg: worker_errors.append(str(msg)))
        worker.finished.connect(lambda path: finished_paths.append(path))
        worker.run()
        if not use_json: print()
        finished_out = finished_paths[-1] if finished_paths else None
        if worker_errors:
            _error(worker_errors[-1], input_path=inp, output_path=out)
        elif finished_out and (os.path.isfile(finished_out) or os.path.isdir(finished_out)):
            if record: record.save(inp, planned, settings, finished_out)
            _done(inp, finished_out)
        else:
            _error("No output produced.", input_path=inp, output_path=out)

    _finish()


def run_watch_folder(args):
    """Poll a local folder and process stable media files through run_cli."""
    use_json = getattr(args, 'json', False)
    if getattr(args, 'input', None):
        _watch_event(use_json, 'error', message='--watch-folder cannot be combined with --input')
        sys.exit(2)

    watch_folder = os.path.abspath(args.watch_folder)
    if not os.path.isdir(watch_folder):
        _watch_event(use_json, 'error', message=f'Watch folder not found: {watch_folder}')
        sys.exit(1)

    output_dir = os.path.abspath(args.watch_output or os.path.join(watch_folder, 'alphacut_out'))
    os.makedirs(output_dir, exist_ok=True)

    try:
        preset_options = _load_watch_preset(args.watch_preset)
    except Exception as e:
        _watch_event(use_json, 'error', message=str(e))
        sys.exit(1)

    state_path = os.path.abspath(args.watch_state or os.path.join(output_dir, WATCH_STATE_FILENAME))
    state = _watch_load_state(state_path)
    processed_signatures = set(state.get('processed', []))
    pending = {}
    retry_after = {}
    processed_count = 0
    failed_count = 0
    outputs, taken = {}, set()

    _watch_event(
        use_json, 'watch_start',
        folder=watch_folder,
        output=output_dir,
        preset=args.watch_preset or '',
        once=bool(args.watch_once),
    )

    while True:
        now = time.monotonic()
        candidates = _watch_scan_candidates(watch_folder, output_dir, args.recursive)
        active_candidates = 0

        for path in candidates:
            try:
                signature = _watch_file_signature(path)
            except OSError:
                continue
            signature_key = _watch_signature_key(path, signature)
            if signature_key in processed_signatures:
                pending.pop(path, None)
                continue
            if retry_after.get(path, 0) > now:
                active_candidates += 1
                continue
            active_candidates += 1
            try:
                if not _watch_candidate_ready(path, pending, now, args.watch_stable_seconds):
                    continue
            except OSError:
                continue

            cli_args = _watch_build_cli_args(args, path, output_dir, preset_options)
            if outputs.get(path, ('',))[0] != cli_args.output:
                outputs[path] = (cli_args.output, unique_output(cli_args.output, taken))
            cli_args.output = outputs[path][1]
            _watch_event(use_json, 'watch_process_start', input=path, output=cli_args.output)
            exit_code = 0
            try:
                run_cli(cli_args)
            except SystemExit as e:
                try:
                    exit_code = int(e.code or 0)
                except (TypeError, ValueError):
                    exit_code = 1
            except Exception as e:
                exit_code = 1
                _watch_event(use_json, 'error', input=path, output=cli_args.output,
                             message=f'{type(e).__name__}: {e}')

            if exit_code == 0:
                processed_count += 1
                processed_signatures.add(signature_key)
                pending.pop(path, None)
                retry_after.pop(path, None)
                _watch_save_state(state_path, processed_signatures)
                _watch_event(use_json, 'watch_process_done', input=path, output=cli_args.output)
            else:
                failed_count += 1
                retry_after[path] = time.monotonic() + max(1.0, float(args.watch_retry_seconds))
                _watch_event(use_json, 'watch_process_failed', input=path,
                             output=cli_args.output, exit_code=exit_code)

        if args.watch_once:
            if processed_count or failed_count or active_candidates == 0:
                _watch_event(use_json, 'watch_complete',
                             processed=processed_count, failed=failed_count)
                if failed_count:
                    sys.exit(1)
                return

        time.sleep(max(0.2, float(args.watch_interval)))


# ═══════════════════════════════════════════════════════════════════════════════
# PIPE MODE: raw RGBA to stdout for FFmpeg/scriptable pipelines
# ═══════════════════════════════════════════════════════════════════════════════
def _open_pipe_decoder(cmd):
    """Open FFmpeg for pipe mode. Its messages go straight to our stderr, so no pipe can fill up and block."""
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, creationflags=_SUBPROCESS_FLAGS)


def run_pipe(args):
    """Stream raw RGBA frames to stdout for piping into FFmpeg or other tools.

    Usage example:
      python AlphaCut.py -i video.mp4 --pipe 2>nul | ^
        ffmpeg -f rawvideo -pix_fmt rgba -s 1920x1080 -r 30 -i - ^
        -c:v libvpx-vp9 -pix_fmt yuva420p output.webm
    """
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        print("ERROR: FFmpeg not found.", file=sys.stderr); sys.exit(1)
    if len(args.input) != 1:
        print("ERROR: --pipe mode supports exactly one input file.", file=sys.stderr); sys.exit(1)
    inp = args.input[0]
    if args.fps:
        try:
            inp = open_sequence(inp, args.fps)
        except JobError as error:
            print(f"ERROR: {error}", file=sys.stderr); sys.exit(1)
    if not source_exists(inp):
        print(f"ERROR: File not found: {inp}", file=sys.stderr); sys.exit(1)

    info = get_video_info(inp)
    if not info:
        print("ERROR: Cannot read video.", file=sys.stderr); sys.exit(1)

    w, h = info['width'], info['height']
    fps = info['fps']
    sw, sh = scaled_size(w, h, args.max_res)

    try:
        model_key = _resolve_model(args.model)
    except ValueError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)

    try:
        bg_color = parse_bg_color(args.bg_color)
        bg_image = open_background(args.bg_image)
    except (ValueError, JobError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
    if bg_image:
        bg_image = bg_image.resize((sw, sh), Image.Resampling.LANCZOS)

    print(f"PIPE: {sw}x{sh} @ {fps}fps | model={model_key.split('(')[0].strip()}", file=sys.stderr)
    print(f"PIPE_HEADER: {sw} {sh} {fps}", file=sys.stderr)
    if hdr_note(info):
        print(hdr_note(info), file=sys.stderr)

    engine = get_engine(model_key, log_fn=lambda m: print(m, file=sys.stderr),
                        gpu_device=args.gpu_device)
    engine.reset_temporal()

    cmd = [ffmpeg, '-nostdin', '-v', 'error', *input_args(inp), '-r', str(fps), *decode_filter_args(info, args.max_res)]
    cmd += ['-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1']

    proc = _open_pipe_decoder(cmd)
    frame_size = sw * sh * 3
    stdout_bin = sys.stdout.buffer
    frame_num = 0
    broken = False

    try:
        while True:
            raw = proc.stdout.read(frame_size)
            if len(raw) < frame_size:
                broken = bool(proc.wait())
                break
            img = Image.frombytes('RGB', (sw, sh), raw)
            mask = engine.predict_mask(img)
            if args.edge > 0 or args.shift != 0 or args.temporal > 0:
                mask = engine.refine_mask(mask, args.edge, args.shift, args.temporal)
            result, _ = AlphaCutEngine.render(img, mask, args.shadow, args.invert, args.spill,
                                              args.spill_color, bg_color, bg_image, clean_edges=args.clean_edges)
            stdout_bin.write(result.tobytes())
            frame_num += 1
            if frame_num % 30 == 0:
                print(f"PIPE: frame {frame_num}", file=sys.stderr)
    except BrokenPipeError:
        pass
    finally:
        proc.terminate()
        proc.wait()

    if broken:
        print(f"ERROR: FFmpeg could not read the whole video. {frame_num} frames were written.", file=sys.stderr)
        sys.exit(1)
    print(f"PIPE: done: {frame_num} frames", file=sys.stderr)


# ═══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════
def build_parser():
    def destination_format(name):
        if name not in DESTINATIONS:
            raise argparse.ArgumentTypeError(f"unknown program '{name}' (choose from {', '.join(DESTINATIONS)})")
        return DESTINATIONS[name][1]

    parser = argparse.ArgumentParser(
        prog='AlphaCut', description='AI Video Background Removal',
        epilog='Run without arguments for GUI mode.')
    parser.add_argument('--input', '-i', nargs='+',
                        help='Videos, images or folders. A folder is processed with everything below it, and a second run '
                             'skips what is finished')
    parser.add_argument('--fps', type=float, default=0,
                        help='Read numbered images as one video at this frame rate. The input is any one frame or their folder')
    parser.add_argument('--output', '-o', help='Output file, or output folder when the input is a folder')
    parser.add_argument('--model', '-m', default='u2net_human_seg', help='Model name (partial match)')
    parser.add_argument('--format', '-f', default='mp4', choices=list(ALL_OUTPUT_FORMAT_VALUES), help='Output format')
    parser.add_argument('--for', dest='format', type=destination_format, default=argparse.SUPPRESS, metavar='PROGRAM',
                        help='Pick the format for a program instead: ' + ', '.join(DESTINATIONS))
    parser.add_argument('--quality', '-q', type=int, default=70, help='Output quality 0-100 (0=smallest, 100=best)')
    parser.add_argument('--max-res', type=int, default=0, help='Max resolution (0=original)')
    parser.add_argument('--edge', type=int, default=0, help='Edge softness (0-100)')
    parser.add_argument('--shift', type=int, default=0, help='Mask shift (-20 to +20)')
    parser.add_argument('--temporal', type=int, default=0, help='Temporal smoothing (0-7)')
    parser.add_argument('--frame-skip', type=int, default=1, help='Process every Nth frame (1=all)')
    parser.add_argument('--invert', action='store_true', help='Invert mask (remove subject)')
    parser.add_argument('--spill', type=int, default=0, help='Spill suppression strength (0-100)')
    parser.add_argument('--spill-color', default='green', choices=['green', 'blue', 'red'],
                        help='Spill color to suppress')
    parser.add_argument('--shadow', type=int, default=0, help='Shadow preservation strength (0-100)')
    parser.add_argument('--clean-edges', action='store_true',
                        help="Take the old background's color out of hair and other soft edges")
    parser.add_argument('--bg-color', help='Background color as R,G,B (e.g. 0,255,0)')
    parser.add_argument('--bg-image', help='Background image file path')
    parser.add_argument('--no-audio', action='store_true', help='Strip audio')
    parser.add_argument('-y', '--overwrite', action='store_true', help='Overwrite output without confirmation')
    parser.add_argument('--gpu-device', type=int, default=-1,
                        help='GPU device index for inference (-1=auto, 0=first GPU, etc.)')
    parser.add_argument('--allow-large-animation', action='store_true',
                        help='Allow animated WebP/GIF exports above the RAM safety estimate')
    parser.add_argument('--chroma-key', action='store_true', help='Key out a green or blue screen by color instead of using AI')
    parser.add_argument('--pipe', action='store_true',
                        help='Pipe raw RGBA frames to stdout (for FFmpeg stdin pipelines). '
                             'Prints frame dimensions to stderr, then streams WxHx4 bytes per frame.')
    parser.add_argument('--json', action='store_true',
                        help='Output machine-readable JSON lines (one JSON object per event)')
    parser.add_argument('--watch-folder',
                        help='Poll a local folder and process stable video/image files as they arrive')
    parser.add_argument('--watch-output',
                        help='Output directory for watch-folder jobs (default: <watch-folder>/alphacut_out)')
    parser.add_argument('--watch-preset',
                        help='Preset JSON path or saved GUI preset name to apply to watch-folder jobs')
    parser.add_argument('--watch-output-pattern', default='{name}_alphacut',
                        help='Output naming pattern for watch-folder jobs')
    parser.add_argument('--recursive', action='store_true',
                        help='With --watch-folder, include subfolders and keep their structure in the output')
    parser.add_argument('--watch-interval', type=float, default=2.0,
                        help='Seconds between watch-folder scans')
    parser.add_argument('--watch-stable-seconds', type=float, default=2.0,
                        help='Seconds a file size/mtime must remain unchanged before processing')
    parser.add_argument('--watch-retry-seconds', type=float, default=30.0,
                        help='Seconds before retrying a failed watch-folder job')
    parser.add_argument('--watch-state',
                        help='Watch-folder state JSON path (default: <watch-output>/.alphacut-watch-state.json)')
    parser.add_argument('--watch-once', action='store_true',
                        help='Process currently stable watch-folder files, then exit')
    parser.add_argument('--runtime-info', action='store_true',
                        help='Print ONNX Runtime provider diagnostics and install profile guidance')
    parser.add_argument('--review-dir', help=argparse.SUPPRESS)
    parser.add_argument('--review-input', help=argparse.SUPPRESS)
    parser.add_argument('--version', action='version', version=f'AlphaCut v{__version__}')
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.audio = not args.no_audio
    if bool(args.review_dir) != bool(args.review_input):
        parser.error('--review-dir and --review-input must be supplied together')
    if args.review_dir and (args.input or args.watch_folder or args.pipe):
        parser.error('Release review cannot be combined with processing modes')
    if args.pipe and not args.input:
        parser.error('--pipe needs --input')
    global _CLI_MODE
    _CLI_MODE = _CLI_MODE or bool(args.input or args.watch_folder)  # short forms such as -iclip.mp4

    if args.runtime_info:
        print(_format_runtime_diagnostics(include_notes=True))
        return

    if args.watch_folder:
        run_watch_folder(args)
        return
    if args.input and args.pipe:
        run_pipe(args)
        return
    if args.input:
        run_cli(args)
        return

    if not _HAS_QT:
        print("ERROR: PyQt6 is required for GUI mode. Install with: pip install PyQt6")
        print("For CLI mode, use: python AlphaCut.py -i video.mp4 -f webm")
        sys.exit(1)

    if args.review_dir:
        os.environ['QT_QPA_PLATFORM'] = 'offscreen'
        if sys.platform == 'win32':
            import ctypes
            ctypes.windll.user32.SetProcessDPIAware()
    app = QApplication(sys.argv)
    app.setStyle('Fusion'); app.setStyleSheet(DARK_STYLE); app.setWindowIcon(get_app_icon())
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor(13, 15, 20))
    pal.setColor(QPalette.ColorRole.WindowText, QColor(200, 204, 212))
    pal.setColor(QPalette.ColorRole.Base, QColor(10, 12, 16))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor(19, 22, 29))
    pal.setColor(QPalette.ColorRole.Text, QColor(200, 204, 212))
    pal.setColor(QPalette.ColorRole.Button, QColor(19, 22, 29))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor(200, 204, 212))
    pal.setColor(QPalette.ColorRole.Highlight, QColor(108, 92, 231))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor(255, 255, 255))
    app.setPalette(pal)
    if args.review_dir:
        from alphacut_review import run_review
        run_review(sys.modules[__name__], app, args.review_input, args.review_dir)
        return
    win = AlphaCutWindow(); win.show()
    sys.exit(app.exec())

if __name__ == '__main__':
    main()
