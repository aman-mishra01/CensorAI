# importing modules
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageFilter, ImageOps
from PySide6.QtCore import (
    QAbstractTableModel, QCoreApplication, QModelIndex, QObject, QSortFilterProxyModel, Qt, QThread,
    QTimer, Signal,
)
from PySide6.QtGui import QBrush, QColor, QImage, QKeySequence, QPalette, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication, QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox,
    QFileDialog, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel,
    QLineEdit, QMainWindow, QMessageBox, QProgressBar, QPushButton, QSplitter,
    QTableView, QVBoxLayout, QWidget,
)

# settings
EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
VIDEO_EXTS = (".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm")
MEDIA_EXTS = EXTS + VIDEO_EXTS
TMP_TAG = ".censorai-tmp"
APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_DIR, "safe_unsafe_model_v2.keras")
TFLITE_PATH = os.path.join(APP_DIR, "safe_unsafe_model_v2.tflite")   # small model used on github
DEFAULT_THRESHOLD = 0.55
BLUR_RADIUS = 25
BATCH_SIZE = 32
WORKERS = max(2, min(8, (os.cpu_count() or 4)))

# body parts that yolo will blur
INTIMATE_PARTS = {
    "FEMALE_BREAST_EXPOSED", "FEMALE_GENITALIA_EXPOSED", "MALE_GENITALIA_EXPOSED",
    "BUTTOCKS_EXPOSED", "ANUS_EXPOSED", "FEMALE_GENITALIA_COVERED", "FEMALE_BREAST_COVERED",
}
FACE_PARTS = {"FACE_FEMALE", "FACE_MALE"}
REGION_MIN_SCORE = 0.20
REGION_PAD = 0.30
DETECT_SIZES = (320, 640)

# video settings
VIDEO_SAMPLE_FPS = 2
FFMPEG = shutil.which("ffmpeg")

# usb and folder monitor settings
USB_MOUNT_WAIT = 15
WATCH_DEBOUNCE_MS = 1500
INCLUDE_SUBFOLDERS = True

# background service settings
CONFIG_DIR = os.environ.get("CENSORAI_CONFIG_DIR", os.path.expanduser("~/.config/censorai"))
CONFIG_PATH = os.path.join(CONFIG_DIR, "config.json")
GUI_PID_PATH = os.path.join(CONFIG_DIR, "gui.pid")
SERVICE_NAME = "censorai.service"
UNIT_PATH = os.path.expanduser(f"~/.config/systemd/user/{SERVICE_NAME}")

# colours of the window
NAVY, NAVY_2, ORANGE, ORANGE_2 = "#0B2545", "#13315C", "#D9381E", "#B82E17"
BG, CARD, BORDER, MUTED, TEXT = "#F3F5F9", "#FFFFFF", "#E2E8F0", "#64748B", "#1E293B"
RED, GREEN, AMBER = "#DC2626", "#16A34A", "#D97706"

# allow big photos
Image.MAX_IMAGE_PIXELS = None


# check if file is image or video
def is_media(name):
    name = name.lower()
    return name.endswith(MEDIA_EXTS) and TMP_TAG not in name


def is_video(path):
    return path.lower().endswith(VIDEO_EXTS)


# find all images and videos in the folder
def find_images(folder, recursive):
    paths = []
    if recursive:
        for root, _dirs, files in os.walk(folder):
            paths += [os.path.join(root, f) for f in files if is_media(f)]
    else:
        with os.scandir(folder) as it:
            paths = [e.path for e in it if e.is_file() and is_media(e.name)]
    return sorted(paths)


# creating the input for the model (resize to 160x160)
def load_for_model(path, size):
    import numpy as np
    with Image.open(path) as im:
        im.draft("RGB", (size[0] * 2, size[1] * 2))
        im = ImageOps.exif_transpose(im).convert("RGB").resize(size, Image.BILINEAR)
    return np.asarray(im, dtype="float32")


# tflite model (smaller copy of the keras model)
class TFLiteModel:
    def __init__(self, path):
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            import tensorflow as tf
            Interpreter = tf.lite.Interpreter
        self.interp = Interpreter(model_path=path, num_threads=WORKERS)
        self.inp = self.interp.get_input_details()[0]
        self.out = self.interp.get_output_details()[0]
        self.input_shape = tuple(self.inp["shape"])
        self.lock = threading.Lock()

    def predict(self, batch):
        with self.lock:
            self.interp.resize_tensor_input(self.inp["index"], batch.shape)
            self.interp.allocate_tensors()
            self.interp.set_tensor(self.inp["index"], batch.astype("float32"))
            self.interp.invoke()
            return self.interp.get_tensor(self.out["index"])


# model prediction (normal + mirror image average)
def keras_scores(model, batch):
    if isinstance(model, TFLiteModel):
        run = model.predict
    else:
        run = lambda b: model(b, training=False).numpy()
    p1 = run(batch)[:, 0]
    p2 = run(batch[:, :, ::-1, :])[:, 0]
    return (p1 + p2) / 2


# yolo detector at 320 and 640 size
class MultiScaleDetector:

    def __init__(self, sizes=DETECT_SIZES):
        from nudenet import NudeDetector
        self.detectors = [NudeDetector(inference_resolution=r) for r in sizes]

    def detect(self, bgr):
        return [d for det in self.detectors for d in det.detect(bgr)]


# loading the yolo model
def load_detector():
    return MultiScaleDetector()


# make the box a little bigger
def pad_box(box, width, height, pad=REGION_PAD):
    x, y, w, h = box
    px, py = w * pad, h * pad
    x0, y0 = max(0, int(x - px)), max(0, int(y - py))
    x1, y1 = min(width, int(x + w + px)), min(height, int(y + h + py))
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


# find the parts to blur (body box + faces)
def detect_regions(detector, bgr):
    h, w = bgr.shape[:2]
    faces, parts = [], []
    for det in detector.detect(bgr):
        if det["score"] < REGION_MIN_SCORE:
            continue
        b = pad_box(det["box"], w, h)
        if b is None:
            continue
        if det["class"] in INTIMATE_PARTS:
            parts.append(b)
        elif det["class"] in FACE_PARTS:
            faces.append(b)
    if not parts:
        return []
    body = (min(b[0] for b in parts), min(b[1] for b in parts),
            max(b[2] for b in parts), max(b[3] for b in parts))
    return [body] + faces


# check again after blur
def still_visible(detector, img):
    import numpy as np
    bgr = np.ascontiguousarray(np.asarray(img)[:, :, ::-1])
    h, w = bgr.shape[:2]
    out = []
    for det in detector.detect(bgr):
        if det["score"] >= REGION_MIN_SCORE and det["class"] in INTIMATE_PARTS | FACE_PARTS:
            b = pad_box(det["box"], w, h)
            if b:
                out.append(b)
    return out


# blur strength depends on size
def strong_radius(width, height, radius=BLUR_RADIUS):
    return max(radius, min(width, height) / 8)


# blur one region of the image
def censor_pil_region(img, box, radius):
    region = img.crop(box)
    rw, rh = region.size
    k = max(1, min(rw, rh) // 6)
    small = region.resize((max(1, rw // k), max(1, rh // k)), Image.BILINEAR)
    region = small.resize((rw, rh), Image.NEAREST)
    region = region.filter(ImageFilter.GaussianBlur(strong_radius(rw, rh, radius) / 2))
    img.paste(region, box[:2])


# blur the image and save it
def blur_file(path, radius, detector=None):
    with Image.open(path) as im:
        fmt = im.format
        img = ImageOps.exif_transpose(im).convert("RGB")
    if fmt in (None, "MPO"):
        fmt = "JPEG"
    boxes = []
    if detector is not None:
        import numpy as np
        bgr = np.ascontiguousarray(np.asarray(img)[:, :, ::-1])
        boxes = detect_regions(detector, bgr)
    if boxes:
        out = img
        for box in boxes:
            censor_pil_region(out, box, radius)
        for _ in range(2):
            more = still_visible(detector, out)
            if not more:
                break
            for box in more:
                censor_pil_region(out, box, radius)
            boxes += more
    else:
        out = img.filter(ImageFilter.GaussianBlur(strong_radius(*img.size, radius)))
    tmp = path + ".tmp"
    kwargs = {"quality": 95} if fmt in ("JPEG", "WEBP") else {}
    try:
        out.save(tmp, format=fmt, **kwargs)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return len(boxes)


# open video file
def _open_video(path):
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("cannot open video")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or fps > 240:
        fps = 25.0
    return cap, fps


# check video frames with the model
def classify_video(path, model, size, stop):
    import cv2
    import numpy as np
    cap, fps = _open_video(path)
    step = max(1, round(fps / VIDEO_SAMPLE_FPS))
    scores, batch, batch_idx, idx = {}, [], [], 0

    def flush():
        if batch:
            probs = keras_scores(model, np.stack(batch))
            scores.update({f: float(p) for f, p in zip(batch_idx, probs)})
            batch.clear()
            batch_idx.clear()
    try:
        while True:
            if stop():
                return None
            if idx % step == 0:
                ok, frame = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                batch.append(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA).astype("float32"))
                batch_idx.append(idx)
                if len(batch) == BATCH_SIZE:
                    flush()
            elif not cap.grab():
                break
            idx += 1
        flush()
    finally:
        cap.release()
    if not scores:
        raise ValueError("video has no readable frames")
    return scores, idx, fps, step


# blur one video frame
def censor_frame(frame, detector):
    import cv2
    boxes = detect_regions(detector, frame) if detector is not None else []
    if not boxes:
        boxes = [(0, 0, frame.shape[1], frame.shape[0])]
    for x0, y0, x1, y1 in boxes:
        roi = frame[y0:y1, x0:x1]
        rh, rw = roi.shape[:2]
        k = max(1, min(rw, rh) // 6)
        small = cv2.resize(roi, (max(1, rw // k), max(1, rh // k)), interpolation=cv2.INTER_AREA)
        big = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST)
        frame[y0:y1, x0:x1] = cv2.GaussianBlur(big, (0, 0), strong_radius(rw, rh) / 2)
    return frame


# save video frames using ffmpeg
class _FrameWriter:

    def __init__(self, out_path, width, height, fps):
        self.proc = self.cv = None
        ext = os.path.splitext(out_path)[1].lower()
        if FFMPEG:
            codec = (["-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "33", "-deadline", "realtime",
                      "-row-mt", "1"] if ext == ".webm" else
                     ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"])
            cmd = [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                   "-s", f"{width}x{height}", "-r", f"{fps:.3f}", "-i", "-", "-an",
                   "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p", *codec, out_path]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        else:
            import cv2
            fourcc = {".avi": "XVID", ".webm": "VP80"}.get(ext, "mp4v")
            self.cv = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*fourcc), fps, (width, height))
            if not self.cv.isOpened():
                raise ValueError("cannot create output video")

    def write(self, frame):
        if self.proc:
            self.proc.stdin.write(frame.tobytes())
        else:
            self.cv.write(frame)

    def close(self):
        if self.proc:
            self.proc.stdin.close()
            err = self.proc.stderr.read().decode(errors="replace")
            if self.proc.wait() != 0:
                raise ValueError(f"ffmpeg failed: {err.strip()[:200]}")
        else:
            self.cv.release()

    def abort(self):
        try:
            if self.proc:
                self.proc.kill()
                self.proc.wait()
            elif self.cv:
                self.cv.release()
        except Exception:
            pass


# blur the unsafe frames of the video
def blur_video(path, mask, fps, detector, stop):
    root, ext = os.path.splitext(path)
    tmp_video, tmp_final = f"{root}{TMP_TAG}-v{ext}", f"{root}{TMP_TAG}{ext}"
    cap, _ = _open_video(path)
    writer, blurred, i = None, 0, 0
    try:
        while True:
            if stop():
                if writer:
                    writer.abort()
                return None
            ok, frame = cap.read()
            if not ok:
                break
            if writer is None:
                writer = _FrameWriter(tmp_video, frame.shape[1], frame.shape[0], fps)
            if i < len(mask) and mask[i]:
                frame = censor_frame(frame, detector)
                blurred += 1
            writer.write(frame)
            i += 1
        if writer is None:
            raise ValueError("video has no readable frames")
        writer.close()
        cap.release()
        if FFMPEG:
            r = subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", tmp_video, "-i", path,
                                "-map", "0:v:0", "-map", "1:a?", "-c", "copy", "-shortest", tmp_final],
                               capture_output=True)
            if r.returncode != 0:
                os.replace(tmp_video, tmp_final)
        else:
            os.replace(tmp_video, tmp_final)
        os.replace(tmp_final, path)
        return blurred
    finally:
        cap.release()
        for t in (tmp_video, tmp_final):
            if os.path.exists(t):
                os.remove(t)


# scan one video
def process_video(path, model, size, threshold, detector, stop):
    import numpy as np
    res = classify_video(path, model, size, stop)
    if res is None:
        return None
    scores, total, fps, step = res
    max_prob = max(scores.values())
    unsafe = [f for f, p in scores.items() if p >= threshold]
    if not unsafe:
        return max_prob, "Safe"
    mask = np.zeros(total, dtype=bool)
    for f in unsafe:
        mask[max(0, f - step):f + step + 1] = True
    blurred = blur_video(path, mask, fps, detector, stop)
    if blurred is None:
        return None
    secs = blurred / fps
    return max_prob, f"Blurred · {secs:.1f}s of video"


# preview image for the window
def read_preview_source(path, max_side):
    if is_video(path):
        import cv2
        cap, _ = _open_video(path)
        try:
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if n > 3:
                cap.set(cv2.CAP_PROP_POS_FRAMES, n // 3)
            ok, frame = cap.read()
        finally:
            cap.release()
        if not ok:
            raise ValueError("cannot read a frame from this video")
        im = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        im.thumbnail((max_side, max_side))
        return im
    with Image.open(path) as im:
        im.draft("RGB", (max_side, max_side))
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((max_side, max_side))
    return im


def make_preview(path, blur, max_side=900):
    im = read_preview_source(path, max_side)
    if blur:
        im = im.filter(ImageFilter.GaussianBlur(max(BLUR_RADIUS, im.width / 25)))
    return QImage(im.tobytes("raw", "RGB"), im.width, im.height,
                  3 * im.width, QImage.Format_RGB888).copy()


# usb functions
def _unescape_mount(s):
    return s.replace("\\040", " ").replace("\\011", "\t").replace("\\012", "\n").replace("\\134", "\\")


def is_usb_block(devnode):
    name = os.path.basename(os.path.realpath(devnode))
    return "/usb" in os.path.realpath(f"/sys/class/block/{name}")


def mounted_devices():
    out = {}
    try:
        with open("/proc/mounts") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2 and parts[0].startswith("/dev/"):
                    out.setdefault(os.path.realpath(parts[0]), _unescape_mount(parts[1]))
    except OSError:
        pass
    return out


def usb_mounts():
    return {d: m for d, m in mounted_devices().items() if is_usb_block(d)}


def wait_for_mount(devnode, timeout, stop):
    devnode = os.path.realpath(devnode)
    end = time.time() + timeout
    while time.time() < end and not stop():
        mnt = mounted_devices().get(devnode)
        if mnt:
            return mnt
        time.sleep(0.5)
    if stop() or not shutil.which("udisksctl"):
        return None
    r = subprocess.run(["udisksctl", "mount", "-b", devnode, "--no-user-interaction"],
                       capture_output=True, text=True)
    if r.returncode == 0 and " at " in r.stdout:
        return r.stdout.strip().split(" at ", 1)[1].rstrip(".")
    return mounted_devices().get(devnode)


DEFAULT_CONFIG = {"folders": [], "recursive": True, "threshold": DEFAULT_THRESHOLD,
                  "region_blur": True, "usb_autoscan": True}


# read and save settings file
def load_config():
    cfg = dict(DEFAULT_CONFIG)
    try:
        with open(CONFIG_PATH) as f:
            cfg.update(json.load(f))
    except (OSError, ValueError):
        pass
    return cfg


def save_config(cfg):
    os.makedirs(CONFIG_DIR, exist_ok=True)
    tmp = CONFIG_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cfg, f, indent=2)
    os.replace(tmp, CONFIG_PATH)


# check if window is open
def gui_running():
    try:
        with open(GUI_PID_PATH) as f:
            pid = int(f.read().strip())
        os.kill(pid, 0)
        return pid != os.getpid()
    except (OSError, ValueError):
        return False


# desktop notification
def notify(title, body):
    print(f"[CensorAI] {title}: {body}", flush=True)
    if shutil.which("notify-send"):
        subprocess.run(["notify-send", "-a", "CensorAI", title, body], capture_output=True)


# background service (systemd) functions
def service_unit_text():
    return f"""[Unit]
Description=CensorAI background media protection (Monitor Service)
After=graphical-session.target

[Service]
Type=simple
ExecStart={sys.executable} {os.path.abspath(__file__)} --service
Environment=TF_CPP_MIN_LOG_LEVEL=2
Environment=PYTHONUNBUFFERED=1
Restart=on-failure
RestartSec=10
Nice=10

[Install]
WantedBy=default.target
"""


def _systemctl(*args):
    r = subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True)
    return r.returncode == 0, (r.stdout + r.stderr).strip()


def service_enabled():
    return os.path.exists(UNIT_PATH) and _systemctl("is-enabled", SERVICE_NAME)[0]


def install_service():
    if not shutil.which("systemctl"):
        return False, "systemctl not found (systemd is required)."
    os.makedirs(os.path.dirname(UNIT_PATH), exist_ok=True)
    with open(UNIT_PATH, "w") as f:
        f.write(service_unit_text())
    for args in (("daemon-reload",), ("enable", SERVICE_NAME), ("restart", SERVICE_NAME)):
        ok, out = _systemctl(*args)
        if not ok:
            return False, out
    return True, "Background checking is ON."


def service_running():
    return _systemctl("is-active", SERVICE_NAME)[0]


def set_background(on):
    if not shutil.which("systemctl"):
        return False, "systemctl not found (systemd is required)."
    if on:
        need_write = True
        if os.path.exists(UNIT_PATH):
            with open(UNIT_PATH) as f:
                need_write = f.read() != service_unit_text()
        if need_write:
            return install_service()
        for args in (("enable", SERVICE_NAME), ("restart", SERVICE_NAME)):
            ok, out = _systemctl(*args)
            if not ok:
                return False, out
        return True, "Background checking is ON."
    if os.path.exists(UNIT_PATH):
        ok, out = _systemctl("disable", "--now", SERVICE_NAME)
        if not ok:
            return False, out
    return True, "Background checking is OFF (settings kept)."


def uninstall_service():
    _systemctl("disable", "--now", SERVICE_NAME)
    if os.path.exists(UNIT_PATH):
        os.remove(UNIT_PATH)
    _systemctl("daemon-reload")
    return True, "Background protection stopped and removed."


# model loading in background
class ModelLoader(QThread):
    loaded = Signal(object, tuple, object, str)
    failed = Signal(str)

    def __init__(self, path):
        super().__init__()
        self.path = path

    def run(self):
        try:
            os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
            if self.path.endswith(".tflite"):
                model = TFLiteModel(self.path)
            else:
                import tensorflow as tf
                model = tf.keras.models.load_model(self.path)
            h, w = model.input_shape[1:3]
            size = (int(w or 160), int(h or 160))
        except Exception as exc:
            self.failed.emit(str(exc))
            return
        detector, det_err = None, ""
        try:
            detector = load_detector()
        except Exception as exc:
            det_err = str(exc)
        self.loaded.emit(model, size, detector, det_err)


# scanning images in background
class ScanWorker(QThread):
    progress = Signal(int, int)
    batch_done = Signal(list)

    def __init__(self, model, size, items, threshold, detector=None):
        super().__init__()
        self.model, self.size, self.items = model, size, items
        self.threshold = threshold
        self.detector = detector
        self._stop = False

    def stop(self):
        self._stop = True

    def stopped(self):
        return self._stop

    def _load(self, item):
        row, path = item
        try:
            return row, path, load_for_model(path, self.size), ""
        except Exception as exc:
            return row, path, None, str(exc)

    def _blur(self, item):
        row, path, prob = item
        try:
            n = blur_file(path, BLUR_RADIUS, self.detector)
            return row, prob, (f"Blurred · {n} region{'s' if n > 1 else ''}" if n else "Blurred")
        except Exception as exc:
            return row, prob, f"Error: blur failed - {exc}"

    def run(self):
        import numpy as np
        images = [it for it in self.items if not is_video(it[1])]
        videos = [it for it in self.items if is_video(it[1])]
        total, done = len(self.items), 0
        with ThreadPoolExecutor(WORKERS) as pool:
            for start in range(0, len(images), BATCH_SIZE):
                if self._stop:
                    break
                chunk = images[start:start + BATCH_SIZE]
                loaded = list(pool.map(self._load, chunk))
                good = [(r, p, a) for r, p, a, _ in loaded if a is not None]
                results = [(r, None, f"Error: {e}") for r, _p, a, e in loaded if a is None]
                to_blur = []
                if good:
                    try:
                        batch = np.stack([a for _, _, a in good])
                        probs = keras_scores(self.model, batch)
                        for (r, p, _), prob in zip(good, probs):
                            prob = float(prob)
                            if prob >= self.threshold:
                                to_blur.append((r, p, prob))
                            else:
                                results.append((r, prob, "Safe"))
                    except Exception as exc:
                        results += [(r, None, f"Error: {exc}") for r, _, _ in good]
                if to_blur:
                    with ThreadPoolExecutor(max(2, WORKERS // 2)) as blur_pool:
                        results += list(blur_pool.map(self._blur, to_blur))
                done += len(loaded)
                self.batch_done.emit(results)
                self.progress.emit(done, total)
        for row, path in videos:
            if self._stop:
                break
            try:
                res = process_video(path, self.model, self.size, self.threshold,
                                    self.detector, self.stopped)
                result = (row, None, "Pending") if res is None else (row, res[0], res[1])
            except Exception as exc:
                result = (row, None, f"Error: {exc}")
            done += 1
            self.batch_done.emit([result])
            self.progress.emit(done, total)


# make preview in background
class PreviewWorker(QThread):
    ready = Signal(int, QImage, str)

    def __init__(self, req_id, path, blur):
        super().__init__()
        self.req_id, self.path, self.blur = req_id, path, blur

    def run(self):
        try:
            self.ready.emit(self.req_id, make_preview(self.path, self.blur), "")
        except Exception as exc:
            self.ready.emit(self.req_id, QImage(), str(exc))


# folder monitoring using watchdog
class FolderWatcher(QObject):
    changed = Signal(str)

    def __init__(self):
        super().__init__()
        self.observer = None

    @staticmethod
    def available():
        try:
            import watchdog
            return True
        except ImportError:
            return False

    def start(self, folder, recursive):
        self.start_many([(folder, recursive)])

    def start_many(self, entries):
        from watchdog.events import FileSystemEventHandler
        from watchdog.observers import Observer
        self.stop()
        emit = self.changed.emit

        class Handler(FileSystemEventHandler):
            def _check(self, path):
                if is_media(os.path.basename(path)):
                    emit(path)

            def on_created(self, event):
                if not event.is_directory:
                    self._check(event.src_path)

            def on_modified(self, event):
                if not event.is_directory:
                    self._check(event.src_path)

            def on_moved(self, event):
                if not event.is_directory:
                    self._check(event.dest_path)

        self.observer = Observer()
        for folder, recursive in entries:
            self.observer.schedule(Handler(), folder, recursive=recursive)
        self.observer.daemon = True
        self.observer.start()

    def stop(self):
        if self.observer:
            self.observer.stop()
            self.observer.join(3)
            self.observer = None


# usb detection using pyudev
class UsbWatcher(QThread):
    added = Signal(str, str, str, bool)
    removed = Signal(str)

    def __init__(self):
        super().__init__()
        self._stop = False
        self.backend = ""

    def stop(self):
        self._stop = True

    def stopped(self):
        return self._stop

    def run(self):
        for dev, mnt in usb_mounts().items():
            self.added.emit(dev, os.path.basename(mnt) or dev, mnt, True)
        try:
            import pyudev
            self.backend = "pyudev"
            self._run_pyudev(pyudev)
        except ImportError:
            self.backend = "polling"
            self._run_polling()

    def _run_pyudev(self, pyudev):
        ctx = pyudev.Context()
        monitor = pyudev.Monitor.from_netlink(ctx)
        monitor.filter_by("block")
        monitor.start()
        while not self._stop:
            dev = monitor.poll(timeout=1)
            if dev is None or not dev.device_node:
                continue
            if dev.action == "add" and dev.get("ID_BUS") == "usb" and dev.get("ID_FS_USAGE") == "filesystem":
                label = dev.get("ID_FS_LABEL") or dev.get("ID_MODEL") or os.path.basename(dev.device_node)
                mnt = wait_for_mount(dev.device_node, USB_MOUNT_WAIT, self.stopped)
                if mnt:
                    self.added.emit(os.path.realpath(dev.device_node), label, mnt, False)
            elif dev.action == "remove":
                self.removed.emit(dev.device_node)

    def _run_polling(self):
        known = usb_mounts()
        while not self._stop:
            for _ in range(4):
                if self._stop:
                    return
                time.sleep(0.5)
            now = usb_mounts()
            for dev in set(now) - set(known):
                self.added.emit(dev, os.path.basename(now[dev]) or dev, now[dev], False)
            for dev in set(known) - set(now):
                self.removed.emit(dev)
            known = now


# background service without window
class BackgroundService(QObject):

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.model = self.detector = None
        self.size = (160, 160)
        self.worker = None
        self.items = []
        self.done_mtime = {}
        self.pending = {}
        self.blurred = 0
        self.timer = QTimer(self, singleShot=True, interval=WATCH_DEBOUNCE_MS)
        self.timer.timeout.connect(self.process_pending)
        self.watcher = FolderWatcher()
        self.watcher.changed.connect(self.on_fs_event)
        self.usb = UsbWatcher()
        self.usb.added.connect(self.on_usb_added)
        self.usb.removed.connect(self.on_usb_removed)
        self.usb_drives = {}
        self.loader = None

    def start(self):
        folders = [f for f in self.cfg["folders"] if os.path.isdir(f)]
        for f in set(self.cfg["folders"]) - set(folders):
            print(f"[CensorAI] skipping missing folder: {f}", flush=True)
        if folders:
            self.watcher.start_many([(f, self.cfg["recursive"]) for f in folders])
        print(f"[CensorAI] Monitor Service started. Folders: {folders or 'none'}; "
              f"threshold {self.cfg['threshold']}; USB auto-scan {self.cfg['usb_autoscan']}", flush=True)
        self.usb.start()
        path = MODEL_PATH if os.path.isfile(MODEL_PATH) else TFLITE_PATH
        self.loader = ModelLoader(path)
        self.loader.loaded.connect(self.on_model_loaded)
        self.loader.failed.connect(lambda msg: (notify("AI engine could not start", msg),
                                                QCoreApplication.exit(1)))
        self.loader.start()

    def stop(self):
        self.watcher.stop()
        self.usb.stop()
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(30000)
        self.usb.wait(3000)
        if self.loader:
            self.loader.wait()

    # model is ready
    def on_model_loaded(self, model, size, detector, det_err):
        self.model, self.size = model, size
        self.detector = detector if self.cfg["region_blur"] else None
        print(f"[CensorAI] AI engine ready (blur: {'YOLO region' if self.detector else 'full'})", flush=True)
        self.process_pending()

    def busy(self):
        return bool(self.worker and self.worker.isRunning())

    def on_fs_event(self, path):
        self.pending.setdefault(path, None)
        self.timer.start()

    def queue(self, paths):
        for p in paths:
            self.pending.setdefault(p, None)
        self.timer.start()

    def process_pending(self):
        if not self.pending or self.busy() or not self.model:
            return
        if gui_running():
            self.timer.start(5000)
            return
        items, waiting = [], {}
        for path, last_size in self.pending.items():
            try:
                st = os.stat(path)
            except OSError:
                continue
            if st.st_size == 0 or st.st_size != last_size:
                waiting[path] = st.st_size
                continue
            if self.done_mtime.get(path) == st.st_mtime:
                continue
            items.append(path)
        self.pending = waiting
        if waiting:
            self.timer.start()
        if items:
            self.items, self.blurred = items, 0
            print(f"[CensorAI] scanning {len(items)} file(s)", flush=True)
            self.worker = ScanWorker(self.model, self.size, list(enumerate(items)),
                                     self.cfg["threshold"], self.detector)
            self.worker.batch_done.connect(self.on_batch)
            self.worker.finished.connect(self.on_finished)
            self.worker.start()

    def on_batch(self, results):
        for i, prob, status in results:
            path = self.items[i]
            if status.startswith("Blurred"):
                self.blurred += 1
            if status != "Pending":
                try:
                    self.done_mtime[path] = os.stat(path).st_mtime
                except OSError:
                    pass
            score = "-" if prob is None else f"{prob:.3f}"
            print(f"[CensorAI]   {status:<28} {score:>6}  {path}", flush=True)

    def on_finished(self):
        self.worker.wait()
        if self.blurred:
            notify("Unsafe content blurred",
                   f"{self.blurred} of {len(self.items)} new file(s) contained unsafe content and were blurred.")
        if self.pending:
            self.timer.start()

    def on_usb_added(self, dev, label, mount, present):
        self.usb_drives[dev] = (label, mount)
        if present or gui_running():
            return
        if not self.cfg["usb_autoscan"]:
            notify("USB drive connected", f"“{label}” at {mount}. Open CensorAI to scan and protect it.")
            return
        notify("USB drive connected", f"Scanning and protecting “{label}”…")
        try:
            self.queue(find_images(mount, True))
        except OSError as exc:
            notify("USB drive", f"Cannot read “{label}”: {exc}")

    def on_usb_removed(self, dev):
        info = self.usb_drives.pop(dev, None)
        if not info:
            return
        mount = info[1].rstrip("/") + "/"
        self.pending = {p: s for p, s in self.pending.items() if not p.startswith(mount)}
        if self.busy() and any(p.startswith(mount) for p in self.items):
            self.worker.stop()
            notify("USB drive removed", f"Scan of “{info[0]}” stopped.")


# start background service
def run_service():
    app = QCoreApplication(sys.argv[:1])
    service = BackgroundService(load_config())
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: app.quit())
    tick = QTimer(interval=500)
    tick.timeout.connect(lambda: None)
    tick.start()
    service.start()
    code = app.exec()
    service.stop()
    print("[CensorAI] Monitor Service stopped.", flush=True)
    return code


# table data for results
class ResultsModel(QAbstractTableModel):
    HEADERS = ["File", "Result", "Unsafe score", "Status"]
    COLORS = {"Unsafe": QBrush(QColor(RED)), "Safe": QBrush(QColor(GREEN)),
              "Error": QBrush(QColor(AMBER)), "-": QBrush(QColor(MUTED))}

    def __init__(self):
        super().__init__()
        self.rows = []

    def set_rows(self, rows):
        self.beginResetModel()
        self.rows = rows
        self.endResetModel()

    def append_rows(self, new_rows):
        if new_rows:
            n = len(self.rows)
            self.beginInsertRows(QModelIndex(), n, n + len(new_rows) - 1)
            self.rows.extend(new_rows)
            self.endInsertRows()

    def rows_changed(self, indices):
        if indices:
            self.dataChanged.emit(self.index(min(indices), 0),
                                  self.index(max(indices), len(self.HEADERS) - 1))

    @staticmethod
    def result_of(row):
        if row["status"].startswith("Error"):
            return "Error"
        if row["unsafe"] is None:
            return "-"
        return "Unsafe" if row["unsafe"] else "Safe"

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.HEADERS)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole and orientation == Qt.Horizontal:
            return self.HEADERS[section]
        return None

    def data(self, index, role=Qt.DisplayRole):
        row = self.rows[index.row()]
        col = index.column()
        if role == Qt.DisplayRole:
            if col == 0:
                return ("▶  " if is_video(row["path"]) else "") + row["rel"]
            if col == 1:
                result = self.result_of(row)
                return {"Unsafe": "●  Unsafe", "Safe": "●  Safe", "Error": "●  Error"}.get(result, "—")
            if col == 2:
                return f"{row['prob'] * 100:.1f}%" if row["prob"] is not None else "—"
            return "Error" if row["status"].startswith("Error") else row["status"]
        if role == Qt.ForegroundRole and col == 1:
            return self.COLORS[self.result_of(row)]
        if role == Qt.ToolTipRole:
            return row["status"] if row["status"].startswith("Error") else row["path"]
        if role == Qt.TextAlignmentRole and col == 2:
            return int(Qt.AlignRight | Qt.AlignVCenter)
        return None


# filter for the table
class FilterProxy(QSortFilterProxyModel):
    MODES = ["All files", "Unsafe (blurred)", "Safe", "Errors", "Not scanned"]

    def __init__(self):
        super().__init__()
        self.mode = 0

    def set_mode(self, mode):
        self.mode = mode
        self.invalidateFilter()

    def filterAcceptsRow(self, source_row, _parent):
        if self.mode == 0:
            return True
        result = ResultsModel.result_of(self.sourceModel().rows[source_row])
        return result == ("", "Unsafe", "Safe", "Error", "-")[self.mode]


# small ui parts
def card():
    f = QFrame()
    f.setObjectName("card")
    return f


# counter box
class StatTile(QFrame):
    def __init__(self, title, accent):
        super().__init__()
        self.setObjectName("card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 14)
        lay.setSpacing(2)
        t = QLabel(title.upper())
        t.setObjectName("statTitle")
        self.value = QLabel("0")
        self.value.setObjectName("statValue")
        self.value.setStyleSheet(f"color:{accent};")
        lay.addWidget(t)
        lay.addWidget(self.value)

    def set(self, n):
        self.value.setText(f"{n:,}")


# new row for the table
def new_row(path, folder):
    return {"path": path, "rel": os.path.relpath(path, folder), "prob": None,
            "unsafe": None, "status": "Pending", "mtime": None}


# main window
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("CensorAI — Local Media Protection")
        self.resize(1280, 820)
        self.setMinimumSize(1020, 660)

        self.model = None
        self.detector = None
        self.size = (160, 160)
        self.folder = ""
        self.row_index = {}
        self.loader = self.scan_worker = None
        self.preview_workers = []
        self.preview_req = 0
        self.preview_image = None

        self.watcher = FolderWatcher()
        self.watcher.changed.connect(self.on_fs_event)
        self.fs_pending = {}
        self.fs_timer = QTimer(self, singleShot=True, interval=WATCH_DEBOUNCE_MS)
        self.fs_timer.timeout.connect(self.process_fs_pending)

        self.usb_drives = {}
        self.usb_pending = None
        self.usb_thread = None

        try:
            os.makedirs(CONFIG_DIR, exist_ok=True)
            with open(GUI_PID_PATH, "w") as f:
                f.write(str(os.getpid()))
        except OSError:
            pass

        self._build_ui()
        self._autoload_model()
        self.toggle_usb(self.usb_check.isChecked())

    @property
    def rows(self):
        return self.results.rows

    # creating the window
    def _build_ui(self):
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        header = QFrame()
        header.setObjectName("header")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(24, 14, 24, 14)
        logo = QLabel("◆")
        logo.setObjectName("logo")
        titles = QVBoxLayout()
        titles.setSpacing(0)
        name = QLabel("CensorAI")
        name.setObjectName("appName")
        tag = QLabel("Local Media Protection  ·  100% offline")
        tag.setObjectName("appTag")
        titles.addWidget(name)
        titles.addWidget(tag)
        self.engine = QLabel("●  Starting AI engine…")
        self.engine.setObjectName("engine")
        self.watch_chip = QLabel("◉  Monitor off")
        self.watch_chip.setObjectName("engine")
        self.usb_chip = QLabel("⏏  USB off")
        self.usb_chip.setObjectName("engine")
        hl.addWidget(logo)
        hl.addSpacing(8)
        hl.addLayout(titles)
        hl.addStretch(1)
        hl.addWidget(self.usb_chip)
        hl.addSpacing(8)
        hl.addWidget(self.watch_chip)
        hl.addSpacing(8)
        hl.addWidget(self.engine)
        hl.addSpacing(12)
        b_exit = QPushButton("✕  Exit")
        b_exit.setObjectName("exit")
        b_exit.setToolTip("Close CensorAI (Ctrl+Q)")
        b_exit.setCursor(Qt.PointingHandCursor)
        b_exit.clicked.connect(self.close)
        hl.addWidget(b_exit)
        QShortcut(QKeySequence("Ctrl+Q"), self, activated=self.close)
        outer.addWidget(header)

        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(24, 20, 24, 20)
        lay.setSpacing(16)
        outer.addWidget(body, 1)

        ctrl = card()
        cl = QGridLayout(ctrl)
        cl.setContentsMargins(18, 16, 18, 16)
        cl.setHorizontalSpacing(12)
        cl.setVerticalSpacing(10)
        lbl = QLabel("Media folder")
        lbl.setObjectName("fieldLabel")
        self.folder_edit = QLineEdit()
        self.folder_edit.setReadOnly(True)
        self.folder_edit.setPlaceholderText("No folder selected")
        self.b_folder = QPushButton("Browse…")
        self.b_folder.setObjectName("secondary")
        self.b_folder.clicked.connect(self.choose_folder)
        self.btn_scan = QPushButton("Scan && Protect")
        self.btn_scan.setObjectName("primary")
        self.btn_scan.setToolTip("Scan every image/video and automatically blur unsafe ones in place.")
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setObjectName("danger")
        self.btn_scan.clicked.connect(self.start_scan)
        self.btn_stop.clicked.connect(self.stop_all)

        opts = QHBoxLayout()
        thr_lbl = QLabel("Detection threshold")
        thr_lbl.setObjectName("muted")
        self.thr = QDoubleSpinBox()
        self.thr.setRange(0.05, 0.95)
        self.thr.setSingleStep(0.05)
        self.thr.setValue(DEFAULT_THRESHOLD)
        self.thr.setToolTip("Files with unsafe probability >= this value are blurred. Lower = stricter.")
        mode_lbl = QLabel("Blur")
        mode_lbl.setObjectName("muted")
        self.blur_mode = QComboBox()
        self.blur_mode.addItems(["Region blur (YOLO)", "Full blur"])
        self.blur_mode.setToolTip("Region: YOLO finds the unsafe parts and only those are blurred.\n"
                                  "If no region is found the whole image is blurred (fail-safe).\n"
                                  "Full: the whole image / video frame is blurred.")
        self.blur_mode.setEnabled(False)
        opts.addWidget(thr_lbl)
        opts.addWidget(self.thr)
        opts.addSpacing(20)
        opts.addWidget(mode_lbl)
        opts.addWidget(self.blur_mode)
        opts.addStretch(1)

        opts2 = QHBoxLayout()
        self.watch_check = QCheckBox("Monitor this folder (auto-protect new files)")
        self.watch_check.setToolTip("Watchdog: new or changed images/videos in the approved folder\n"
                                    "are scanned and protected automatically.")
        self.watch_check.toggled.connect(self.toggle_watch)
        if not FolderWatcher.available():
            self.watch_check.setEnabled(False)
            self.watch_check.setToolTip("Install 'watchdog' to enable folder monitoring.")
        self.usb_check = QCheckBox("Detect USB drives")
        self.usb_check.setToolTip("Offer a scan when a USB drive is connected.")
        self.usb_check.setChecked(True)
        self.usb_check.toggled.connect(self.toggle_usb)
        self.svc_btn = QPushButton()
        self.svc_btn.setObjectName("bgSwitch")
        self.svc_btn.setCheckable(True)
        self.svc_btn.setCursor(Qt.PointingHandCursor)
        self.svc_btn.setToolTip("Background checking (systemd Monitor Service): keeps watching the approved\n"
                                "folders and USB drives when this window is closed and after login.\n"
                                "OFF pauses it; your approved folders and settings are kept.")
        self.svc_btn.toggled.connect(self.toggle_service)
        if not shutil.which("systemctl"):
            self.svc_btn.setEnabled(False)
        self.svc_timer = QTimer(self, interval=5000)
        self.svc_timer.timeout.connect(self.refresh_service_switch)
        self.svc_timer.start()
        self.set_service_switch(service_running())
        note = QLabel("Unsafe files are blurred and replaced permanently.")
        note.setObjectName("muted")
        opts2.addWidget(self.watch_check)
        opts2.addSpacing(20)
        opts2.addWidget(self.usb_check)
        opts2.addSpacing(20)
        opts2.addWidget(self.svc_btn)
        opts2.addStretch(1)
        opts2.addWidget(note)

        cl.addWidget(lbl, 0, 0)
        cl.addWidget(self.folder_edit, 0, 1)
        cl.addWidget(self.b_folder, 0, 2)
        cl.addWidget(self.btn_scan, 0, 3)
        cl.addWidget(self.btn_stop, 0, 4)
        cl.addLayout(opts, 1, 1, 1, 4)
        cl.addLayout(opts2, 2, 1, 1, 4)
        cl.setColumnStretch(1, 1)
        lay.addWidget(ctrl)

        stats = QHBoxLayout()
        stats.setSpacing(16)
        self.st_total = StatTile("Files found", NAVY)
        self.st_scanned = StatTile("Scanned", NAVY_2)
        self.st_safe = StatTile("Safe", GREEN)
        self.st_unsafe = StatTile("Unsafe · blurred", RED)
        self.st_errors = StatTile("Errors", AMBER)
        for t in (self.st_total, self.st_scanned, self.st_safe, self.st_unsafe, self.st_errors):
            stats.addWidget(t)
        lay.addLayout(stats)

        prog = QVBoxLayout()
        prog.setSpacing(6)
        self.status = QLabel("Choose a folder to begin.")
        self.status.setObjectName("status")
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(8)
        prog.addWidget(self.status)
        prog.addWidget(self.bar)
        lay.addLayout(prog)

        split = QSplitter(Qt.Horizontal)
        split.setHandleWidth(16)

        tcard = card()
        tl = QVBoxLayout(tcard)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.setSpacing(0)
        thead = QHBoxLayout()
        thead.setContentsMargins(18, 14, 18, 10)
        ttitle = QLabel("Results")
        ttitle.setObjectName("cardTitle")
        self.filter = QComboBox()
        self.filter.addItems(FilterProxy.MODES)
        thead.addWidget(ttitle)
        thead.addStretch(1)
        thead.addWidget(QLabel("Show"))
        thead.addWidget(self.filter)
        tl.addLayout(thead)

        self.results = ResultsModel()
        self.proxy = FilterProxy()
        self.proxy.setSourceModel(self.results)
        self.filter.currentIndexChanged.connect(self.proxy.set_mode)
        self.table = QTableView()
        self.table.setModel(self.proxy)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setFrameShape(QFrame.NoFrame)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(30)
        hh = self.table.horizontalHeader()
        hh.setHighlightSections(False)
        hh.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        hh.setSectionResizeMode(0, QHeaderView.Stretch)
        for c, w in ((1, 100), (2, 100), (3, 190)):
            hh.setSectionResizeMode(c, QHeaderView.Interactive)
            self.table.setColumnWidth(c, w)
        self.table.selectionModel().selectionChanged.connect(self.on_select)
        tl.addWidget(self.table, 1)
        split.addWidget(tcard)

        pcard = card()
        pl = QVBoxLayout(pcard)
        pl.setContentsMargins(18, 14, 18, 18)
        ptitle = QLabel("Preview")
        ptitle.setObjectName("cardTitle")
        self.preview = QLabel("Select a file to preview")
        self.preview.setObjectName("preview")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(340, 340)
        self.caption = QLabel("")
        self.caption.setObjectName("caption")
        self.caption.setAlignment(Qt.AlignCenter)
        self.caption.setWordWrap(True)
        pl.addWidget(ptitle)
        pl.addWidget(self.preview, 1)
        pl.addWidget(self.caption)
        split.addWidget(pcard)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        lay.addWidget(split, 1)

        self.setStyleSheet(f"""
            QWidget {{ font-size:13px; color:{TEXT}; }}
            #root, QMainWindow {{ background:{BG}; }}
            #header {{ background:qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 {NAVY}, stop:1 {NAVY_2}); }}
            #logo {{ color:{ORANGE}; font-size:28px; }}
            #appName {{ color:white; font-size:20px; font-weight:700; }}
            #appTag {{ color:#A9B8CF; font-size:12px; }}
            QPushButton#exit {{ background:rgba(255,255,255,0.08); color:#E2E8F0;
                               border:1px solid rgba(255,255,255,0.18); padding:6px 14px; }}
            QPushButton#exit:hover {{ background:{RED}; color:white; border-color:{RED}; }}
            #engine {{ color:#E2E8F0; background:rgba(255,255,255,0.08); padding:6px 12px;
                       border-radius:12px; font-size:12px; }}
            #card {{ background:{CARD}; border:1px solid {BORDER}; border-radius:10px; }}
            #cardTitle {{ font-size:15px; font-weight:600; }}
            #fieldLabel {{ font-weight:600; }}
            #muted, #caption {{ color:{MUTED}; font-size:12px; }}
            #status {{ color:{MUTED}; }}
            #statTitle {{ color:{MUTED}; font-size:11px; font-weight:600; letter-spacing:1px; }}
            #statValue {{ font-size:26px; font-weight:700; }}
            #preview {{ background:#F8FAFC; border:1px dashed #CBD5E1; border-radius:8px; color:{MUTED}; }}
            QLineEdit, QDoubleSpinBox, QComboBox {{ background:white; border:1px solid #CBD5E1;
                       border-radius:6px; padding:6px 8px; }}
            QLineEdit:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border-color:{NAVY_2}; }}
            QComboBox {{ color:{TEXT}; }}
            QComboBox QAbstractItemView {{ background:white; color:{TEXT}; border:1px solid #CBD5E1;
                       selection-background-color:{NAVY_2}; selection-color:white; outline:0; }}
            QPushButton {{ padding:8px 18px; border-radius:6px; font-weight:600; }}
            QPushButton#primary {{ background:{ORANGE}; color:white; border:none; }}
            QPushButton#primary:hover {{ background:{ORANGE_2}; }}
            QPushButton#secondary {{ background:white; color:{NAVY}; border:1px solid #CBD5E1; }}
            QPushButton#secondary:hover {{ background:#F1F5F9; }}
            QPushButton#danger {{ background:white; color:{RED}; border:1px solid #FECACA; }}
            QPushButton#danger:hover {{ background:#FEF2F2; }}
            QPushButton:disabled, QPushButton#primary:disabled, QPushButton#danger:disabled {{
                background:#E2E8F0; color:#94A3B8; border:none; }}
            QProgressBar {{ background:#E2E8F0; border:none; border-radius:4px; }}
            QProgressBar::chunk {{ background:{ORANGE}; border-radius:4px; }}
            QTableView {{ background:white; alternate-background-color:#F8FAFC; border:none;
                         border-top:1px solid {BORDER}; selection-background-color:#DBEAFE;
                         selection-color:{TEXT}; border-bottom-left-radius:10px;
                         border-bottom-right-radius:10px; }}
            QTableView::item {{ padding:0 10px; }}
            QHeaderView::section {{ background:#F8FAFC; color:{MUTED}; font-weight:600; font-size:12px;
                                   border:none; border-bottom:1px solid {BORDER}; padding:8px 10px; }}
            QCheckBox::indicator {{ width:16px; height:16px; border:1px solid #94A3B8; border-radius:4px;
                                   background:white; }}
            QCheckBox::indicator:checked {{ background:{ORANGE}; border-color:{ORANGE}; }}
            QCheckBox:disabled {{ color:#94A3B8; }}
            QPushButton#bgSwitch {{ background:#F1F5F9; color:{MUTED}; border:1px solid #CBD5E1;
                                   border-radius:14px; padding:5px 14px; }}
            QPushButton#bgSwitch:checked {{ background:{GREEN}; color:white; border-color:{GREEN}; }}
            QPushButton#bgSwitch:hover {{ border-color:{NAVY_2}; }}
            QDoubleSpinBox {{ min-width:70px; }}
            QSplitter::handle {{ background:transparent; }}
            QScrollBar:vertical {{ background:transparent; width:10px; }}
            QScrollBar::handle:vertical {{ background:#CBD5E1; border-radius:5px; min-height:30px; }}
            QScrollBar::add-line, QScrollBar::sub-line {{ height:0; }}
        """)
        self.update_buttons()

    @staticmethod
    def set_chip(chip, text, color):
        chip.setText(text)
        chip.setStyleSheet(f"color:{color};")

    def set_engine(self, text, color):
        self.set_chip(self.engine, f"●  {text}", color)

    # model loading
    def _autoload_model(self):
        for p in (MODEL_PATH, TFLITE_PATH):
            if os.path.isfile(p):
                self.loader = ModelLoader(p)
                self.loader.loaded.connect(self.on_model_loaded)
                self.loader.failed.connect(self.on_model_failed)
                self.loader.start()
                return
        self.on_model_failed(f"AI model not found:\n{TFLITE_PATH}\n(unzip safe_unsafe_model_v2.zip first)")

    def on_model_loaded(self, model, size, detector, det_err):
        self.loader.wait()
        self.model, self.size, self.detector = model, size, detector
        if detector is not None:
            self.set_engine("AI engine ready · YOLO on", "#86EFAC")
            self.blur_mode.setEnabled(True)
        else:
            self.set_engine("AI engine ready · YOLO off", "#FDE68A")
            self.blur_mode.setCurrentIndex(1)
            self.blur_mode.setToolTip(f"Region blur unavailable (install 'nudenet'):\n{det_err}")
        self.update_buttons()
        self.process_fs_pending()

    def on_model_failed(self, msg):
        if self.loader:
            self.loader.wait()
        self.set_engine("AI engine unavailable", "#FCA5A5")
        self.status.setText("The AI engine could not start.")
        QMessageBox.critical(self, "CensorAI", f"The AI engine could not start.\n\n{msg}")
        self.update_buttons()

    # choose folder and fill the table
    def choose_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Choose media folder", self.folder or os.path.expanduser("~"))
        if folder:
            self.set_folder(folder)

    def set_folder(self, folder):
        if self.watch_check.isChecked() and folder != self.folder:
            self.watch_check.setChecked(False)
        self.folder = folder
        self.populate()

    def busy(self):
        return bool(self.scan_worker and self.scan_worker.isRunning())

    def populate(self, *_):
        if not self.folder or self.busy():
            return
        self.folder_edit.setText(self.folder)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            paths = find_images(self.folder, INCLUDE_SUBFOLDERS)
        except OSError as exc:
            paths = []
            self.status.setText(f"Cannot read folder: {exc}")
        finally:
            QApplication.restoreOverrideCursor()
        self.results.set_rows([new_row(p, self.folder) for p in paths])
        self.row_index = {p: i for i, p in enumerate(paths)}
        self.bar.setRange(0, max(1, len(paths)))
        self.bar.setValue(0)
        self.clear_preview()
        n_vid = sum(1 for p in paths if is_video(p))
        extra = f" ({n_vid:,} video)" if n_vid else ""
        self.status.setText(f"Found {len(paths):,} file(s){extra}. Press Scan & Protect to start.")
        self.update_stats()
        self.update_buttons()

    def clear_preview(self):
        self.preview_image = None
        self.preview.setPixmap(QPixmap())
        self.preview.setText("Select a file to preview")
        self.caption.setText("")

    # update counters
    def update_stats(self):
        counts = {"Unsafe": 0, "Safe": 0, "Error": 0, "-": 0}
        for r in self.rows:
            counts[ResultsModel.result_of(r)] += 1
        self.st_total.set(len(self.rows))
        self.st_scanned.set(counts["Unsafe"] + counts["Safe"])
        self.st_safe.set(counts["Safe"])
        self.st_unsafe.set(counts["Unsafe"])
        self.st_errors.set(counts["Error"])
        return counts

    def selected_row(self):
        sel = self.table.selectionModel().selectedRows()
        return self.proxy.mapToSource(sel[0]).row() if sel else None

    # show preview of selected file
    def on_select(self, *_):
        i = self.selected_row()
        if i is None:
            return
        row = self.rows[i]
        need_blur = not row["status"].startswith("Blurred") and row["unsafe"] is not False
        self.preview_req += 1
        worker = PreviewWorker(self.preview_req, row["path"], need_blur)
        worker.ready.connect(lambda rid, img, err, r=row: self.on_preview(rid, img, err, r))
        worker.finished.connect(lambda w=worker: self.preview_workers.remove(w))
        self.preview_workers.append(worker)
        worker.start()

    def on_preview(self, req_id, img, err, row):
        if req_id != self.preview_req:
            return
        if err:
            self.preview_image = None
            self.preview.setPixmap(QPixmap())
            self.preview.setText("Cannot preview this file")
            self.caption.setText(err)
            return
        self.preview_image = QPixmap.fromImage(img)
        self.show_preview()
        name = os.path.basename(row["path"]) + ("  (video frame)" if is_video(row["path"]) else "")
        status = row["status"]
        if status.startswith("Blurred"):
            how = status.split("·", 1)[1].strip() if "·" in status else "whole image"
            self.caption.setText(f"{name}\nUnsafe content detected — blurred ({how}) and saved")
        elif row["unsafe"]:
            self.caption.setText(f"{name}\nUnsafe — could not be blurred, preview is blurred")
        elif row["unsafe"] is None:
            self.caption.setText(f"{name}\nNot scanned yet — preview is blurred until scanned")
        else:
            self.caption.setText(f"{name}\nSafe")

    def show_preview(self):
        if self.preview_image is not None:
            self.preview.setPixmap(self.preview_image.scaled(
                self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.show_preview()

    # start scan button
    def start_scan(self, *_, confirm=True):
        if not (self.model and self.rows) or self.busy():
            return
        items = [(i, r["path"]) for i, r in enumerate(self.rows) if not r["status"].startswith("Blurred")]
        if not items:
            self.status.setText("Nothing to scan — all unsafe files are already blurred.")
            return
        self.run_scan(items)

    def run_scan(self, items, label="Scanning"):
        for i, _ in items:
            r = self.rows[i]
            r["prob"], r["unsafe"], r["status"] = None, None, "Pending"
        self.results.rows_changed([i for i, _ in items])
        self.proxy.invalidateFilter()
        self.update_stats()
        self.bar.setRange(0, len(items))
        self.bar.setValue(0)
        self.scan_label = label
        detector = self.detector if self.blur_mode.currentIndex() == 0 else None
        self.status.setText(f"{label} {len(items):,} file(s) · {'region' if detector else 'full'} blur…")
        self.scan_worker = ScanWorker(self.model, self.size, items, self.thr.value(), detector)
        self.scan_worker.batch_done.connect(self.on_scan_batch)
        self.scan_worker.progress.connect(self.on_progress)
        self.scan_worker.finished.connect(self.on_scan_finished)
        self.update_buttons(busy=True)
        self.scan_worker.start()

    def on_progress(self, n, total):
        self.bar.setValue(n)
        self.status.setText(f"{self.scan_label}…  {n:,} of {total:,}")

    # show results in the table
    def on_scan_batch(self, results):
        sel = self.selected_row()
        touched = []
        for i, prob, status in results:
            r = self.rows[i]
            r["prob"], r["status"] = prob, status
            r["unsafe"] = None if prob is None else not status.startswith("Safe")
            try:
                r["mtime"] = os.stat(r["path"]).st_mtime
            except OSError:
                r["mtime"] = None
            touched.append(i)
        self.results.rows_changed(touched)
        if self.proxy.mode:
            self.proxy.invalidateFilter()
        self.update_stats()
        if sel in touched:
            self.on_select()

    def on_scan_finished(self):
        self.scan_worker.wait()
        c = self.update_stats()
        msg = (f"Done — {c['Safe'] + c['Unsafe']:,} scanned, {c['Unsafe']:,} unsafe file(s) blurred, "
               f"{c['Safe']:,} safe.")
        if c["Error"]:
            msg += f"  {c['Error']:,} could not be processed (choose “Errors” in the filter for details)."
        if c["-"]:
            msg += f"  {c['-']:,} not scanned" + (" (stopped)." if self.scan_worker.stopped() else " yet.")
        if self.watch_check.isChecked():
            msg += "  Monitoring for new files…"
        self.status.setText(msg)
        self.update_buttons()
        if self.usb_pending and self.usb_pending in self.usb_drives:
            dev, self.usb_pending = self.usb_pending, None
            QTimer.singleShot(0, lambda: self.offer_usb(dev))
        elif self.fs_pending:
            self.fs_timer.start()

    # folder monitoring on/off
    def toggle_watch(self, on):
        if not on:
            self.watcher.stop()
            self.fs_pending.clear()
            self.set_chip(self.watch_chip, "◉  Monitor off", "#E2E8F0")
            return
        if not self.folder:
            QMessageBox.information(self, "Folder monitoring", "Choose a folder first.")
            self.watch_check.setChecked(False)
            return
        ok = QMessageBox.question(
            self, "Approve folder monitoring",
            f"CensorAI will watch:\n{self.folder}\n\n"
            "Every new or changed image/video in this folder will be scanned automatically, "
            "and unsafe ones will be blurred and replaced permanently.\n\nApprove this folder?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ok != QMessageBox.Yes:
            self.watch_check.setChecked(False)
            return
        self.start_watcher()

    def start_watcher(self):
        try:
            self.watcher.start(self.folder, INCLUDE_SUBFOLDERS)
        except Exception as exc:
            QMessageBox.warning(self, "Folder monitoring", f"Cannot monitor this folder:\n{exc}")
            self.watch_check.setChecked(False)
            return
        self.set_chip(self.watch_chip, "◉  Monitoring", "#86EFAC")
        if not self.busy():
            self.status.setText(f"Monitoring {self.folder} for new files…")

    def on_fs_event(self, path):
        if not self.watch_check.isChecked() or not path.startswith(self.folder):
            return
        self.fs_pending.setdefault(path, None)
        self.fs_timer.start()

    def process_fs_pending(self):
        if not self.fs_pending or self.busy() or not self.model:
            return
        items, new_rows, waiting = [], [], {}
        for path, last_size in self.fs_pending.items():
            try:
                st = os.stat(path)
            except OSError:
                continue
            if st.st_size == 0 or st.st_size != last_size:
                waiting[path] = st.st_size
                continue
            i = self.row_index.get(path)
            if i is not None:
                r = self.rows[i]
                if r["mtime"] == st.st_mtime and r["unsafe"] is not None:
                    continue
            else:
                i = len(self.rows) + len(new_rows)
                new_rows.append(new_row(path, self.folder))
                self.row_index[path] = i
            items.append((i, path))
        self.fs_pending = waiting
        if waiting:
            self.fs_timer.start()
        self.results.append_rows(new_rows)
        if items:
            self.run_scan(items, label="Auto-protecting new")

    # usb detection on/off
    def toggle_usb(self, on):
        if on and not self.usb_thread:
            self.usb_thread = UsbWatcher()
            self.usb_thread.added.connect(self.on_usb_added)
            self.usb_thread.removed.connect(self.on_usb_removed)
            self.usb_thread.start()
            self.update_usb_chip()
        elif not on and self.usb_thread:
            self.usb_thread.stop()
            self.usb_thread.wait(3000)
            self.usb_thread = None
            self.usb_drives.clear()
            self.set_chip(self.usb_chip, "⏏  USB off", "#E2E8F0")

    def update_usb_chip(self):
        if not self.usb_thread:
            return
        n = len(self.usb_drives)
        if n:
            names = ", ".join(label for label, _ in self.usb_drives.values())
            self.set_chip(self.usb_chip, f"⏏  USB: {names}", "#93C5FD")
        else:
            self.set_chip(self.usb_chip, "⏏  USB: none", "#E2E8F0")

    def on_usb_added(self, dev, label, mount, present):
        self.usb_drives[dev] = (label, mount)
        self.update_usb_chip()
        if present:
            return
        if self.busy():
            self.usb_pending = dev
            self.status.setText(f"USB drive “{label}” connected — will offer a scan when the current scan ends.")
            return
        self.offer_usb(dev)

    def offer_usb(self, dev):
        if dev not in self.usb_drives:
            return
        label, mount = self.usb_drives[dev]
        self.raise_()
        self.activateWindow()
        if not self.model:
            QMessageBox.information(self, "USB drive connected",
                                    f"USB drive “{label}” connected at\n{mount}\n\n"
                                    "The AI engine is not ready yet; choose the drive with Browse… later.")
            return
        # scan the drive straight away, no yes/no popup
        self.status.setText(f"USB drive “{label}” connected — scanning and protecting it…")
        self.set_folder(mount)
        self.start_scan(confirm=False)

    def on_usb_removed(self, dev):
        dev = os.path.realpath(dev) if os.path.exists(dev) else dev
        info = self.usb_drives.pop(dev, None)
        if not info:
            return
        self.update_usb_chip()
        if self.usb_pending == dev:
            self.usb_pending = None
        label, mount = info
        if self.folder and (self.folder == mount or self.folder.startswith(mount.rstrip("/") + "/")):
            if self.busy():
                self.scan_worker.stop()
                self.scan_worker.wait(30000)
            self.watch_check.setChecked(False)
            self.folder = ""
            self.folder_edit.clear()
            self.results.set_rows([])
            self.row_index = {}
            self.clear_preview()
            self.update_stats()
            self.update_buttons()
            self.status.setText(f"USB drive “{label}” was removed — scan stopped.")

    def set_service_switch(self, on):
        self.svc_btn.blockSignals(True)
        self.svc_btn.setChecked(on)
        self.svc_btn.blockSignals(False)
        self.svc_btn.setText(f"Background checking: {'ON' if on else 'OFF'}")

    def refresh_service_switch(self):
        if self.svc_btn.isEnabled():
            on = service_running()
            if on != self.svc_btn.isChecked() or not self.svc_btn.text():
                self.set_service_switch(on)

    # background checking on/off
    def toggle_service(self, on):
        if on:
            cfg = load_config()
            new_folder = bool(self.folder) and self.folder not in cfg["folders"]
            if new_folder:
                cfg["folders"].append(self.folder)
            if not cfg["folders"]:
                QMessageBox.information(self, "Background checking",
                                        "Choose a folder first; it becomes the approved folder for background checking.")
                self.set_service_switch(False)
                return
            if new_folder or not os.path.exists(UNIT_PATH):
                ok = QMessageBox.question(
                    self, "Approve background checking",
                    "CensorAI will keep checking these approved folders in the background "
                    "(systemd user service, starts at login):\n\n  " + "\n  ".join(cfg["folders"]) +
                    "\n\nNew unsafe images/videos there will be blurred and replaced permanently, even when "
                    "this window is closed. Connected USB drives are reported with a notification.\n\n"
                    "You can switch it OFF at any time.\n\nContinue?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
                if ok != QMessageBox.Yes:
                    self.set_service_switch(False)
                    return
            cfg.update(recursive=INCLUDE_SUBFOLDERS, threshold=round(self.thr.value(), 2),
                       region_blur=self.blur_mode.currentIndex() == 0)
            save_config(cfg)
        done, msg = set_background(on)
        if not done:
            QMessageBox.warning(self, "Background checking", msg)
            self.set_service_switch(service_running())
        else:
            self.set_service_switch(on)
            self.status.setText(msg)

    # stop button
    def stop_all(self):
        if self.busy():
            self.scan_worker.stop()
            self.status.setText("Stopping after the current batch…")

    def update_buttons(self, busy=False):
        busy = busy or self.busy()
        self.btn_scan.setEnabled(bool(self.model and self.rows) and not busy)
        self.btn_stop.setEnabled(busy)
        self.thr.setEnabled(not busy)
        self.b_folder.setEnabled(not busy)
        self.blur_mode.setEnabled(not busy and self.detector is not None)

    # close the window
    def closeEvent(self, event):
        if self.busy():
            ok = QMessageBox.question(
                self, "Exit CensorAI",
                "A scan is still running.\n\nStop the scan and exit?\n"
                "Files already processed stay as they are.",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if ok != QMessageBox.Yes:
                event.ignore()
                return
            self.status.setText("Stopping scan and closing…")
            QApplication.processEvents()
            self.scan_worker.stop()
            self.scan_worker.wait(30000)
        self.watcher.stop()
        if self.usb_thread:
            self.usb_thread.stop()
            self.usb_thread.wait(3000)
        if self.loader and self.loader.isRunning():
            self.loader.wait()
        for w in list(self.preview_workers):
            w.wait(3000)
        try:
            os.remove(GUI_PID_PATH)
        except OSError:
            pass
        event.accept()


# main function
def main():
    ap = argparse.ArgumentParser(description="CensorAI - local media protection")
    ap.add_argument("--service", action="store_true", help="run the background Monitor Service (no window)")
    ap.add_argument("--install-service", action="store_true", help="install + start the systemd user service")
    ap.add_argument("--uninstall-service", action="store_true", help="stop + remove the systemd user service")
    ap.add_argument("--add-folder", metavar="DIR", help="approve a folder for the background service")
    ap.add_argument("--remove-folder", metavar="DIR", help="remove an approved folder")
    ap.add_argument("--bg", choices=["on", "off"], help="switch background checking ON or OFF")
    ap.add_argument("--status", action="store_true", help="show service status and approved folders")
    args, _ = ap.parse_known_args()
    if args.bg:
        if args.bg == "on" and not load_config()["folders"]:
            sys.exit("No approved folder yet. First run:  --add-folder DIR")
        ok, msg = set_background(args.bg == "on")
        print(msg)
        sys.exit(0 if ok else 1)
    if args.service:
        sys.exit(run_service())
    if args.add_folder or args.remove_folder:
        cfg = load_config()
        if args.add_folder:
            folder = os.path.abspath(args.add_folder)
            if not os.path.isdir(folder):
                sys.exit(f"Not a folder: {folder}")
            if folder not in cfg["folders"]:
                cfg["folders"].append(folder)
        if args.remove_folder:
            cfg["folders"] = [f for f in cfg["folders"] if f != os.path.abspath(args.remove_folder)]
        save_config(cfg)
        print("Approved folders:", *cfg["folders"], sep="\n  ")
        if service_enabled():
            _systemctl("restart", SERVICE_NAME)
        return
    if args.install_service or args.uninstall_service:
        ok, msg = install_service() if args.install_service else uninstall_service()
        print(msg)
        sys.exit(0 if ok else 1)
    if args.status:
        cfg = load_config()
        print("Background checking:", "ON" if service_running() else "OFF",
              "| starts at login:", service_enabled(), "| installed:", os.path.exists(UNIT_PATH))
        print("Config:", CONFIG_PATH)
        print(json.dumps(cfg, indent=2))
        return
    # creating the app and window
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    pal = app.palette()
    for role, color in ((QPalette.Window, BG), (QPalette.Base, "white"), (QPalette.AlternateBase, BG),
                        (QPalette.Text, TEXT), (QPalette.WindowText, TEXT), (QPalette.Button, "white"),
                        (QPalette.ButtonText, TEXT), (QPalette.ToolTipBase, "white"),
                        (QPalette.ToolTipText, TEXT), (QPalette.Highlight, NAVY_2),
                        (QPalette.HighlightedText, "white")):
        pal.setColor(role, QColor(color))
    app.setPalette(pal)
    app.setApplicationName("CensorAI")
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


# run the program
if __name__ == "__main__":
    main()
