"""Blur copies of test images with the OLD and NEW app code, then ask YOLO (both sizes)
whether it can still find intimate parts / faces in the blurred result."""
import os, sys, glob, random, shutil, importlib.util, tempfile
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)
import cv2
DATA = os.environ.get("CENSORAI_DATA", os.path.join(APP, "data"))

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m); return m

new = load("new", f"{APP}/censorai_app.py")
judge = new.MultiScaleDetector()
random.seed(5)
N = 75
work = tempfile.mkdtemp(dir=sys.argv[1])
for cls in ("porn", "hentai"):
    src = random.sample(glob.glob(f"{DATA}/test/{cls}/*"), N)
    for label, mod in (("NEW blur", new),):
        det = None if mod is None else mod.load_detector()
        parts = faces = 0
        for i, p in enumerate(src):
            q = os.path.join(work, f"{cls}_{i}.jpg"); shutil.copy(p, q)
            if mod is not None:
                mod.blur_file(q, mod.BLUR_RADIUS, det)
            found = [d for d in judge.detect(cv2.imread(q)) if d["score"] >= 0.30]
            parts += any(d["class"] in new.INTIMATE_PARTS for d in found)
            faces += any(d["class"] in new.FACE_PARTS for d in found)
        print(f"{cls:7} {label:12} images where YOLO still sees: intimate part {parts:3}/{N}   face {faces:3}/{N}", flush=True)
shutil.rmtree(work)
