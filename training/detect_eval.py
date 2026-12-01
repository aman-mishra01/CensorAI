"""How often does YOLO find intimate parts / faces? Compare detector settings."""
import os, sys, glob, random, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np
from nudenet import NudeDetector
DATA = os.environ.get("CENSORAI_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
INTIMATE = {"FEMALE_BREAST_EXPOSED", "FEMALE_GENITALIA_EXPOSED", "MALE_GENITALIA_EXPOSED",
            "BUTTOCKS_EXPOSED", "ANUS_EXPOSED", "FEMALE_GENITALIA_COVERED"}
FACES = {"FACE_FEMALE", "FACE_MALE"}
random.seed(3)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
sets = {n: random.sample(glob.glob(f"{DATA}/test/{n}/*"), N) for n in ("porn", "hentai", "sexy")}
dets = {r: NudeDetector(inference_resolution=r) for r in (320, 640)}

def run(det, img, min_score):
    return [(d["class"], d["score"]) for d in det.detect(img) if d["score"] >= min_score]

for name, paths in sets.items():
    imgs = [cv2.imread(p) for p in paths]
    for label, fn in [("320 @0.30 (now)", lambda im: run(dets[320], im, .30)),
                      ("320 @0.20", lambda im: run(dets[320], im, .20)),
                      ("640 @0.20", lambda im: run(dets[640], im, .20)),
                      ("320+640 @0.20", lambda im: run(dets[320], im, .20) + run(dets[640], im, .20))]:
        t = time.time(); found_i = found_f = n_i = 0
        for im in imgs:
            r = fn(im)
            ci = sum(c in INTIMATE for c, _ in r); n_i += ci
            found_i += ci > 0; found_f += any(c in FACES for c, _ in r)
        print(f"{name:7} {label:17} intimate part found {found_i/len(imgs):6.1%}  "
              f"(avg {n_i/len(imgs):.2f}/img)  face found {found_f/len(imgs):6.1%}  "
              f"{(time.time()-t)/len(imgs)*1000:5.0f} ms/img", flush=True)
