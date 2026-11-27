"""
Saját kártyafotók gyűjtése egy webkamerás felvételből (a webcam_app.py r gombjával készül).

A kártyakereső háló minden képkockán megkeresi a kártyát, kiegyenesíti, és elmenti ide:
    own_photos/<mappa>/<lap neve>/<felvétel>_<sorszám>.jpg

A <mappa> "train" (finomhangoláshoz) vagy "valid" (ellenőrzéshez: ezeket a modell nem látja tanításkor).
Ezeket a képeket a finetune_webcam.py hozzáveszi a tanításhoz. Így a modell megtanulja a saját paklink
lapjait is (pl. a jokert, amiből minden paklinak más a dizájnja).

Használat:
    python collect_own_photos.py recordings/20261122_122935 joker train
    python collect_own_photos.py recordings/20261122_122945 joker valid
"""

import glob
import os
import sys

import cv2
import torch

import webcam_app as app


def main():
    if len(sys.argv) != 4 or sys.argv[3] not in ("train", "valid"):
        print(__doc__)
        return
    recording, label, split = sys.argv[1], sys.argv[2], sys.argv[3]
    if label not in app.CLASS_NAMES:
        print("Ismeretlen lap:", label, "\nLehetséges nevek:", ", ".join(app.CLASS_NAMES))
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    app.load_detector(device)
    if app.detector is None:
        print("Ehhez kell a kártyakereső háló (python train_detector.py)")
        return

    out_dir = os.path.join("own_photos", split, label)
    os.makedirs(out_dir, exist_ok=True)
    name = os.path.basename(os.path.normpath(recording))
    saved = 0
    for path in sorted(glob.glob(os.path.join(recording, "*.jpg"))):
        frame = cv2.imread(path)
        cards = app.find_cards(frame, max_cards=1)  # felvételenként egy kártyát tartunk a kamera elé
        if not cards:
            continue
        card = app.warp_card(frame, cards[0])
        frame_id = os.path.splitext(os.path.basename(path))[0]
        cv2.imwrite(os.path.join(out_dir, f"{name}_{frame_id}.jpg"), card)
        saved += 1
    print(f"{saved} kártyakép mentve -> {out_dir}")


if __name__ == "__main__":
    main()
