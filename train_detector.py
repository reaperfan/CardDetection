"""
Kártyakereső (szegmentáló) háló tanítása a webkamerás alkalmazáshoz.

Kétlépcsős rendszer:
  1. EZ a háló megmondja, a kép mely pixelei tartoznak kártyához (szegmentálás) -> megvan, HOL a kártya.
  2. A notebookban nulláról tanított CNN (card_cnn_best.pt) megmondja, MELYIK lap az.

Háló: LRASPP MobileNetV3 (torchvision). A gerince (backbone) ImageNet-en előtanított, mi csak
továbbtanítjuk a kártyakeresésre (transfer learning). Kicsi és gyors, valós időben fut webkamerán.

Tanítóadat: nincs kézzel címkézett adatunk, ezért GENERÁLJUK:
  - veszünk egy háttérképet (beltéri fotók: szobák, emberek, bútorok),
  - ráteszünk 0-3 kártyát a Kaggle adathalmazból véletlen mérettel, forgatással, perspektívával,
  - "ujjakat" rajzolunk a kártya szélére (mintha kézben tartanánk),
  - elmosódást, zajt, fényváltozást adunk hozzá (mint egy gyenge webkamera).
  Mivel mi tettük oda a kártyát, pontosan tudjuk, mely pixelek kártyák -> ez lesz a címke (maszk).

Futtatás:  python train_detector.py      (eredmény: card_detector.pt)
"""

import glob
import random
import time

import cv2
import kagglehub
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V3_Large_Weights
from torchvision.models.segmentation import lraspp_mobilenet_v3_large

# ---------------------------------------------------------------- Beállítások
IMG_W, IMG_H = 384, 288        # a háló bemeneti mérete tanításkor
EPOCHS = 20
SAMPLES_PER_EPOCH = 4000       # minden epochban ennyi új, véletlen képet generálunk
BATCH_SIZE = 16
LR = 1e-3
OUTPUT = "card_detector.pt"

# ImageNet normalizálás (az előtanított gerinc ezt várja)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ---------------------------------------------------------------- Képek összegyűjtése
def find_images():
    cards_dir = kagglehub.dataset_download("gpiosenka/cards-image-datasetclassification")
    card_paths = glob.glob(cards_dir + "/train/*/*.jpg")

    bg_dir = kagglehub.dataset_download("itsahmad/indoor-scenes-cvpr-2019")
    bg_paths = [p for p in glob.glob(bg_dir + "/**/*.*", recursive=True)
                if p.lower().endswith((".jpg", ".jpeg", ".png"))]
    return card_paths, bg_paths


# ---------------------------------------------------------------- Egy tanítókép generálása
def random_background(bg_paths):
    """Véletlen háttér: egy beltéri fotó véletlen részlete, IMG_W x IMG_H méretben."""
    img = None
    while img is None:
        img = cv2.imread(random.choice(bg_paths))
    h, w = img.shape[:2]
    scale = random.uniform(1.0, 2.0) * max(IMG_W / w, IMG_H / h)
    img = cv2.resize(img, (max(IMG_W, int(w * scale)), max(IMG_H, int(h * scale))))
    y = random.randint(0, img.shape[0] - IMG_H)
    x = random.randint(0, img.shape[1] - IMG_W)
    return img[y:y + IMG_H, x:x + IMG_W].copy()


def paste_card(canvas, mask, card_path):
    """Egy kártyát ferdén, véletlen helyre és méretben rátesz a képre, és a maszkba is beírja."""
    card = cv2.imread(card_path)
    card = cv2.resize(card, (250, 350))  # igazi kártya arány (5:7)

    # Mekkora legyen a képen: a képmagasság 10-85%-a (a messzebb tartott, kicsi kártya is kell)
    card_h = random.uniform(0.1, 0.85) * IMG_H
    card_w = card_h * 250 / 350

    # A kártya 4 sarka a képen: középpont + forgatás + kis perspektív torzítás
    cx = random.uniform(0.1, 0.9) * IMG_W
    cy = random.uniform(0.1, 0.9) * IMG_H
    angle = np.deg2rad(random.uniform(-180, 180))
    corners = np.array([[-card_w / 2, -card_h / 2], [card_w / 2, -card_h / 2],
                        [card_w / 2, card_h / 2], [-card_w / 2, card_h / 2]])
    corners += np.random.uniform(-0.12, 0.12, corners.shape) * card_h  # perspektíva
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    corners = corners @ rot.T + [cx, cy]

    src = np.float32([[0, 0], [250, 0], [250, 350], [0, 350]])
    matrix = cv2.getPerspectiveTransform(src, np.float32(corners))
    warped = cv2.warpPerspective(card, matrix, (IMG_W, IMG_H))
    card_mask = cv2.warpPerspective(np.full((350, 250), 255, np.uint8), matrix, (IMG_W, IMG_H))

    canvas[card_mask > 127] = warped[card_mask > 127]
    mask[card_mask > 127] = 1
    return corners


def add_fingers(canvas, mask, corners):
    """1-3 bőrszínű "ujj" a kártya egyik szélén. Ezek a pixelek NEM kártyák (a maszkban 0)."""
    skin = (random.randint(90, 170), random.randint(120, 190), random.randint(170, 240))  # BGR
    edge = random.randint(0, 3)
    p1, p2 = corners[edge], corners[(edge + 1) % 4]
    for _ in range(random.randint(1, 3)):
        t = random.uniform(0.15, 0.85)
        x, y = p1 + t * (p2 - p1)
        size = np.linalg.norm(p2 - p1) * random.uniform(0.08, 0.15)
        axes = (int(size * random.uniform(1.5, 2.5)), int(size))
        ang = random.uniform(0, 180)
        cv2.ellipse(canvas, (int(x), int(y)), axes, ang, 0, 360, skin, -1)
        cv2.ellipse(mask, (int(x), int(y)), axes, ang, 0, 360, 0, -1)


def camera_effects(img):
    """Gyenge webkamera utánzása: fény, színárnyalat, elmosódás, zaj, tömörítés."""
    img = img.astype(np.float32)
    img = img * random.uniform(0.6, 1.4) + random.uniform(-40, 40)          # fényesség / kontraszt
    img = img * np.random.uniform(0.85, 1.15, 3)                            # színárnyalat (fehéregyensúly)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if random.random() < 0.4:                                               # életlenség
        k = random.choice([3, 5, 7])
        img = cv2.GaussianBlur(img, (k, k), 0)
    if random.random() < 0.4:                                               # alacsony felbontás
        f = random.uniform(0.3, 0.7)
        small = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)
    if random.random() < 0.5:                                               # bemozdulás
        k = random.choice([5, 9, 13, 17, 21])
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1.0 / k
        rot = cv2.getRotationMatrix2D((k / 2, k / 2), random.uniform(0, 180), 1)
        img = cv2.filter2D(img, -1, cv2.warpAffine(kernel, rot, (k, k)))
    noise = np.random.normal(0, random.uniform(0, 10), img.shape)           # zaj
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    if random.random() < 0.5:                                               # JPEG tömörítés
        _, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, random.randint(40, 90)])
        img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return img


def make_sample(card_paths, bg_paths):
    img = random_background(bg_paths)
    mask = np.zeros((IMG_H, IMG_W), np.uint8)
    n_cards = random.choices([0, 1, 2, 3], weights=[0.15, 0.55, 0.2, 0.1])[0]
    for _ in range(n_cards):
        corners = paste_card(img, mask, random.choice(card_paths))
        if random.random() < 0.6:
            add_fingers(img, mask, corners)
    return camera_effects(img), mask


def to_tensor(img_bgr):
    """BGR kép -> normalizált (3, H, W) tenzor, ahogy az előtanított gerinc várja."""
    x = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x).permute(2, 0, 1)


class SyntheticCards(Dataset):
    def __init__(self, card_paths, bg_paths, length, seed=None):
        self.card_paths, self.bg_paths, self.length, self.seed = card_paths, bg_paths, length, seed

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        if self.seed is not None:  # validációnál mindig ugyanazok a képek legyenek
            random.seed(self.seed + i)
            np.random.seed(self.seed + i)
        img, mask = make_sample(self.card_paths, self.bg_paths)
        return to_tensor(img), torch.from_numpy(mask).long()


def worker_init(worker_id):
    # minden adatbetöltő folyamat más véletlen képeket generáljon
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------- Modell
def build_model():
    # Előtanított MobileNetV3 gerinc (ImageNet), 2 kimeneti osztály: 0 = háttér, 1 = kártya
    return lraspp_mobilenet_v3_large(weights=None, weights_backbone=MobileNet_V3_Large_Weights.IMAGENET1K_V1,
                                     num_classes=2)


def iou(pred, target):
    """Intersection over Union: a jósolt és a valódi kártyaterület átfedése (0-1, nagyobb = jobb)."""
    inter = ((pred == 1) & (target == 1)).sum().item()
    union = ((pred == 1) | (target == 1)).sum().item()
    return inter / union if union > 0 else 1.0


# ---------------------------------------------------------------- Tanítás
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    card_paths, bg_paths = find_images()
    print(f"Kártyaképek: {len(card_paths)} | háttérképek: {len(bg_paths)} | eszköz: {device}")

    train_loader = DataLoader(SyntheticCards(card_paths, bg_paths, SAMPLES_PER_EPOCH), batch_size=BATCH_SIZE,
                              num_workers=8, worker_init_fn=worker_init, persistent_workers=True)
    val_loader = DataLoader(SyntheticCards(card_paths, bg_paths, 400, seed=12345), batch_size=BATCH_SIZE,
                            num_workers=4)

    model = build_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=LR, epochs=EPOCHS,
                                                    steps_per_epoch=len(train_loader))
    loss_fn = nn.CrossEntropyLoss()

    best_iou = 0.0
    for epoch in range(1, EPOCHS + 1):
        start = time.time()
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x)["out"], y)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        model.eval()
        ious = []
        with torch.no_grad():
            for x, y in val_loader:
                pred = model(x.to(device))["out"].argmax(1).cpu()
                ious += [iou(p, t) for p, t in zip(pred, y)]
        val_iou = float(np.mean(ious))

        mark = ""
        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(model.state_dict(), OUTPUT)
            mark = "  <- mentve"
        print(f"Epoch {epoch:2d} | loss {total_loss / len(train_loader):.4f} | val IoU {val_iou:.3f} "
              f"| {time.time() - start:.0f} mp{mark}")

    print(f"Kész. Legjobb validációs IoU: {best_iou:.3f} -> {OUTPUT}")


if __name__ == "__main__":
    main()
