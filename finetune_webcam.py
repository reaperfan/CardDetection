"""
A lapfelismerő CNN finomhangolása (fine-tuning) webkamerás képekhez.

Miért kell?
  A notebookban tanított modell (card_cnn_best.pt) éles, jól kivágott képeken tanult. A webkamera képe
  viszont sokszor elmosódott, kis felbontású, zajos, és a kártyakereső sem vágja ki pixelpontosan.
  Ezeken a képeken a modell bizonytalan (ezt hívják "domain gap"-nek: más az adat, mint tanításkor).

Mit csinálunk?
  A notebook modelljét vesszük kiindulásnak (nem nulláról tanítunk!), és ugyanazokon a tanítóképeken
  tanítjuk tovább, de minden képet szándékosan "elrontunk" úgy, ahogy a webkamera teszi:
  pontatlan kivágás, kis felbontás, elmosódás, bemozdulás, zaj, fény- és színváltozás, JPEG tömörítés.
  Kis tanulási rátával tanítunk, hogy a modell megtartsa, amit már tud.

Eredmény: card_cnn_webcam.pt (a notebook modellje, card_cnn_best.pt, változatlan marad).
Futtatás:  python finetune_webcam.py
"""

import glob
import os
import random
import time

import cv2
import kagglehub
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from webcam_app import CLASS_NAMES, CardCNN, IMG_SIZE, MEAN, STD, RANK_NAMES, SUIT_NAMES

BASE_MODEL = "card_cnn_best.pt"
OUTPUT = "card_cnn_webcam.pt"
EPOCHS = 12
BATCH_SIZE = 64
LR = 3e-4
OWN_REPEAT = 4  # a saját fotókat ennyiszer vesszük be a tanítóhalmazba (kevés van belőlük)


# ---------------------------------------------------------------- Webkamera-szerű rontások
def bad_crop(img):
    """Pontatlan kivágás: a kártyakereső néha kicsit beljebb vagy kijjebb vág, kicsit ferdén."""
    h, w = img.shape[:2]
    jitter = 0.08
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = (src + np.random.uniform(-jitter, jitter, (4, 2)) * [w, h]).astype(np.float32)
    matrix = cv2.getPerspectiveTransform(dst, src)
    return cv2.warpPerspective(img, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)


def degrade(img):
    if random.random() < 0.8:
        img = bad_crop(img)
    if random.random() < 0.7:                                    # kis felbontás (messze tartott kártya)
        size = random.randint(24, 80)
        img = cv2.resize(cv2.resize(img, (size, int(size * 1.4)), interpolation=cv2.INTER_AREA),
                         (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    if random.random() < 0.4:                                    # életlenség
        img = cv2.GaussianBlur(img, (0, 0), random.uniform(0.5, 2.5))
    if random.random() < 0.4:                                    # bemozdulás
        k = random.choice([5, 9, 13, 17])
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1.0 / k
        rot = cv2.getRotationMatrix2D((k / 2, k / 2), random.uniform(0, 180), 1)
        img = cv2.filter2D(img, -1, cv2.warpAffine(kernel, rot, (k, k)))
    img = img.astype(np.float32)
    img = img * random.uniform(0.6, 1.3) + random.uniform(-40, 50)  # fény / kontraszt (túlexponált is)
    img = img * np.random.uniform(0.85, 1.15, 3)                    # színárnyalat
    img = img + np.random.normal(0, random.uniform(0, 10), img.shape)  # zaj
    img = np.clip(img, 0, 255).astype(np.uint8)
    if random.random() < 0.5:                                    # JPEG tömörítés
        _, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, random.randint(30, 90)])
        img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    if random.random() < 0.5:                                    # fejjel lefelé is ugyanaz a lap
        img = cv2.rotate(img, cv2.ROTATE_180)
    return img


def to_tensor(img_bgr):
    rgb = cv2.cvtColor(cv2.resize(img_bgr, (IMG_SIZE, IMG_SIZE)), cv2.COLOR_BGR2RGB)
    x = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x).permute(2, 0, 1)


class CardImages(Dataset):
    def __init__(self, paths, degrade_images, seed=None):
        self.paths, self.degrade_images, self.seed = paths, degrade_images, seed
        self.labels = [CLASS_NAMES.index(os.path.basename(os.path.dirname(p))) for p in paths]
        # a képeket egyszer beolvassuk a memóriába (gyorsabb)
        self.images = [cv2.resize(cv2.imread(p), (250, 350)) for p in paths]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        if self.seed is not None:
            random.seed(self.seed + i)
            np.random.seed(self.seed + i)
        img = self.images[i]
        if self.degrade_images:
            img = degrade(img)
        return to_tensor(img), self.labels[i]


def worker_init(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


@torch.no_grad()
def accuracy(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        pred = model(x.to(device))[0].argmax(1).cpu()
        correct += (pred == y).sum().item()
        total += len(y)
    return correct / total


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = kagglehub.dataset_download("gpiosenka/cards-image-datasetclassification")
    train_paths = glob.glob(data_dir + "/train/*/*.jpg")
    valid_paths = glob.glob(data_dir + "/valid/*/*.jpg")

    # Saját fotók (collect_own_photos.py készíti): a saját pakli lapjai, pl. a joker.
    # Kevés van belőlük, ezért többszörözzük őket, hogy a tanításban elég súlyuk legyen.
    own_train = glob.glob("own_photos/train/*/*.jpg")
    own_valid = glob.glob("own_photos/valid/*/*.jpg")
    print(f"Saját fotók: {len(own_train)} tanító, {len(own_valid)} ellenőrző")
    train_paths += own_train * OWN_REPEAT

    train_loader = DataLoader(CardImages(train_paths, True), batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=8, worker_init_fn=worker_init, persistent_workers=True)
    valid_bad = DataLoader(CardImages(valid_paths, True, seed=777), batch_size=BATCH_SIZE)    # rontott
    valid_clean = DataLoader(CardImages(valid_paths, False), batch_size=BATCH_SIZE)           # eredeti
    valid_own = DataLoader(CardImages(own_valid, False), batch_size=BATCH_SIZE) if own_valid else None

    model = CardCNN(len(CLASS_NAMES), len(RANK_NAMES), len(SUIT_NAMES)).to(device)
    model.load_state_dict(torch.load(BASE_MODEL, map_location=device))  # a notebook modelljéből indulunk
    own_info = f", saját fotókon {accuracy(model, valid_own, device):.3f}" if valid_own else ""
    print(f"Kiindulás ({BASE_MODEL}): pontosság tiszta képeken {accuracy(model, valid_clean, device):.3f}, "
          f"rontott képeken {accuracy(model, valid_bad, device):.3f}{own_info}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    best = 0.0
    for epoch in range(1, EPOCHS + 1):
        start = time.time()
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x)[0], y)
            loss.backward()
            optimizer.step()
        scheduler.step()

        acc_bad = accuracy(model, valid_bad, device)
        acc_clean = accuracy(model, valid_clean, device)
        acc_own = accuracy(model, valid_own, device) if valid_own else None
        # a legjobbat a rontott Kaggle-képek és a saját fotók átlaga alapján tartjuk meg
        score = acc_bad if acc_own is None else (acc_bad + acc_own) / 2
        mark = ""
        if score > best:
            best = score
            torch.save(model.state_dict(), OUTPUT)
            mark = "  <- mentve"
        own_info = f", saját {acc_own:.3f}" if acc_own is not None else ""
        print(f"Epoch {epoch:2d} | valid pontosság: rontott {acc_bad:.3f}, tiszta {acc_clean:.3f}{own_info} "
              f"| {time.time() - start:.0f} mp{mark}")
    print(f"Kész -> {OUTPUT}")


if __name__ == "__main__":
    main()
