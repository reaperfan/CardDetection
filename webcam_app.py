"""
Webkamerás kártyafelismerő alkalmazás.

Működés:
1. A webkamera képén OpenCV-vel megkeressük a kártyalapokat (téglalap alakú kontúrok).
2. Minden megtalált kártyát perspektivikusan "kiegyenesítünk" (felülnézetből látszó téglalappá alakítjuk).
3. A kiegyenesített képet ugyanúgy előfeldolgozzuk, mint tanításkor (128x128, normalizálás).
4. A notebookban betanított CNN (card_cnn_best.pt) megmondja, melyik lap van rajta.
5. Követés: minden kártyát képkockáról képkockára követünk optikai áramlással (a keret mozgás közben is
   együtt mozog a kártyával), és az utolsó ~10 képkocka eredményét az élességgel súlyozva átlagoljuk.
   Így a kiírt lap nem ugrál, és a bemozdult, elmosódott képkockák nem rontják el az eredményt.
6. A kártya köré keretet rajzolunk, és kiírjuk a jóslatot a biztossággal együtt.

Indítás:
    python webcam_app.py                 # webkamera (0-s kamera)
    python webcam_app.py --camera 1      # másik kamera
    python webcam_app.py --image kep.jpg # egyetlen képen tesztelés, webkamera nélkül

Billentyűk: q / ESC = kilépés, s = aktuális kép mentése, d = maszkok (debug) megjelenítése
"""

import argparse
import os
import time
from collections import deque

import cv2
import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------- Beállítások
MODEL_PATH = "card_cnn_best.pt"              # a notebookban nulláról tanított modell
WEBCAM_MODEL_PATH = "card_cnn_webcam.pt"     # ugyanez, webkamerás képekre finomhangolva (finetune_webcam.py)
IMG_SIZE = 128

# A notebookban a tanítóhalmazból számolt átlag és szórás (R, G, B)
MEAN = np.array([0.779, 0.731, 0.705], dtype=np.float32)
STD = np.array([0.295, 0.325, 0.332], dtype=np.float32)

# A notebookban ugyanígy készült: a címkék ábécé sorrendben
SUITS = ["clubs", "diamonds", "hearts", "spades"]
RANKS = ["ace", "two", "three", "four", "five", "six", "seven",
         "eight", "nine", "ten", "jack", "queen", "king"]
CLASS_NAMES = sorted([f"{r} of {s}" for r in RANKS for s in SUITS] + ["joker"])
RANK_NAMES = sorted(RANKS + ["joker"])
SUIT_NAMES = sorted(SUITS + ["joker"])

# Kártyakeresés paraméterei
MIN_AREA_RATIO = 0.02    # a kártya legalább a kép területének 2%-a legyen
MAX_AREA_RATIO = 0.5     # és legfeljebb a fele (a nagyobb foltok fal, ajtó, monitor stb.)
BORDER_MARGIN = 5        # a kép szélét érintő kontúr nem lehet kártya (annak teljesen látszania kell)
MIN_CONFIDENCE = 0.50    # ez alatti biztosságnál a modell szerint nem kártya van ott -> nem jelezzük
CARD_W, CARD_H = 250, 350  # kiegyenesített kártya mérete (kb. 5:7 arány, mint egy igazi kártya)

# Kártyakereső háló (train_detector.py készíti)
DETECTOR_PATH = "card_detector.pt"
DETECTOR_WIDTH = 640     # erre a szélességre méretezzük a képet a háló előtt (nagyobb = pontosabb széle)
DETECTOR_MIN_AREA = 0.005  # a hálóval kisebb kártyát is elfogadunk (a kép 0,5%-a), mert nem talál szemetet
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Követés (stabilitás)
SMOOTH_FRAMES = 10       # ennyi képkocka valószínűségeit átlagoljuk egy kártyánál (nem ugrál a címke)
MIN_HITS = 3             # csak akkor jelezzük a kártyát, ha legalább ennyi képkockán láttuk
KEEP_CONFIDENCE = 0.35   # a már kiírt kártya csak ez alatt tűnik el (hiszterézis, nem villog)
MAX_MISSED_FLOW = 30     # ha az optikai áramlás még követi (mozgás közben), ennyi képkockáig tartjuk meg
SHARP_REF = 40.0         # élesség, ami fölött egy képkocka "teljes súllyal" számít az átlagban
MAX_MISSED = 8        # ennyi képkockáig "emlékszünk" a kártyára, ha közben nem találjuk (nem villog)


# ---------------------------------------------------------------- Modell (ugyanaz, mint a notebookban)
def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class CardCNN(nn.Module):
    def __init__(self, n_classes, n_ranks, n_suits):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.hidden = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        self.card_head = nn.Linear(256, n_classes)
        self.rank_head = nn.Linear(256, n_ranks)
        self.suit_head = nn.Linear(256, n_suits)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = self.hidden(x)
        return self.card_head(x), self.rank_head(x), self.suit_head(x)


def load_model(device):
    # Ha van webkamerás képekre finomhangolt változat (finetune_webcam.py), azt használjuk
    path = WEBCAM_MODEL_PATH if os.path.exists(WEBCAM_MODEL_PATH) else MODEL_PATH
    model = CardCNN(len(CLASS_NAMES), len(RANK_NAMES), len(SUIT_NAMES))
    model.load_state_dict(torch.load(path, map_location=device))
    print("Lapfelismerő modell:", path)
    model.to(device)
    model.eval()  # kiértékelő mód: Dropout ki, BatchNorm a tanult statisztikákat használja
    return model


# ---------------------------------------------------------------- Kártya keresése OpenCV-vel
def order_corners(pts):
    """A 4 sarokpontot sorba rendezi: bal-felső, jobb-felső, jobb-alsó, bal-alsó."""
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)          # x + y: bal-felsőnél a legkisebb, jobb-alsónál a legnagyobb
    d = np.diff(pts, axis=1)     # y - x: jobb-felsőnél a legkisebb, bal-alsónál a legnagyobb
    top_left = pts[np.argmin(s)]
    bottom_right = pts[np.argmax(s)]
    top_right = pts[np.argmin(d)]
    bottom_left = pts[np.argmax(d)]
    return np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.float32)


def make_masks(frame):
    """Három különböző módon készít fekete-fehér "maszkot", amin a kártya kirajzolódik.

    1) Régiók: kontrasztjavítás után élkeresés, és az élek által elválasztott területek.
       A kártya belseje egy terület, amit a kártya széle határol – akkor is, ha a széle
       összeér más tárgyak (kéz, ajtókeret) éleivel. Valódi webkamerán ez működik a legjobban.
    2) Canny élkeresés: akkor jó, ha a kártya és a háttér között éles a határ.
    3) Világos területek (Otsu-küszöb): a kártya általában fehér, világosabb a háttérnél.
    Ha az egyik nem talál semmit (pl. rossz fény miatt), a másik még működhet.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    kernel = np.ones((5, 5), np.uint8)

    # Régiók: a CLAHE helyi kontrasztjavítás kiemeli a halvány kártyaszélt is (pl. túlexponált kép)
    contrast = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    region_edges = cv2.Canny(cv2.GaussianBlur(contrast, (5, 5), 0), 30, 90)
    region_edges = cv2.dilate(region_edges, np.ones((3, 3), np.uint8), iterations=2)  # vastagítás, hogy zárjanak
    regions = cv2.bitwise_not(region_edges)  # fehér = élek által körbezárt terület

    # Élek: a küszöböket a kép átlagos fényességéhez igazítjuk (így sötétebb képen is működik)
    median = np.median(blur)
    edges = cv2.Canny(blur, int(max(0, 0.66 * median)), int(min(255, 1.33 * median)))
    # Apró szakadások összezárása. Csak kis kernellel, különben a kártyán lévő szimbólumok
    # összeolvadnak a kártya szélével, és a kártya körvonala széttörik.
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)

    # Világos foltok: Otsu automatikusan választ küszöböt a világos és sötét részek között
    _, bright = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, kernel, iterations=2)  # apró zaj eltávolítása
    return regions, edges, bright


def contour_to_card(cnt, min_area, max_area, frame_w, frame_h):
    """Eldönti, hogy egy kontúr lehet-e kártya. Ha igen, visszaadja a 4 sarkát, különben None-t."""
    # A konvex burok területét nézzük, nem a kontúrét: ha a kártya körvonala csak egy nyitott vonal
    # (pl. az ujj eltakarja az egyik oldalát), a vonal területe ~0, de a burka kiadja a kártyát.
    area = cv2.contourArea(cv2.convexHull(cnt))
    if area < min_area or area > max_area:
        return None

    # Ha a kontúr a kép széléig ér, az valószínűleg fal / bútor, vagy a kártya kilóg a képből
    x, y, w, h = cv2.boundingRect(cnt)
    if (x <= BORDER_MARGIN or y <= BORDER_MARGIN or
            x + w >= frame_w - BORDER_MARGIN or y + h >= frame_h - BORDER_MARGIN):
        return None

    # Konvex burok: ha az ujjunk belelóg a kártya szélébe, a "behorpadást" ez kisimítja
    hull = cv2.convexHull(cnt)

    # 1. próbálkozás: a burkot 4 csúcsú sokszöggel közelítjük. Ha az ujj kilóg a kártyából,
    # elsőre 5-6 csúcs jön ki; ilyenkor egyre durvábban közelítünk, amíg 4 csúcs nem marad.
    perimeter = cv2.arcLength(hull, True)
    corners = None
    for eps in np.linspace(0.02, 0.12, 11):
        approx = cv2.approxPolyDP(hull, eps * perimeter, True)
        if len(approx) == 4:
            corners = approx
            break
        if len(approx) < 4:
            break
    if corners is None:
        # 2. próbálkozás: a legkisebb befoglaló (elforgatott) téglalap, ha a kontúr elég téglalap alakú
        rect = cv2.minAreaRect(hull)
        (w, h) = rect[1]
        if w * h == 0 or area / (w * h) < 0.8:
            return None
        corners = cv2.boxPoints(rect)

    # Oldalarány: egy kártya kb. 5:7 (0.71); ferde nézet miatt engedékenyek vagyunk
    (_, _), (w, h), _ = cv2.minAreaRect(corners.reshape(-1, 1, 2).astype(np.float32))
    ratio = min(w, h) / max(w, h)
    if not 0.45 < ratio < 0.95:
        return None
    return order_corners(corners)


# ---------------------------------------------------------------- Kártya keresése neurális hálóval
# Ha betanítottuk a kártyakereső hálót (train_detector.py -> card_detector.pt), azt használjuk:
# pixelenként megmondja, mi kártya. Ez sokkal megbízhatóbb, mint a kézzel írt OpenCV-s szabályok
# (ujj a kártyán, arc a háttérben, elmosódás). Ha nincs meg a fájl, marad az OpenCV-s módszer.
detector = None
detector_device = None


def load_detector(device):
    global detector, detector_device
    if not os.path.exists(DETECTOR_PATH):
        print("Nincs", DETECTOR_PATH, "-> OpenCV-s kártyakeresés (python train_detector.py elkészíti)")
        return
    from torchvision.models.segmentation import lraspp_mobilenet_v3_large
    detector = lraspp_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=2)
    detector.load_state_dict(torch.load(DETECTOR_PATH, map_location=device))
    detector.to(device).eval()
    detector_device = device
    print("Kártyakereső háló betöltve:", DETECTOR_PATH)


@torch.no_grad()
def detector_mask(frame):
    """A kártyakereső háló maszkja: 255 = kártya, 0 = háttér (a kép eredeti méretében)."""
    h, w = frame.shape[:2]
    in_h = int(round(DETECTOR_WIDTH * h / w / 8)) * 8  # a háló bemenete: 384 széles, arányosan
    small = cv2.resize(frame, (DETECTOR_WIDTH, in_h))
    x = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(detector_device)
    prob = torch.softmax(detector(x)["out"], dim=1)[0, 1].cpu().numpy()
    mask = (prob > 0.5).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # apró zaj eltávolítása
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)


def find_cards(frame, max_cards=4):
    """Visszaadja a képen talált kártyák 4 sarokpontját (listában)."""
    frame_h, frame_w = frame.shape[:2]
    frame_area = frame_h * frame_w
    min_area = (DETECTOR_MIN_AREA if detector is not None else MIN_AREA_RATIO) * frame_area
    max_area = MAX_AREA_RATIO * frame_area

    cards = []
    masks = [detector_mask(frame)] if detector is not None else make_masks(frame)
    for mask in masks:
        # RETR_LIST: a belső kontúrokat is visszaadja. Ez kell, mert ha a kártya széle összeér
        # egy másik tárgy (pl. ajtókeret) éleivel, a kártya csak "lyukként" jelenik meg a nagy kontúrban.
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:30]:
            corners = contour_to_card(cnt, min_area, max_area, frame_w, frame_h)
            if corners is None:
                continue
            # Ha ez a kontúr egy már megtalált kártyán belül van (ugyanaz a kártya a másik
            # módszerrel, vagy a kártyán lévő rajz), nem vesszük fel újra
            cx, cy = corners.mean(axis=0)
            if any(cv2.pointPolygonTest(c.reshape(-1, 1, 2), (float(cx), float(cy)), False) >= 0 for c in cards):
                continue
            cards.append(corners)
            if len(cards) >= max_cards:
                return cards
    return cards


def warp_card(frame, corners):
    """Perspektív transzformáció: a ferdén látszó kártyát egyenes, álló téglalappá alakítja."""
    tl, tr, br, bl = corners
    width = np.linalg.norm(tr - tl)
    height = np.linalg.norm(bl - tl)
    if width > height:
        # Fekvő kártya: elforgatjuk a sarkok sorrendjét, hogy állóként kapjuk meg
        corners = np.array([tr, br, bl, tl], dtype=np.float32)

    target = np.array([[0, 0], [CARD_W - 1, 0], [CARD_W - 1, CARD_H - 1], [0, CARD_H - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(corners, target)
    return cv2.warpPerspective(frame, matrix, (CARD_W, CARD_H))


# ---------------------------------------------------------------- Jóslat
def preprocess(card_bgr):
    """Ugyanaz az előfeldolgozás, mint tanításkor: RGB, 128x128, 0-1 skála, normalizálás."""
    rgb = cv2.cvtColor(card_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    x = rgb.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return torch.from_numpy(x).permute(2, 0, 1)  # (H,W,C) -> (C,H,W)


@torch.no_grad()
def predict_probs(model, card_images, device):
    """Minden kártyaképre visszaadja az 53 osztály valószínűségét (softmax).

    Minden képet 180 fokkal elforgatva is megnézünk, és a kettő átlagát vesszük:
    egy kártya fejjel lefelé is ugyanaz a lap, így két "véleményünk" lesz róla (stabilabb).
    """
    if not card_images:
        return np.zeros((0, len(CLASS_NAMES)), dtype=np.float32)
    batch = torch.stack([preprocess(img) for img in card_images])
    batch = torch.cat([batch, torch.flip(batch, dims=[2, 3])])  # eredeti + 180°-kal elforgatott
    out_card, _, _ = model(batch.to(device))
    probs = torch.softmax(out_card, dim=1).cpu().numpy()
    n = len(card_images)
    return (probs[:n] + probs[n:]) / 2


def predict(model, card_images, device):
    """Visszaad: [(címke, biztosság), ...] minden kártyára."""
    probs = predict_probs(model, card_images, device)
    return [(CLASS_NAMES[int(p.argmax())], float(p.max())) for p in probs]


# ---------------------------------------------------------------- Követés (tracking) a stabilitásért
def sharpness(card_bgr):
    """A kivágás élessége (Laplace-variancia). Elmosódott (bemozdult) képen kicsi."""
    gray = cv2.cvtColor(card_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


class CardTrack:
    """Egy kártya követése több képkockán át.

    Egyetlen képkocka eredménye ingadozhat (elmosódás, fény, ujj a kártyán). Ezért minden kártyára
    eltesszük az utolsó néhány képkocka valószínűségeit, és ezek SÚLYOZOTT ÁTLAGA alapján döntünk.
    A súly a kivágás élessége: az éles képkockák sokat számítanak, a bemozdultak alig.
    Így mozgás közben is megmarad az éles képkockákból kapott (helyes) eredmény.
    """

    def __init__(self, corners, probs, weight):
        self.corners = corners
        self.history = deque([(probs, weight)], maxlen=SMOOTH_FRAMES)
        self.hits = 1       # hány képkockán találta meg a kártyakereső
        self.missed = 0     # hány képkocka óta nem találta meg
        self.flow_ok = False  # az optikai áramlás követi-e még
        self.shown = False  # éppen ki van-e írva a képernyőre

    def center(self):
        return self.corners.mean(axis=0)

    def size(self):
        return np.linalg.norm(self.corners[0] - self.corners[2])  # átló hossza

    def follow_motion(self, prev_gray, gray):
        """Optikai áramlás: a kártyán lévő jellegzetes pontokat (sarkok, minták) megkeressük az előző
        képkockán, és megnézzük, hová mozdultak az újon. Ebből kiszámoljuk, mennyit tolódott/fordult
        a kártya, és a keretet ugyanennyivel mozgatjuk. Így a keret akkor is követi a kártyát,
        ha a kártyakereső egy elmosódott képkockán épp nem találja meg."""
        mask = np.zeros(prev_gray.shape, np.uint8)
        cv2.fillConvexPoly(mask, self.corners.astype(np.int32), 255)
        points = cv2.goodFeaturesToTrack(prev_gray, maxCorners=40, qualityLevel=0.01, minDistance=5, mask=mask)
        self.flow_ok = False
        if points is None or len(points) < 6:
            return
        new_points, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, points, None)
        good = status.ravel() == 1
        if good.sum() < 6:
            return
        # eltolás + forgatás + nagyítás, ami a régi pontokat a legjobban az újakra viszi
        matrix, _ = cv2.estimateAffinePartial2D(points[good], new_points[good])
        if matrix is None:
            return
        self.corners = cv2.transform(self.corners.reshape(-1, 1, 2), matrix).reshape(4, 2)
        self.flow_ok = True

    def update(self, corners, probs, weight):
        # A sarkokat simítjuk (régi és új átlaga), hogy a keret ne remegjen
        self.corners = 0.5 * self.corners + 0.5 * corners
        self.history.append((probs, weight))
        self.hits += 1
        self.missed = 0

    def result(self):
        probs = np.array([p for p, w in self.history])
        weights = np.array([w for p, w in self.history])
        avg = (probs * weights[:, None]).sum(axis=0) / weights.sum()  # élességgel súlyozott átlag
        best = int(avg.argmax())
        return CLASS_NAMES[best], float(avg[best])

    def is_confirmed(self):
        # Hiszterézis (mint egy termosztátnál): megjelenni csak nagy biztossággal és több képkocka
        # után lehet, de eltűnni csak akkor tűnik el, ha a biztosság jóval alacsonyabbra esik.
        # Így a határ körül ingadozó érték nem okoz villogást.
        label, conf = self.result()
        if not self.shown and self.hits >= MIN_HITS and conf >= MIN_CONFIDENCE:
            self.shown = True
        elif self.shown and conf < KEEP_CONFIDENCE:
            self.shown = False
        return self.shown

    def is_lost(self):
        # Amíg az optikai áramlás követi, tovább "emlékszünk" rá (mozgás közben); különben hamar elengedjük
        limit = MAX_MISSED_FLOW if self.flow_ok else MAX_MISSED
        return self.missed > limit


class Tracker:
    """Az összes kártya követése. Képkockánként:
    1. a meglévő kártyák kereteit optikai áramlással a kártya új helyére mozgatjuk,
    2. a kártyakereső találatait hozzárendeljük a (már elmozgatott) keretekhez,
    3. az új kártyákhoz új követést indítunk, az elveszetteket töröljük."""

    def __init__(self):
        self.tracks = []
        self.prev_gray = None

    def update(self, frame, detections, probs, weights):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.prev_gray is not None:
            for track in self.tracks:
                track.follow_motion(self.prev_gray, gray)
        self.prev_gray = gray

        unused = list(range(len(detections)))
        for track in self.tracks:
            best_i, best_dist = None, None
            for i in unused:
                dist = np.linalg.norm(detections[i].mean(axis=0) - track.center())
                if dist < 0.5 * track.size() and (best_dist is None or dist < best_dist):
                    best_i, best_dist = i, dist
            if best_i is None:
                track.missed += 1  # ezen a képkockán a kártyakereső nem találta meg
            else:
                track.update(detections[best_i], probs[best_i], weights[best_i])
                unused.remove(best_i)

        for i in unused:  # új kártya a képen
            self.tracks.append(CardTrack(detections[i], probs[i], weights[i]))
        self.tracks = [t for t in self.tracks if not t.is_lost()]


# ---------------------------------------------------------------- Rajzolás
def draw_label(frame, text, x, y, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, 0.7, 2)
    y = max(y, th + 10)
    cv2.rectangle(frame, (x, y - th - 10), (x + tw + 10, y), color, -1)
    cv2.putText(frame, text, (x + 5, y - 5), font, 0.7, (255, 255, 255), 2, cv2.LINE_AA)


def process_frame(model, frame, device, tracker):
    """Megkeresi a kártyákat, frissíti a követést, és rárajzolja az eredményt a képre."""
    detections = find_cards(frame)
    card_images = [warp_card(frame, c) for c in detections]
    probs = predict_probs(model, card_images, device)
    # súly: élesség / SHARP_REF, 0.1 és 1 közé szorítva (az elmosódott képkocka is számít egy kicsit)
    weights = [float(np.clip(sharpness(img) / SHARP_REF, 0.1, 1.0)) for img in card_images]
    tracker.update(frame, detections, probs, weights)

    results = []
    for track in tracker.tracks:
        if not track.is_confirmed():
            continue
        label, conf = track.result()
        results.append((label, conf))
        cv2.polylines(frame, [track.corners.astype(np.int32)], True, (0, 170, 0), 3)
        x, y = track.corners[:, 0].min(), track.corners[:, 1].min()
        draw_label(frame, f"{label} ({conf:.0%})", int(x), int(y), (0, 170, 0))

    if not results:
        draw_label(frame, "Nem talalhato kartya", 10, 35, (0, 0, 200))
    return frame, card_images, results, tracker

# ---------------------------------------------------------------- Főprogram
def run_on_image(model, path, device):
    frame = cv2.imread(path)
    if frame is None:
        print("Nem sikerült beolvasni:", path)
        return
    detections = find_cards(frame)
    for corners, (label, conf) in zip(detections, predict(model, [warp_card(frame, c) for c in detections], device)):
        if conf >= MIN_CONFIDENCE:
            print(f"Talált kártya: {label}  (biztosság: {conf:.1%})")
            cv2.polylines(frame, [corners.astype(np.int32)], True, (0, 170, 0), 3)
            draw_label(frame, f"{label} ({conf:.0%})", int(corners[:, 0].min()), int(corners[:, 1].min()), (0, 170, 0))
    cv2.imshow("Kartyafelismeres", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_webcam(model, camera_index, device):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("Nem sikerült megnyitni a webkamerát:", camera_index)
        return
    # Nagyobb felbontást kérünk: így több pixel jut a kártyára, élesebb a kivágás.
    # (Ha a kamera nem tudja, a legközelebbi támogatott felbontást adja.)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    print("Kamera felbontás:", int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "x", int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    print("Webkamera elindult. Kilépés: q vagy ESC, kép mentése: s, maszkok (debug) be/ki: d")

    print("Felvétel: r (3 mp nyers képkocka a recordings mappába, minden felvétel külön almappába)")

    tracker = Tracker()  # a jelenleg követett kártyák
    last_printed = None
    show_debug = False
    record_left = 0      # hány képkockát kell még elmenteni (r gomb)
    record_index = 0
    record_dir = None
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Nem jön kép a kamerából.")
            break
        raw = frame.copy()

        if record_left > 0:
            cv2.imwrite(os.path.join(record_dir, f"frame_{record_index:03d}.jpg"), raw)
            record_index += 1
            record_left -= 1
            if record_left == 0:
                print(f"Felvétel kész: {record_index} képkocka -> {record_dir}")

        frame, card_images, results, tracker = process_frame(model, frame, device, tracker)

        # A konzolra csak akkor írunk, ha változott a felismert lapok listája
        labels = tuple(sorted(label for label, conf in results))
        if labels != last_printed:
            print("Felismert lapok:", ", ".join(labels) if labels else "-")
            last_printed = labels

        # A kiegyenesített kártyákat külön ablakban is megmutatjuk (ezt látja a modell)
        if card_images:
            cv2.imshow("Kiegyenesitett kartyak", np.hstack(card_images[:4]))

        # Debug: a három maszk, amiből a kártyát keressük (régiók | élek | világos területek)
        if show_debug:
            debug = detector_mask(raw) if detector is not None else np.hstack(make_masks(raw))
            cv2.imshow("Debug: regiok | elek | vilagos teruletek", cv2.resize(debug, None, fx=0.5, fy=0.5))

        cv2.imshow("Kartyafelismeres", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            cv2.imwrite("webcam_capture.jpg", frame)
            cv2.imwrite("webcam_raw.jpg", raw)
            print("Kép mentve: webcam_capture.jpg (eredménnyel), webcam_raw.jpg (nyers)")
        if key == ord("r") and record_left == 0:
            record_dir = os.path.join("recordings", time.strftime("%Y%m%d_%H%M%S"))
            os.makedirs(record_dir, exist_ok=True)
            record_left, record_index = 90, 0
            print("Felvétel indul (3 mp)...")
        if key == ord("d"):
            show_debug = not show_debug
            if not show_debug:
                cv2.destroyWindow("Debug: regiok | elek | vilagos teruletek")

    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Kártyafelismerés webkamerával")
    parser.add_argument("--camera", type=int, default=0, help="a webkamera sorszáma (alapból 0)")
    parser.add_argument("--image", type=str, default=None, help="kép elérési útja (webkamera helyett)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device)
    load_detector(device)
    print("Modell betöltve, eszköz:", device)

    if args.image:
        run_on_image(model, args.image, device)
    else:
        run_webcam(model, args.camera, device)


if __name__ == "__main__":
    main()
