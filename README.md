# Kártyalap-felismerés konvolúciós neurális hálóval

Beadandó projekt: **osztályozó CNN** PyTorch-csal, **nulláról** (előtanított modell nélkül), a
[Playing Cards](https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification) adathalmazon
(53 osztály: 52 francia kártyalap + joker). Kiegészítésként egy **webkamerás alkalmazás**, ami élő képen
megtalálja és felismeri a kártyákat.

| | Teszt eredmény |
|---|---|
| **Macro F1-score** | **0.977** |
| Accuracy | 0.977 |
| Precision / Recall (macro) | 0.981 / 0.977 |
| Hibás a 265 tesztképből | 6 |

![A rendszer működése egy példán](docs/images/pipeline_example.png)

## Tartalom

| Fájl | Mi ez? |
|---|---|
| [`card_classification.ipynb`](card_classification.ipynb) | **A beadandó**: adatfeltárás, tisztítás, előfeldolgozás, a CNN felépítése, tanítása és kiértékelése (a kimenetek mentve) |
| [`docs/1_lapfelismero_cnn.md`](docs/1_lapfelismero_cnn.md) | **Részletes leírás az 1. hálóról** (lapfelismerő CNN): mit, miért, hogyan |
| [`docs/2_kartyakereso_halo.md`](docs/2_kartyakereso_halo.md) | **Részletes leírás a 2. hálóról** (kártyakereső) és a webkamerás rendszerről |
| [`docs/3_probalkozasok_es_dontesek.md`](docs/3_probalkozasok_es_dontesek.md) | **Próbálkozások és zsákutcák**: mely módszerek nem működtek (élkeresés, küszöbölés, kontúrok…), miért, és miért lett a megoldás egy második háló |
| [`webcam_app.py`](webcam_app.py) | webkamerás alkalmazás |
| [`train_detector.py`](train_detector.py) | a kártyakereső háló tanítása generált képeken |
| [`finetune_webcam.py`](finetune_webcam.py) | a lapfelismerő finomhangolása webkamerás képekhez |
| [`collect_own_photos.py`](collect_own_photos.py) | saját kártyafotók kivágása webkamerás felvételből |
| `card_cnn_best.pt` | a notebookban tanított modell |
| `card_cnn_webcam.pt` | ugyanez, webkamerás képekre finomhangolva |
| `card_detector.pt` | a kártyakereső háló |

---

## 1. háló: a lapfelismerő CNN (a beadandó)

> Részletesen: [docs/1_lapfelismero_cnn.md](docs/1_lapfelismero_cnn.md)

### Adatok és tisztítás

7 624 tanító-, 265 validációs és 265 tesztkép, osztályonként 108–181 tanítókép. Az osztályok nagyjából
kiegyensúlyozottak. **A kihívás** a sok osztály és az, hogy sok lap nagyon hasonló (pl. *hét kőr* ↔ *hét káró*).

![Osztályeloszlás](docs/images/nb_class_distribution.png)

- **Egyszerű hibaszűrés:** sérült fájl (`PIL.verify`), méret, színmód → 1 hibás bejegyzés a csv-ben.
- **Komplex hibaszűrés (OpenCV):** elmosódottság (Laplace-variancia), üres kép (pixelszórás), duplikátumok
  és train ↔ test adatszivárgás (perceptuális hash), ellentmondásos címkék → 6 tanítókép kidobva.
  A teszthalmazhoz nem nyúltunk.

![Legelmosódottabb képek](docs/images/nb_blurriest.png)

- **Új feature-ök:** a címkéből `rank` (érték), `suit` (szín), `is_red`. A modell ezeket is megtanulja
  (multi-task), így pl. a „hetest” mind a négy hetesből egyszerre tanulja.
- **Előfeldolgozás:** 128×128-ra méretezés, normalizálás a tanítóhalmaz átlagával és szórásával,
  adatbővítés (forgatás, eltolás, nagyítás, fényesség, kontraszt; tükrözés nélkül).

![Adatbővítés](docs/images/nb_augmentation.png)

### Architektúra

![CNN architektúra](docs/images/cnn_architecture.png)

- **8 konvolúciós + 1 dense rejtett réteg** (32 → 64 → 128 → 256 szűrő), 1,26 M paraméter
- **Speciális rétegek:** BatchNorm (stabil tanítás), Dropout (túltanulás ellen), Global Average Pooling
  (kevés paraméter)
- **3 kimeneti fej:** 53 kártya (fő feladat) + 14 érték + 5 szín

### Tanítás

AdamW, label smoothing, **dinamikus learning rate** (`ReduceLROnPlateau`) és **early stopping**
(8 epoch türelem). 92 epoch után állt le, kb. 4 perc egy RTX 4090-en.

![Tanulási görbék](docs/images/nb_learning_curves.png)

A tanító és a validációs görbék együtt mozognak, tehát nincs túltanulás, és mindkettő magas, tehát nincs
alultanulás sem.

### Kiértékelés

![Osztályonkénti F1](docs/images/nb_per_class_f1.png)

![Tévesztési mátrix érték és szín szerint](docs/images/nb_confusion_rank_suit.png)

A teljes 53×53-as tévesztési mátrix a [részletes leírásban](docs/1_lapfelismero_cnn.md#tévesztési-mátrix) van.

![Hibásan osztályozott képek](docs/images/nb_misclassified.png)

A hibák jellemzően nagyon hasonló lapoknál (szomszédos értékek azonos színnel, kőr ↔ káró) és szokatlan
dizájnú lapoknál fordulnak elő, és ilyenkor a modell biztossága is alacsony.

---

## Webkamerás alkalmazás: két háló együtt

> Részletesen: [docs/2_kartyakereso_halo.md](docs/2_kartyakereso_halo.md)

![Folyamatábra](docs/images/pipeline_diagram.png)

1. **Hol a kártya?** – a **2. háló** (kártyakereső) pixelenként megmondja, mi kártya.
2. **Kiegyenesítés** – OpenCV: a maszkból 4 sarok, majd perspektív transzformáció.
3. **Melyik lap?** – az **1. háló** (a saját CNN), webkamerás képekre finomhangolva.
4. **Követés** – optikai áramlás és élességgel súlyozott átlag, hogy mozgás közben se ugráljon.

### 2. háló: kártyakereső (transfer learning)

Először hagyományos OpenCV-s módszerekkel kerestük a kártyát (Canny élkeresés, Otsu-küszöbölés, kontúrok,
CLAHE-alapú régiók). Ezek valódi webkamerán nem működtek megbízhatóan: az ujj eltakarja a kártya szélét,
a világos fal összefolyik a kártyával, a bemozdult képen nincsenek élek, és minden javítás egy másik
esetet rontott el. Ezért egy **szegmentáló hálót** tanítottunk: a torchvision **LRASPP MobileNetV3**
modelljét, **ImageNet-en előtanított** gerinccel (3,2 M paraméter).

![OpenCV-s maszkok vs. a háló maszkja](docs/images/opencv_vs_nn.png)

| Ugyanazon a valódi felvételen, ugyanazzal a lapfelismerővel | OpenCV | Háló |
|---|---|---|
| kicsi, elmosódott kártya (two of spades, 90 képkocka) | 19 helyes | **36 helyes** |
| hamis találat kártya nélkül | 1 | **0** |
| feldolgozási idő | 42–74 ms | **23–32 ms** |

A próbálkozások teljes listája, a zsákutcák és a döntés indoklása:
**[docs/3_probalkozasok_es_dontesek.md](docs/3_probalkozasok_es_dontesek.md)**.

Kézzel jelölt adat nem volt, ezért **generáltuk**: beltéri fotókra ferdén ráillesztett kártyák, „ujjak”,
elmosódás, zaj. Mivel mi tesszük oda a kártyát, a pontos maszk (címke) is megvan.

![Generált tanítóképek](docs/images/detector_synthetic.png)

![Jóslatok](docs/images/detector_predictions.png)

Validációs **IoU: 0.917** (a jósolt és a valódi kártyaterület átfedése), kb. 8 perc tanítás.

### A lapfelismerő finomhangolása

A webkamera képe elmosódottabb, mint a tanítóképek, ezért a notebook modelljét szándékosan „elrontott”
képeken tanítottuk tovább (a notebook modellje változatlan maradt). A saját paklink jokerét
(ami másképp néz ki, mint az adathalmazéi) is megtanulta, webkamerás felvételekből kivágott képek alapján.

![Finomhangolás](docs/images/finetune_curves.png)

### Követés és eredmények valódi felvételeken

![Követés eredménye](docs/images/tracking_results.png)

- 0 hamis találat kártya nélküli képeken
- mozgó jokernél 90 képkockából 88-on helyes, rossz címke egyszer sem

---

## Futtatás

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

jupyter notebook card_classification.ipynb   # a beadandó (adatletöltés automatikus, ~4 perc GPU-n)
python webcam_app.py                         # webkamerás alkalmazás (a betanított modellekkel)
```

A webkamerás app billentyűi: `q` kilépés, `s` kép mentése, `d` maszk megjelenítése, `r` 3 mp-es felvétel.
Legjobban akkor működik, ha a kártya a képmagasság kb. harmadát kitölti.

A modellek újratanítása (nem kötelező, a betanított fájlok a repóban vannak):

```bash
python train_detector.py                                            # kártyakereső (~8 perc)
python collect_own_photos.py recordings/<felvétel> <lap neve> train  # saját fotók (opcionális)
python finetune_webcam.py                                           # finomhangolás (~3 perc)
```

GPU-n a tanítás nem teljesen determinisztikus, újrafuttatáskor az eredmények kicsit eltérhetnek.

---

## Konklúzió

- Egy viszonylag kicsi (1,26 M paraméteres), **nulláról tanított CNN** is ~98%-os macro F1-score-t ér el
  53 osztályon. Ehhez a legfontosabb elemek: az adatbővítés (a kevés kép miatt), a BatchNorm, a dinamikus
  learning rate és az early stopping.
- A megmaradt hibák nagyon hasonló lapok között és szokatlan dizájnoknál fordulnak elő.
- **Valódi webkamerás képen** a tesztpontosság önmagában nem elég: más az adat (elmosódás, kis felbontás,
  háttér, kéz), mint tanításkor. Ezt három lépés oldotta meg: egy **külön kártyakereső háló**
  (transfer learning, generált tanítóadattal), a lapfelismerő **finomhangolása** webkamera-szerű képekre,
  és a **követés** (optikai áramlás, élességgel súlyozott átlag).
