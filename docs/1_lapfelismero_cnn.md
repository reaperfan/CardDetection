# 1. háló: a lapfelismerő CNN (nulláról tanítva)

> Kód: [`card_classification.ipynb`](../card_classification.ipynb) · Modell: `card_cnn_best.pt`
> Webkamerás finomhangolás: [`finetune_webcam.py`](../finetune_webcam.py) → `card_cnn_webcam.pt`

Ez a projekt fő része, a beadandó követelményei erre vonatkoznak. A feladat: egy kártyalapról készült
képről megmondani, melyik lap van rajta (53 osztály: 52 francia kártya + joker). A hálót **nulláról**
építettük és tanítottuk, előtanított modell nélkül.

---

## 1.1 Az adathalmaz

[Playing Cards – Kaggle (gpiosenka)](https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification):
224×224-es színes képek, a szerző már felosztotta őket.

| Halmaz | Képek | Osztályonként |
|---|---|---|
| train | 7 624 | 108–181 (átlag ~144) |
| valid | 265 | 5 |
| test | 265 | 5 |

![Osztályeloszlás](images/nb_class_distribution.png)

Az osztályok nagyjából kiegyensúlyozottak, ezért nem kellett súlyozott loss. **A kihívás** a sok osztály
és az, hogy sok lap nagyon hasonló: a *hét kőr* és a *hét káró* csak a szimbólum alakjában, a *hat* és a
*hét* csak egy szimbólumban különbözik.

![Mintaképek](images/nb_sample_images.png)

---

## 1.2 Hibás képek kiszűrése

### Egyszerű módszer
Minden képet megnyitunk a `PIL.Image.verify()` függvénnyel (sérült fájlnál kivételt dob), és ellenőrizzük
a méretet (224×224) és a színmódot (RGB). **Eredmény:** a `cards.csv`-ben van egy hibás sor
(`train/ace of clubs/output`), ami nem létező fájlra mutat, ezt kidobtuk.

### Komplexebb módszer (OpenCV)
| Vizsgálat | Hogyan? | Miért? |
|---|---|---|
| Elmosódottság | a Laplace-szűrő varianciája (`cv2.Laplacian(...).var()`) | a Laplace-szűrő az éleket emeli ki; elmosódott képen kevés az él → kicsi a variancia |
| Üres / alig látható kép | a szürkeárnyalatos pixelek szórása | ha szinte egyszínű, nincs rajta értelmezhető kártya |
| Duplikátum, adatszivárgás | perceptuális hash (dHash, 256 bit) | ha egy tanítókép a tesztben is szerepel, a mért eredmény túl jó lenne |
| Ellentmondásos címke | azonos hash, de más címke | megtévesztő kép |

![Élesség, kontraszt, fényesség eloszlása](images/nb_quality_histograms.png)

A küszöböket a legrosszabb képek megnézése után választottuk. A legelmosódottabb képek többsége **még
felismerhető kártya** (alacsony felbontású fotó), ezért csak a legszélsőségesebbeket dobtuk ki:

![Legelmosódottabb képek](images/nb_blurriest.png)
![Legkisebb kontrasztú képek](images/nb_lowest_contrast.png)

Összesen 6 tanítóképet dobtunk ki (minőség: 3, duplikátum: 2, ellentmondásos címke: 2, egy átfedéssel).
**A teszthalmazhoz nem nyúltunk**, különben a kiértékelés nem lenne tisztességes. Train ↔ test
szivárgást nem találtunk.

![Duplikált képpárok](images/nb_duplicates.png)

---

## 1.3 Új feature-ök

A címkéből (pl. `"seven of hearts"`) három új oszlopot nyertünk ki:

- `rank` – a lap értéke (ace, two, …, king, joker) → 14 féle
- `suit` – a lap színe (clubs, diamonds, hearts, spades, joker) → 5 féle
- `is_red` – piros (kőr, káró) vagy fekete lap

![Új feature-ök](images/nb_new_features.png)

**Miért hasznos?** Egy kártya két dologból áll: *érték* + *szín*. A hálót ezekre is megtanítjuk
(**multi-task tanulás**, lásd 1.5). Így pl. a „hetes” felismerését mind a négy hetesből egyszerre
tanulja, négyszer annyi példából. A hibák elemzésénél is hasznosak: kiderül, hogy a modell az értéket
vagy a színt téveszti-e.

---

## 1.4 Előfeldolgozás

| Lépés | Mit? | Miért? |
|---|---|---|
| Átméretezés | 224×224 → **128×128** | ~3× gyorsabb tanítás, a sarokban lévő szám még jól olvasható |
| Normalizálás | csatornánként `(x − átlag) / szórás`, a **tanítóhalmazból** számolva (R,G,B átlag: 0.779, 0.731, 0.705) | a 0 körüli, hasonló nagyságrendű bemenetek stabilabbá és gyorsabbá teszik a tanítást |
| Adatbővítés | ±10° forgatás, ±8% eltolás, 0.9–1.1× nagyítás, fényesség és kontraszt 0.7–1.3× | kevés kép van osztályonként; a modell minden epochban kicsit más képet lát, így kevésbé tanul túl |
| **Nincs** tükrözés | – | a tükrözött kártya nem valósághű (a sarokban lévő betűk megfordulnának) |

Az adatbővítés a GPU-n fut, egyszerre egy egész batch-re (minden kép külön véletlen paraméterrel), így a
CPU nem lassítja a tanítást.

![Adatbővítés](images/nb_augmentation.png)

---

## 1.5 Az architektúra

![CNN architektúra](images/cnn_architecture.png)

**Egy konvolúciós blokk:** `Conv2d(3×3) → BatchNorm → ReLU → Conv2d(3×3) → BatchNorm → ReLU → MaxPool(2×2)`.
Négy ilyen blokk követi egymást, a szűrők száma 32 → 64 → 128 → 256, a képméret 128 → 64 → 32 → 16 → 8.

| Réteg | Feladata |
|---|---|
| **Conv2d** (3×3) | kis szűrőablakokkal végigpásztázza a képet és mintákat keres. Az első rétegek éleket, színfoltokat, a későbbiek szimbólumokat, számokat, figurákat ismernek fel |
| **BatchNorm2d** *(speciális)* | a réteg kimenetét batch-enként normalizálja (átlag 0, szórás 1), majd tanult skálával/eltolással alakítja → stabilabb, gyorsabb tanítás, nagyobb learning rate is használható |
| **ReLU** | nemlinearitás: `max(0, x)`. Enélkül a sok réteg egyetlen lineáris függvénnyel lenne egyenértékű |
| **MaxPool2d** | 2×2-es ablakokból a maximumot tartja meg → felezi a képméretet, kis eltolásokra érzéketlenebb |
| **Global Average Pooling** *(speciális)* | a 256 csatorna mindegyikét egyetlen számmá átlagolja (8×8 → 1) → sokkal kevesebb paraméter, mint egy Flatten + Dense, kisebb túltanulás |
| **Dropout(0.3)** *(speciális)* | tanítás közben a neuronok 30%-át véletlenszerűen kinullázza → a háló nem támaszkodhat egy-egy neuronra |
| **Linear** | teljesen összekötött réteg, a végső döntést hozza |

**Rejtett rétegek** (amelyeknél szűrő- vagy neuronszámot kell megadni): 8 konvolúciós + 1 dense = **9**.
**Paraméterek száma:** 1 258 472.

**Három kimeneti fej (multi-task):** 53 neuron (melyik kártya, ez a fő feladat), 14 neuron (érték),
5 neuron (szín). A loss:

```
loss = CE(kártya) + 0.5 · ( CE(érték) + CE(szín) )
```

---

## 1.6 Tanítás

| Beállítás | Érték | Miért? |
|---|---|---|
| Veszteségfüggvény | Cross-Entropy, a kártya-fejen *label smoothing* 0.1 | többosztályos osztályozás standard loss-a; a label smoothing miatt a modell nem lesz túl magabiztos |
| Optimalizáló | AdamW, lr = 0.001, weight decay = 0.0001 | Adam + súlycsökkentés (a nagy súlyokat bünteti → regularizáció) |
| **Dinamikus learning rate** | `ReduceLROnPlateau`: ha a validációs loss 3 epochon át nem javul, felezi | elején nagy lépésekkel gyorsan tanul, a végén kis lépésekkel finomít |
| **Early stopping** | 8 epoch javulás nélkül → leáll, és a legjobb súlyokat tölti vissza | elkerüli a túltanulást |
| Batch méret | 64 | |

A tanítás 92 epoch után állt le (early stopping), a legjobb a 84. epoch volt. Idő: kb. 4 perc (RTX 4090).

![Tanulási görbék](images/nb_learning_curves.png)

**Nincs túltanulás:** a tanító és a validációs görbék együtt mozognak. **Nincs alultanulás:** mindkét
pontosság magas. A tanítópontosság kicsit a validációs alatt van, mert tanításkor rontott (bővített)
képeken és bekapcsolt dropouttal mérünk.

---

## 1.7 Kiértékelés a teszthalmazon

A teszthalmazt a tanítás során egyszer sem használtuk.

| Mutató | Érték |
|---|---|
| Accuracy | 0.977 |
| Precision (macro) | 0.981 |
| Recall (macro) | 0.977 |
| **F1-score (macro)** | **0.977** |
| Érték-fej pontossága | 0.985 |
| Szín-fej pontossága | 0.985 |

- **Precision:** ha a modell azt mondja, hogy „X”, az esetek hány százalékában van igaza? `TP / (TP + FP)`
- **Recall:** az X osztályú képek hány százalékát találja meg? `TP / (TP + FN)`
- **F1:** a kettő harmonikus közepe, `2·P·R / (P + R)`. Csak akkor magas, ha mindkettő az.
- **Macro átlag:** az osztályonkénti értékek sima átlaga, így minden osztály egyformán számít.

![Osztályonkénti F1](images/nb_per_class_f1.png)

### Tévesztési mátrix
A sorok a valódi, az oszlopok a jósolt osztályok. Az átlón vannak a helyes találatok.

![Tévesztési mátrix](images/nb_confusion_matrix.png)

Érték és szín szerint összevonva könnyebben olvasható:

![Tévesztési mátrix érték és szín szerint](images/nb_confusion_rank_suit.png)

### Hibás jóslatok
265 tesztképből 6 hibás:

![Hibásan osztályozott képek](images/nb_misclassified.png)

Tipikus okok:
- **szomszédos értékek azonos színnel** (hatos ↔ nyolcas): csak egy-két szimbólum különbözik, ami 128×128-on elmosódhat;
- **azonos érték, hasonló szín** (kőr ↔ káró, treff ↔ pikk): kis méretben hasonló szimbólumok;
- **szokatlan dizájn** (színes háttér, művészi rajz, kopott papír), amiből kevés tanítókép van;
- a tévesztéseknél a modell **biztossága jellemzően alacsony**, vagyis maga is „bizonytalan”.

---

## 1.8 Finomhangolás webkamerás képekhez

A notebook modellje éles, jól kivágott képeken tanult. A webkamera képe viszont gyakran elmosódott, kis
felbontású, zajos, és a kártyakereső sem vágja ki pixelpontosan. Ezt hívják **domain gap**-nek: más az
adat, mint tanításkor. A webkamerás kivágásokon a modell bizonytalan lett:

![Élesség és biztosság](images/sharpness_confidence.png)

**Megoldás – finomhangolás (fine-tuning):** a notebook modelljét vesszük kiindulásnak (nem nulláról
tanítunk), és ugyanazokon a tanítóképeken tanítjuk tovább, de minden képet szándékosan „elrontunk”
úgy, ahogy a webkamera teszi:

![Webkamera-szerű rontások](images/finetune_degradations.png)

- pontatlan kivágás (a sarkok ±8%-os eltolása),
- kis felbontás (24–80 px szélesre kicsinyítés, majd vissza),
- életlenség és bemozdulás,
- fény-, kontraszt- és színárnyalat-változás, zaj, JPEG-tömörítés,
- 180°-os forgatás (fejjel lefelé ugyanaz a lap).

Kis learning rate (0.0003, koszinuszos csökkentéssel), 12 epoch, kb. 3 perc.

### Saját pakli: a joker
Minden pakli jokere más. A saját paklink jokerét („The Jolly Joker”) a modell nem látta, ~20%-os
biztossággal ismerte fel. Webkamerás felvételből a kártyakereső hálóval kivágtuk (lásd
[`collect_own_photos.py`](../collect_own_photos.py)): az egyik felvétel 55 képe a tanításhoz, egy **másik**
felvétel 59 képe ellenőrzéshez került.

![Joker összehasonlítás](images/joker_comparison.png)

A saját képeket 4× súllyal vettük be. (10×-es súllyal a modell „rászokott” a jokerre, és egy elmosódott
two of spades-t is jokernek mondott.)

![Finomhangolás görbéi](images/finetune_curves.png)

| Validációs pontosság | Notebook modell | Finomhangolt |
|---|---|---|
| tiszta Kaggle-képek | 97.7% | 98.1% |
| rontott Kaggle-képek | 83.4% | 94.0% |
| saját joker (külön felvétel) | 28.8% | 100% |

A notebook modellje (`card_cnn_best.pt`) változatlan maradt, a beadandó eredményei arra vonatkoznak.
