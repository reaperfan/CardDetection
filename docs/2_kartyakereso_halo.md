# 2. háló: a kártyakereső (szegmentáló) háló és a webkamerás rendszer

> Kód: [`train_detector.py`](../train_detector.py) · Modell: `card_detector.pt` ·
> Alkalmazás: [`webcam_app.py`](../webcam_app.py)

A webkamerás alkalmazás egy **kétlépcsős rendszer**:

![Folyamatábra](images/pipeline_diagram.png)

1. **Hol a kártya?** – a kártyakereső háló pixelenként megmondja, mi kártya a képen.
2. **Kiegyenesítés** – a maszkból OpenCV-vel kiszámoljuk a kártya 4 sarkát, és perspektív transzformációval egyenes, álló téglalappá alakítjuk.
3. **Melyik lap?** – a lapfelismerő CNN (1. háló) osztályozza.
4. **Követés** – a kártyát képkockáról képkockára követjük, hogy a kiírt lap stabil legyen.

![A rendszer egy példán](images/pipeline_example.png)

---

## 2.1 Miért kell külön háló a kártya megkeresésére?

Először hagyományos OpenCV-s módszerekkel kerestük a kártyát (Canny élkeresés, kontúrok, 4 sarkú
sokszögek keresése, Otsu-küszöbölés). Ez sötét, egyszínű háttér előtt működött, valódi webkamerás képen
viszont nem:

- az **ujj** eltakarja a kártya szélét, így a körvonal nem zárt;
- a **világos fal / arc** a háttérben ugyanolyan világos, mint a kártya, összefolynak;
- a **bemozdult** képen nincsenek éles élek;
- a kártya széle összeér más tárgyak (ajtókeret, kéz) éleivel.

Kézzel írt szabályokkal ezt nem lehet minden helyzetre megoldani. Egy neurális háló viszont
**példákból megtanulja**, hogyan néz ki egy kártya, akármilyen a háttér.

> A próbálkozások teljes listája (mi nem működött, miért) és az utólagos összehasonlítás:
> [3. dokumentum: Próbálkozások, zsákutcák és döntések](3_probalkozasok_es_dontesek.md)

**Miért nem egy kész modell?** Az interneten elérhető kártyadetektorok (pl. YOLO-modellek) magukat a
lapokat ismerik fel (52 osztály), így a saját CNN-ünkre nem lenne szükség, és ismeretlen forrásból
származnak. Mi csak a kártya **helyét** akartuk megtalálni, a felismerést a saját hálónk végzi.

---

## 2.2 A háló: LRASPP MobileNetV3 (transfer learning)

| | |
|---|---|
| Feladat | **szemantikus szegmentálás**: minden pixelre megmondja, hogy kártya (1) vagy háttér (0) |
| Modell | [`lraspp_mobilenet_v3_large`](https://pytorch.org/vision/stable/models/lraspp.html) (torchvision) |
| Gerinc (backbone) | MobileNetV3-Large, **ImageNet-en előtanítva** (2.97 M paraméter) |
| Fej | LRASPP (Lite Reduced Atrous Spatial Pyramid Pooling), új, 2 osztályos (0.25 M paraméter) |
| Összesen | 3.2 M paraméter |
| Sebesség | valós idejű (640 széles bemenet, RTX 4090) |

**Transfer learning:** a gerinc már megtanulta az ImageNet 1,2 millió képén, hogyan nézzenek ki az élek,
textúrák, formák. Ezt a tudást használjuk fel, és csak a kártyakeresésre tanítjuk tovább. Így kevés
tanítással is jó eredményt kapunk.

- **MobileNetV3:** mobiltelefonra tervezett, gyors háló. *Depthwise separable* konvolúciókat használ
  (a térbeli és a csatornák közötti szűrést külön végzi), ami sokkal kevesebb számítás.
- **LRASPP fej:** a gerinc két szintjéről veszi a jellemzőket (egy részletesebb, nagyobb felbontású és
  egy durvább, „értelmesebb” szintről), és ezekből számolja a pixelenkénti eredményt. Egy globális
  átlagolás alapján „figyelmet” (attention) is számol, hogy mely csatornák fontosak.

---

## 2.3 Tanítóadat: generált képek

**Probléma:** nincs olyan adathalmazunk, ahol képeken pixelpontosan be van jelölve, hol van a kártya.
Kézzel jelölni napokig tartana.

**Megoldás:** generáljuk az adatot. Mivel mi tesszük a kártyát a képre, pontosan tudjuk, mely pixelek
kártyák. Ez lesz a címke (maszk), kézi munka nélkül.

![Generált tanítóképek](images/detector_synthetic.png)

Egy tanítókép elkészítése ([`make_sample`](../train_detector.py)):

1. **Háttér:** véletlen részlet a [MIT Indoor Scenes](https://www.kaggle.com/datasets/itsahmad/indoor-scenes-cvpr-2019)
   15 620 beltéri fotójából (szobák, emberek, bútorok, ajtók: hasonló a webkamera képéhez).
2. **0–3 kártya** a Kaggle-adathalmaz tanítóképeiből (15% eséllyel 0, hogy a háló azt is megtanulja, ha nincs kártya):
   - méret: a képmagasság 10–85%-a (közeli és messzi kártya),
   - forgatás: bármilyen szögben,
   - perspektíva: a sarkok véletlen elmozdítása (ferdén tartott kártya).
3. **„Ujjak”:** 60% eséllyel 1–3 bőrszínű ellipszis a kártya egyik szélén. Ezek a pixelek a maszkban
   **nem** kártyák, így a háló megtanulja elválasztani a kártyát a kéztől.
4. **Webkamera-hatások:** fényesség, kontraszt, színárnyalat, kis felbontás (kicsinyítés, majd
   nagyítás), életlenség, bemozdulás, zaj, JPEG-tömörítés.

Minden epochban 4000 új, sosem látott képet generálunk, így a háló nem tudja bemagolni a tanítóadatot.

---

## 2.4 Tanítás

| Beállítás | Érték |
|---|---|
| Bemenet | 384×288, ImageNet-normalizálás |
| Veszteségfüggvény | Cross-Entropy pixelenként (2 osztály) |
| Optimalizáló | AdamW, lr = 0.001, weight decay = 0.0001 |
| Learning rate | OneCycle (felfut, majd lecsökken) |
| Epochok | 20 × 4000 generált kép, batch 16 |
| Validáció | 400 rögzített (mindig ugyanolyan) generált kép |
| Mérőszám | **IoU** (Intersection over Union) |
| Idő | ~8 perc (RTX 4090) |

**IoU:** a jósolt és a valódi kártyaterület metszete osztva az uniójával. 1 = tökéletes átfedés,
0 = semmi közös.

![Tanulási görbe](images/detector_training.png)

**Végső validációs IoU: 0.917.**

![Jóslatok a validációs képeken](images/detector_predictions.png)

Az első változatban a kártyák legalább a képmagasság 20%-át töltötték ki, és kevés volt a bemozdulás.
Valódi webkamerás felvételen a kicsi, elmosódott kártyánál a maszk csak a kártya belsejét fedte, a széle
kimaradt (és vele a sarokban lévő szám). A második változatban kisebb kártyákat, erősebb bemozdulást és
kis felbontást is generáltunk. Ezzel a háló a valódi felvétel 90 képkockájából jóval többen, 40-en találta
meg a kártyát, és a maszk már a kártya szélét is lefedte.

---

## 2.5 A maszkból kártya: sarkok és kiegyenesítés (OpenCV)

1. A maszkon megkeressük a kontúrokat (`cv2.findContours`).
2. **Konvex burok** (`cv2.convexHull`): ha az ujj belelóg a kártyába, a „behorpadást” kisimítja.
3. **Sokszög-közelítés** (`cv2.approxPolyDP`) egyre durvább pontossággal, amíg 4 csúcs nem marad.
4. Ellenőrzés: a kártya oldalaránya 5:7 körüli legyen, ne érjen a kép széléhez, és elég nagy legyen.
5. **Perspektív transzformáció** (`cv2.getPerspectiveTransform` + `warpPerspective`): a ferdén látszó
   négyszöget egyenes, 250×350-es téglalappá alakítja. A fekvő kártyát állóvá fordítja.

---

## 2.6 Követés: stabil eredmény mozgás közben

Egyetlen képkocka eredménye ingadozhat (elmosódás, fény, ujj). Ezért a kártyát több képkockán át követjük:

- **Optikai áramlás (Lucas–Kanade, `cv2.calcOpticalFlowPyrLK`):** a kártyán lévő jellegzetes pontokat
  (`cv2.goodFeaturesToTrack`) megkeressük az előző képkockán, és megnézzük, hová mozdultak. Ebből
  kiszámoljuk a kártya eltolódását/elfordulását (`cv2.estimateAffinePartial2D`), és a keretet ugyanígy
  mozgatjuk. Így a keret akkor is követi a kártyát, ha a kártyakereső egy bemozdult képkockán épp nem
  találja. Az optikai áramlás feltételezi, hogy egy pont fényessége két képkocka között nem változik,
  csak a helye.
- **Élességgel súlyozott átlag:** az utolsó 10 képkocka valószínűségeit átlagoljuk, de az elmosódott
  kivágások (kis Laplace-variancia) alig számítanak. Mérés szerint 20 alatti élességnél a modell átlagos
  biztossága csak 59%, fölötte 94–97%.
- **Hiszterézis:** a lap neve 50% fölött jelenik meg, de csak 35% alatt tűnik el. Így a határ körül
  ingadozó érték nem okoz villogást, mint egy termosztátnál.
- **Megerősítés:** csak akkor írjuk ki, ha legalább 3 képkockán láttuk, így az egy képkockás hamis
  találatok nem jelennek meg.

![Követés eredménye](images/tracking_results.png)

---

## 2.7 Eredmények valódi webkamerás felvételeken

| Teszt | Eredmény |
|---|---|
| Kártya nélküli képek (szoba, természetes fotók) | **0** hamis találat |
| Seven of spades fotó | 98.7% biztosság |
| Saját joker, mozgó (külön ellenőrző felvétel) | 90-ből **88** képkockán helyes, 0 rossz |
| Two of spades, régi 640×480-as felvétel, sok bemozdulás | 90-ből 36 helyes, 0 rossz |

Fejlesztés közben az egyes lépések hatása ugyanazon a felvételen (two of spades, 90 képkocka):

| Változat | Helyesen kiírt képkockák |
|---|---|
| OpenCV-s kártyakeresés + notebook CNN | 0 |
| kártyakereső háló + notebook CNN | 0 (megtalálta, de a CNN bizonytalan volt) |
| kártyakereső háló + finomhangolt CNN | 30 |
| + optikai áramlás és élesség-súlyozás | 36 |
| *(összehasonlításként: OpenCV-s kártyakeresés + finomhangolt CNN + követés)* | *19* |

Az OpenCV-s és a hálós kártyakeresés részletes összevetése: [3. dokumentum, 3.5](3_probalkozasok_es_dontesek.md#35-utólagos-összehasonlítás-megérte-a-háló).

**Korlátok:** nagyon gyors mozgásnál a kártyán lévő pontok is elmosódnak, ilyenkor az optikai áramlás sem
tud mibe kapaszkodni. Egymást takaró kártyáknál a maszk összeolvad. Legjobban akkor működik, ha a kártya
a képmagasság kb. harmadát kitölti.
