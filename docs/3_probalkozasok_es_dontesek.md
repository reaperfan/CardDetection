# 3. Próbálkozások, zsákutcák és döntések

Ez a dokumentum a webkamerás alkalmazás fejlesztésének menetét írja le: mivel próbálkoztunk, mi nem
működött és miért, és miért lett a végső megoldás egy második neurális háló. A notebookban lévő
lapfelismerő CNN-t ([1. dokumentum](1_lapfelismero_cnn.md)) ez nem érinti.

---

## 3.1 Az alapprobléma

A notebook CNN-je a teszthalmazon ~98%-os, de a teszthalmaz képei **előre kivágott, éles kártyák**.
Élő webkamerán előbb meg kell találni a kártyát a képen, és a kép is rosszabb:

- a kártyát kézben tartjuk, az **ujj** eltakarja a szélét;
- a háttérben **világos fal, ajtó, arc** van, ami ugyanolyan világos, mint a kártya;
- a webkamera képe **túlexponált, zajos**, a mozgó kártya **bemozdul**;
- a kártya gyakran **kicsi** a képen (a régi 640×480-as képen ~90×110 pixel).

---

## 3.2 Az út időrendben

| # | Próbálkozás | Mit csinál? | Eredmény | Miért nem volt elég? |
|---|---|---|---|---|
| 1 | **Canny élkeresés + külső kontúrok** | élek → zárt kontúrok → 4 sarkú, konvex, kártya-arányú sokszög | generált teszten 28/30, **valódi webkamerán 0** | az ujj megszakítja a körvonalat, a halvány kártyaszél (fehér a fehéren) nem ad élt |
| 2 | **+ Otsu-küszöb, konvex burok, iteratív sokszög-közelítés** | a világos területeket is nézi; a burok kisimítja az ujj okozta „behorpadást” | nehéz generált teszten 22/24 | **hamis találatok**: a fal és az ajtó egy nagy világos foltként „kártya” lett |
| 3 | **+ szűrők** | a kép szélét érintő, túl nagy kontúr nem kártya; 50%-os biztosság alatt nem jelzünk | üres szobában 0 hamis találat | a kártya mellett álló ajtókeret élei összeértek a kártya éleivel |
| 4 | **Belső kontúrok (RETR_LIST), kisebb élösszevonás** | a kártya „lyukként” is megtalálható egy nagy kontúrban | szobás teszt 9/18 → 11/18 | fehér kártya fehér falon továbbra sem |
| 5 | Fix Canny-küszöbök világos képre | – | **rosszabb lett** (11 → 9/18), visszaállítva | a küszöböt egy helyzetre hangolva máshol romlik |
| 6 | **CLAHE + „régiók”** | helyi kontrasztjavítás, majd az élek által határolt területek | a valódi fotón 98% | élőben **villogott** és **rossz lapot** mondott (two of spades helyett ace of spades) |
| 7 | Fix keret a kép közepén | a felhasználó a keretbe tartja a kártyát | stabil, de nem automatikus | **elvetettük**: nem valódi megoldás, csak megkerüli a problémát |
| 8 | **Követés + hiszterézis + 1280×720** | átlag az utolsó 10 képkockán; 50% fölött jelenik meg, 35% alatt tűnik el | szimulált remegésnél 56/75 → 75/75 | a felvételen továbbra is **0/90** helyes kiírás |
| 9 | Felvétel-elemzés képkockánként | `r` gombbal 90 nyers képkocka mentése, majd elemzés | lásd 3.3 | – |
| 10 | Konvex burok területe nyitott vonalra | ha a körvonal csak 3 oldalon látszik, a burok kiadja a téglalapot | néhány képkockán megtalálta, de **13–26%** biztossággal | lásd 3.3 |

### A hiba megtalálása: mit mutatott a felvétel?

A 9. lépésben a webkamerás felvételt képkockánként elemeztük. Három dolog derült ki:

1. **A kártyakereső jelöltjeinek nagy része szemét volt:** az arc, sötét foltok, a fal egy-egy darabja.
   Ezeket a lapfelismerő 10–25%-os biztossággal „ace of hearts”-nak mondta, és csak a biztosság-szűrő
   dobta ki őket.
2. **A „régiók” maszkon a kártya összeolvadt a kézzel**, mert mindkettő világos. A kártya és a kéz
   együtt egy 188 pixel széles foltot adott.
3. **Ha kézzel, jó helyen vágtuk ki a kártyát, a CNN helyesen felismerte** (two of spades, 62%). A
   modell tehát nem volt rossz, csak a kivágás rossz és a kép elmosódott.

A kézzel írt szabályokat lépésről lépésre foltozgattuk (1–10. lépés). Minden javítás megoldott egy
esetet, de vagy újat rontott el (5. lépés), vagy új hibát hozott (2. lépés: hamis találatok).

---

## 3.3 A döntés: második neurális háló a kártya megkeresésére

### Miért háló?

A kézzel írt szabályok (élkeresés, küszöbök, kontúrok) **egy-egy jellemzőre** építenek (él,
világosság). Ha az a jellemző az adott képen hiányzik (bemozdulás → nincs él; fehér fal → nincs
világosságkülönbség), a módszer elbukik. Egy neurális háló viszont **sok jellemzőt együtt** használ
(forma, textúra, a kártyán lévő rajzolat, a környezet), és **példákból** tanulja meg, mi a kártya.
A nehéz eseteket (ujj, világos háttér, elmosódás) egyszerűen beletesszük a tanítóképekbe.

### Miért nem egy kész modell?

Kerestünk letölthető kártyadetektort. Vannak YOLO-alapú modellek (pl. Hugging Face-en), de:

- ezek **maguk ismerik fel a lapot** (52 osztály), így a saját CNN-ünkre nem lenne szükség;
- a jelölt dobozok sokszor csak a **sarokban lévő kis jelet** fedik, nem az egész kártyát, így nem
  kapnánk meg a 4 sarkot a kiegyenesítéshez;
- ismeretlen forrásból származó súlyfájlok (a `.pt` betöltése kódot is futtathat), AGPL licenc.

### Miért szegmentálás, és miért ez a háló?

- **Szegmentálás** (minden pixel: kártya vagy nem), nem doboz-detektálás: a pixelmaszkból pontosan
  kiszámolható a 4 sarok, így a kártya kiegyenesíthető. A meglévő OpenCV-s sarokkereső kód
  változatlanul maradhatott, csak jobb maszkot kapott.
- **LRASPP MobileNetV3:** kicsi és gyors (valós idejű), és a torchvision része, megbízható forrásból,
  ImageNet-en előtanított gerinccel (transfer learning).
- **Generált tanítóadat:** kézzel jelölt adat nem volt, a generált képeknél viszont a címke (maszk)
  ingyen megvan.

Részletek: [2. dokumentum](2_kartyakereso_halo.md).

![OpenCV-s maszkok vs. a háló maszkja](images/opencv_vs_nn.png)

A fenti generált képen jól látszik, mennyire „zajosak” a kézzel írt maszkok: az Otsu-küszöbnél a kártya
a világos ablakkal és fallal egy foltba olvad, a „régiók” maszk tele van apró területekkel, a Canny
bemozdulásnál szinte semmit nem talál. A háló maszkja tiszta, és az ujjat is elválasztja a kártyától.

---

## 3.4 További zsákutcák a háló után

| Próbálkozás | Probléma | Megoldás |
|---|---|---|
| Kártyakereső **1. változat** (kártyák a képmagasság ≥20%-a, kevés bemozdulás) | kicsi, elmosódott kártyánál a maszk csak a kártya **belsejét** fedte, a széle és vele a sarokban lévő szám kimaradt | 2. változat: kisebb kártyák (10%-tól), erősebb bemozdulás, kis felbontás szimulálása |
| Háló + a notebook CNN-je | a kártya meglett, de a CNN az elmosódott kivágásokra csak 10–20%-ot adott → **még mindig 0/90** | a lapfelismerő **finomhangolása** rontott képeken ([1. dokumentum, 1.8](1_lapfelismero_cnn.md#18-finomhangolás-webkamerás-képekhez)) → 30/90 |
| Saját joker 10×-es súllyal a finomhangolásban | a modell „rászokott” a jokerre: egy elmosódott two of spades-t 4 képkockán jokernek mondott | 4×-es súly → 0 téves |
| Követés csak a középpont alapján | mozgás közben elvesztette a kártyát, a bemozdult képkockák lerontották az átlagot | **optikai áramlás** + **élességgel súlyozott átlag** → mozgó jokernél 63 → 88/90 |

---

## 3.5 Utólagos összehasonlítás: megérte a háló?

A végén mindkét kártyakeresőt lemértük ugyanazokon a valódi felvételeken, **ugyanazzal a finomhangolt
lapfelismerővel és követéssel**, hogy csak a kártyakeresés különbözzön:

| Felvétel (90 képkocka) | OpenCV-s kártyakeresés | Kártyakereső háló |
|---|---|---|
| Two of spades (régi, 640×480, kicsi és elmosódott) | 19 helyes | **36 helyes** |
| Joker, ellenőrző felvétel | 88 helyes | 88 helyes |
| Joker, tanító felvétel* | **88 helyes** | 76 helyes |
| Rossz címke összesen | 0 | 0 |
| Hamis találat kártya nélküli képeken | 1 | **0** |
| Feldolgozási idő | 42–74 ms / képkocka | **23–32 ms / képkocka** |

\* Ennek a felvételnek a képeit a finomhangolás is használta, ezért ez az összehasonlítás kevésbé megbízható.

**Mit tanultunk ebből?** Ez fontos és őszinte eredmény: **az eredeti kudarc nagyobb része a lapfelismerő
domain gap-jéből jött** (éles képeken tanult, elmosódottakat kapott), nem csak a kártyakeresésből. A
finomhangolás után a régi OpenCV-s módszer is sokkal jobban működik. A háló előnyei mégis egyértelműek:

- **tiszta jelöltek:** a háló jelöltjeinek szinte mindegyike valódi kártya (pl. 55 jelöltből 55 helyes),
  míg az OpenCV szinte minden képkockán talál „valamit” (83–90 jelölt 90 képkockán), amit a
  lapfelismerőnek kell kiszűrnie;
- **nincs hamis találat**, nem kell a biztosság-szűrőre hagyatkozni;
- **kétszer gyorsabb**, mert kevesebb jelöltet kell osztályozni;
- **jobb kicsi, elmosódott kártyánál**, ahol a kézzel írt szabályok a leggyengébbek.

Ha újrakezdenénk, **először a felvétel-elemzést** (3.2, 9. lépés) végeznénk el: az egyes lépések
(kártyakeresés, kivágás, osztályozás) külön mérése hamarabb megmutatta volna, hogy a hiba két helyen van.
