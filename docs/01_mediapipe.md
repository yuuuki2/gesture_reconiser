# ÖGS Übersetzer

## Projektidee

> Die Anwendung übersetzt die Österreichische Gebärdensprache (ÖGS) in Text, damit gehörlose
> Menschen auch mit Personen ohne ÖGS-Kenntnisse kommunizieren können.

### Projektsteckbrief

| | |
| --- | --- |
| **Ziel** | Buchstaben des ÖGS-Fingeralphabets live über die Webcam erkennen und als Text anzeigen |
| **Eingabe** | Webcam-Bild |
| **Bestehendes Modell** | MediaPipe Hand Landmarker |
| **Eigenes Modell** | Keras-ANN, klassifiziert die Landmarks in einen Buchstaben |
| **Ausgabe** | erkannter Buchstabe + Konfidenz |
| **Klassen** | `a`, `b`, `c`, `l`, `y`, ... `nichts` |

## Team

* **Sascha**
* **Levi**

## Beobachtungen (1b)

Gemessen mit `src/01_explore.py` (Running Mode `VIDEO`, `num_hands=2`, Laptop-Webcam).

### Struktur von `result`

* `result.hand_landmarks`: Liste der erkannten Hände, jede Hand ist eine Liste mit **21 Landmarks**
* jeder Landmark hat die Attribute `x`, `y`, `z` (dazu `visibility` und `presence`, die beim Hand Landmarker immer 0.0 sind)
* `result.handedness`: pro Hand `Left` oder `Right` mit einem Score (0–1)
* `x` und `y` sind auf Bildbreite bzw. -höhe normalisiert (0–1), `z` ist die Tiefe relativ zum Handgelenk
  (das Handgelenk selbst hat z ≈ 0)

### Geschwindigkeit

| Messung | Wert |
| --- | --- |
| MediaPipe-Inferenzzeit | ca. **19–25 ms** pro Frame (Mittel ca. 23 ms) |
| Bildrate | ca. **30 FPS** (Einzelmessungen schwanken zwischen 18 und 41 FPS) |

### Tests

| Test | x-Bereich | y-Bereich | Score | Beobachtung |
| --- | --- | --- | --- | --- |
| normaler Abstand | 0.328 – 0.699 | 0.230 – 0.782 | 0.96 | Hand wird sicher erkannt |
| sehr nah | 0.164 – 0.872 | **-0.038 – 0.989** | 0.94 | Hand füllt fast das ganze Bild, y liegt teilweise **außerhalb von 0–1** → Punkte außerhalb des Bildes werden geschätzt |
| weit weg | 0.373 – 0.512 | 0.499 – 0.676 | 0.81 | Hand ist sehr klein, Score sinkt |
| Hand am linken Bildrand (Anzeige) | 0.750 – 0.998 | 0.358 – 0.762 | 0.70 | Score sinkt deutlich, Hand ist teilweise abgeschnitten |
| Hand am rechten Bildrand (Anzeige) | 0.001 – 0.248 | 0.318 – 0.762 | 0.98 | |
| zwei Hände | Left: 0.662 – 0.823, Right: 0.434 – 0.612 | | 0.61 / 0.98 | beide Hände werden gefunden, eine davon mit niedrigem Score |
| keine Hand | – | – | – | `hand_landmarks` ist eine leere Liste, nichts wird gezeichnet |

**Abstand:** Bei gleicher Geste ist die Hand nah ca. 0.71 breit (in x), weit weg nur ca. 0.14,
also etwa **5-mal kleiner**. Auch der z-Bereich ändert sich (nah -0.23, fern -0.04).

**Position:** Dieselbe Geste am linken bzw. rechten Bildrand ergibt für das Handgelenk x = 0.94 bzw. x = 0.14.
Die Zahlen sind völlig verschieden, obwohl die Pose gleich ist.

**Spiegelung:** MediaPipe bekommt das Originalbild, nur die Anzeige ist gespiegelt. Deshalb liegt die Hand,
die in der Anzeige links ist, im Originalbild rechts (x nahe 1). Die Händigkeit (`Left`/`Right`) stimmt
mit der echten Hand überein.

## Fragen beantworten

### 1. Welche Landmarks (Indizes) sind für deine Klassen vermutlich besonders wichtig? Warum?

Die Fingerspitzen und das Handgelenk. Daran sieht man, welche Finger ausgestreckt sind und welche
nicht. Genau das unterscheidet die Buchstaben. Besonders wichtig ist der Daumen, weil sich viele
Buchstaben nur beim Daumen unterscheiden.

### 2. Warum hängen die Rohkoordinaten nicht nur von der Pose ab, sondern auch davon, wo im Bild und wie weit weg sie gezeigt wird? Warum ist das für einen Klassifikator ein Problem?

Die Koordinaten beziehen sich auf das ganze Bild und nicht auf die Hand.
Wenn ich die gleiche Geste woanders im Bild oder näher an der Kamera zeige, kommen ganz andere Zahlen heraus.
Das Modell denkt dann, es ist eine andere Geste.
Bei unserer Messung war die Hand nah ca. 0,71 breit, weit weg nur 0,14 (5-mal kleiner). Am linken bzw.
rechten Bildrand war x vom Handgelenk 0,94 bzw. 0,14. Deshalb müssen wir später in `features.py` die
Position (Handgelenk als Ursprung) und die Größe herausrechnen.

### 3. Welchen Running Mode verwendest du für die Live-Anwendung, welchen für gespeicherte Bilder? Begründe

Für die Live-Anwendung verwenden wir den Running Mode `VIDEO`, weil MediaPipe sich dabei die
vorherigen Bilder merkt und dadurch schneller und stabiler ist. Für gespeicherte Bilder verwenden wir `IMAGE`, weil jedes Bild für sich allein steht.

### 4. Wird dein Kamerabild gespiegelt angezeigt? Welche Auswirkung hat das auf die Landmarks bzw. die Händigkeit?

Ja, damit es sich wie ein Spiegel anfühlt. Wenn MediaPipe das gespiegelte Bild bekommt, sind links
und rechts vertauscht. Die rechte Hand wird dann als linke erkannt. Deshalb bekommt MediaPipe bei uns das Originalbild, nur die Anzeige wird gespiegelt. So stimmt die Händigkeit.