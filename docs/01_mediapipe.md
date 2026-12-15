# ÖGS Übersetzer

## Projekidee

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

## Fragen beantworten

### 1. Welche Landmarks (Indizes) sind für deine Klassen vermutlich besonders wichtig? Warum?

Die Fingerspitzen und das Handgelenk. Daran sieht man, welche Finger ausgestreckt sind und welche
nicht. Genau das unterscheidet die Buchstaben. Besonders wichtig ist der Daumen, weil sich viele
Buchstaben nur beim Daumen unterscheiden.

### 2. Warum hängen die Rohkoordinaten nicht nur von der Pose ab, sondern auch davon, wo im Bild und wie weit weg sie gezeigt wird? Warum ist das für einen Klassifikator ein Problem?

Die Koordinaten beziehen sich auf das ganze Bild und nicht auf die Hand.
Wenn ich die gleiche Geste woanders im Bild oder näher an der Kamera zeige, kommen ganz andere Zahlen heraus.
Das Modell denkt dann, es ist eine andere Geste.

### 3. Welchen Running Mode verwendest du für die Live-Anwendung, welchen für gespeicherte Bilder? Begründe

Wir verwende die Live-Anwendung, weil eil MediaPipe sich dabei die vorherigen Bilder merkt und so schneller
und stabiler ist. Für gespeicherte Bilder verwenden wir `IMAGE`, weil jedes Bild für sich allein steht.

### 4. Wird dein Kamerabild gespiegelt angezeigt? Welche Auswirkung hat das auf die Landmarks bzw.die Händigkeit?

Ja, damit es sich wie ein Spiegel anfühlt. Wenn MediaPipe das gespiegelte Bild bekommt, sind links
und rechts vertauscht. Die rechte Hand wird dann als linke erkannt.