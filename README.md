# LikunnN_Feed-Forward-Netz_A1

[![PDF-Bericht](https://img.shields.io/badge/📄_Projektbericht-PDF-red)](doc/main.pdf)

Ein kleines, abhängigkeitsfreies **Feed-Forward-Neuronales Netz** in reinem Java.
Das Projekt dient als Lehr- und Demonstrationsimplementierung für die Grundlagen
des überwachten Lernens: Forward-Pass, Backpropagation, Momentum und adaptive
Lernratensteuerung.

> **Projektbericht:** [doc/main.pdf](doc/main.pdf)

## Projektstruktur

```text
LikunnN_Feed-Forward-Netz_A1/
├── data/                          # Trainingsdaten (CSV)
│   └── xor.csv
├── doc/                           # Ausarbeitung / Dokumentation
├── src/
│   ├── main/java/NeuralNetwork/
│   │   ├── App.java               # Konsolen-Demo / Einstiegspunkt
│   │   ├── FFNeuralNetwork.java   # Netz, Vorwärtspass, Backpropagation
│   │   ├── Layer.java             # Schicht mit Gewichten, Bias, Momentum
│   │   ├── Neuron.java            # Aktivierungswert + Aktivierungsfunktion
│   │   ├── ActivationFunction.java
│   │   ├── CostFunction.java
│   │   ├── LossFunction.java
│   │   └── LearningRateScheduler.java
│   └── test/java/NeuralNetwork/
│       └── TestFFNeuralNetwork.java
└── README.md
```

## Trainingsmodi

| Modus      | Momentum | Lernrate    | Besonderheit                                                                                                                            |
|------------|----------|-------------|-----------------------------------------------------------------------------------------------------------------------------------------|
| `sgd`      | 0.0      | fest 1.0    | reines Online-SGD                                                                                                                       |
| `momentum` | 0.9      | fest 1.0    | Momentum-Term im Gewichtsupdate                                                                                                         |
| `adaptive` | 0.9      | startet 1.0 | `LearningRateScheduler` senkt die Rate, wenn sich der Fehler über 200 Epochen nicht um ≥ 0.01 verbessert (Faktor 0.5, Untergrenze 1e-5) |

Nach jeder Epoche wird der mittlere `HalfSquaredError` über alle Muster
ausgegeben. Am Ende zeigt die Demo pro Muster die Ausgabe, die
klassifizierte Klasse und das Ziel, sowie die Trefferquote.

## Vergleich FFN / RNN (Store Sales)

`NeuralNetwork.SalesComparison` vergleicht das FFN mit einem RNN
(`RecurrentNeuralNetwork`, Training per BPTT) bei der Ein-Tages-Prognose der
Verkäufe aus `data_shop/train.csv`:

```text
java -Xmx4g NeuralNetwork.SalesComparison [dir=data_shop] [mode=sgd|momentum|adaptive] [windows=7,14,28]
     [lrs=1,0.3,0.1,0.03] [hidden=16] [epochs=10] [tuneEpochs=3] [sample=300000]
     [valStart=2016-08-16] [testStart=2017-02-16] [seed=42]
```

- Aufbau: `AppConfig.parseComparison` liest die Argumente, `Trainer` trainiert beide Netze über die
  Schnittstelle `TrainableNetwork`, `Evaluator` berechnet den RMSLE, der Loss kommt aus `CostFunction`.
  Das RNN besteht wie das FFN aus `Layer` und `Neuron`; die Zustandsschicht wird je Zeitschritt
  als `Layer`-Kopie mit geteilten Gewichten entfaltet.

- Je Filiale und Produktgruppe eine Tagesreihe; fehlende Tage (`NaN`) werden von
  Nullverkäufen unterschieden, Fenster mit Lücken entfallen für beide Netze.
- Eingaben je Tag: skaliertes `log1p(sales)`, Wochentag (One-Hot), Monat (Sinus/Kosinus);
  dazu die Kalendermerkmale des Zieltags. Skalierung nur aus dem Trainingszeitraum.
- Modellwahl im Validierungszeitraum: gemeinsame Fensterlänge, Lernrate je Netz
  (gleiches Raster). `sample` = Anzahl zufällig gezogener Trainingsfälle je Epoche (`0` = alle).
- Ausgaben: `tuning_results.csv`, `training_history.csv` (Loss, RMSLE und Trainingszeit je Epoche),
  `performance.csv` (Gewichte, Trainingszeit, Durchsatz, Zeit je Prognose),
  `vergleich_ffn_rnn.png` (Verläufe, Aufwand und Beispielreihen), Test-RMSLE auf der Konsole.

## Netzarchitektur

Die demo verwendet ein Netz `2 -> 4 -> 1` mit Sigmoid-Aktivierung:

- **Eingaben:** zwei Merkmale (`x1`, `x2`).
- **Hidden-Schicht:** 4 Neuronen, Bias, Sigmoid.
- **Ausgabe:** 1 Neuron, Bias, Sigmoid; Klasse = `output ≥ 0.5`.
- **Gewichte:** Xavier-initialisiert im Bereich `±√(6 / (fanIn + fanOut))`.
- **Training:** Online-Lernen (ein Update pro Zeile), feste Reihenfolge.
- **Seed:** 42 – reproduzierbare Läufe.

Die Topologie ist in `App` fest verdrahtet, `FFNeuralNetwork` akzeptiert
aber beliebige `int[]`-Topologien.
