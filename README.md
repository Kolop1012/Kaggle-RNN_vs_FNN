# Kaggle – RNN vs. FNN

Vergleich eines mehrschichtigen Feedforward-Netzes (FFN) mit einem einfachen
rekurrenten Netz (Elman-RNN, BPTT) bei der Ein-Tages-Prognose von
Store-Sales-Zeitreihen. Beide Netze sind vollständig in reinem Java
implementiert – ohne externe Machine-Learning-Bibliotheken.

```text
src/main/java/NeuralNetwork/
├── Main.java                 einziger Einstieg für den FFN/RNN-Vergleich
├── config/                   CLI-Parsing
│   ├── ComparisonConfig.java    Einstellungen des Vergleichs
│   └── TrainMode.java           SGD / MOMENTUM / ADAPTIVE
├── data/                     Daten und Vorverarbeitung
│   ├── CsvParser.java           CSV-Laden, One-Hot, Pfadvalidierung
│   ├── Dataset.java             Feature-/Target-Extraktion
│   ├── SalesSeries.java         Store-Sales-Reihen aus train.csv
│   ├── SalesWindows.java        Prognosefälle als Samples
│   ├── Samples.java             Interface Input/Target
│   ├── Scaler.java              Min-Max-Skalierung
│   └── ShopData.java            Store-Sales-Feature-Engineering
├── eval/
│   └── Evaluator.java        Genauigkeit, RMSLE, Vorhersagen
├── experiment/               Vergleichs-Lauf und seine Helfer
│   ├── SalesComparison.java     FFN-vs-RNN-Orchestrierung
│   ├── ModelSelector.java       Rastersuche auf der Validierung
│   ├── ExampleFinder.java       Beispielreihen für den Plot
│   ├── ReportWriter.java        CSV-Ausgaben
│   └── Run.java                 Ein Trainingslauf (Ergebnis-Record)
├── model/
│   ├── ActivationFunction.java  LINEAR, SIGMOID, RELU, TANH
│   ├── Layer.java               Schicht inkl. Gewichte & Update
│   ├── LossFunction.java        HALF_SQUARED_ERROR, MEAN_SQUARED_ERROR
│   ├── Neuron.java              Aktivierungswert + Funktion
│   ├── TrainableNetwork.java    gemeinsamer Vertrag FFN/RNN
│   ├── FFNeuralNetwork.java     mehrschichtiges Feedforward-Netz
│   └── RecurrentNeuralNetwork.java  Elman-RNN mit BPTT
├── train/
│   ├── Trainer.java             Trainingsschleife, Shuffle, Validierung
│   └── LearningRateScheduler.java  Lernratenreduktion bei Plateau
└── viz/
    └── ComparisonPlot.java      Vergleichsplot
```

## Ausführen

Der Aufruf benötigt keinen Modus mehr; `Main` startet direkt den Vergleich:

```text
java NeuralNetwork.Main [optionen]
```

## Ausgabedateien

Alle Ausgaben landen im Ordner `output/` (relativ zum Arbeitsverzeichnis).
Der Ordner wird beim ersten Lauf automatisch angelegt.

| Datei | Inhalt |
|---|---|
| `output/tuning_results.csv` | RMSLE je Modell/Fenster/Lernrate |
| `output/training_history.csv` | Loss und RMSLE je Epoche (FFN + RNN) |
| `output/performance.csv` | Parameter, Trainingszeit, Test-RMSLE |
| `output/results.csv` | Testdaten für die Python-Visualisierung (`date,actual,fnn,rnn`) |
| `output/vergleich_ffn_rnn.png` | Vergleichsplot |
