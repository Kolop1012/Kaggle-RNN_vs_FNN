# Kaggle – RNN vs. FNN

Vergleich eines mehrschichtigen Feedforward-Netzes (FFN) mit einem einfachen
rekurrenten Netz (Elman-RNN, BPTT) bei der Ein-Tages-Prognose von
Store-Sales-Zeitreihen. Beide Netze sind vollständig in reinem Java
implementiert – ohne externe Machine-Learning-Bibliotheken.

Zusätzlich enthält das Projekt eine kleine Demo (XOR-Klassifikation bzw.
Einzelvorhersage auf ShopData), mit der sich Netz, Trainer und Auswertung
isoliert ausprobieren lassen.

```text
src/main/java/NeuralNetwork/
├── Main.java                 einziger Einstieg (Subcommands demo | compare)
├── config/                   CLI-Parsing
│   ├── ComparisonConfig.java    Einstellungen des Vergleichs
│   ├── DemoConfig.java          Einstellungen der Demo
│   └── TrainMode.java           SGD / MOMENTUM / ADAPTIVE
├── data/                     Daten und Vorverarbeitung
│   ├── CsvParser.java           CSV-Laden, One-Hot, Pfadvalidierung
│   ├── Dataset.java             Feature-/Target-Extraktion für die Demo
│   ├── SalesSeries.java         Store-Sales-Reihen aus train.csv
│   ├── SalesWindows.java        Prognosefälle als Samples
│   ├── Samples.java             Interface Input/Target
│   ├── Scaler.java              Min-Max-Skalierung
│   └── ShopData.java            Store-Sales-Feature-Engineering
├── eval/
│   └── Evaluator.java        Genauigkeit, RMSLE, Vorhersagen
├── experiment/               Die beiden Läufe und ihre Helfer
│   ├── Demo.java                XOR- / ShopData-Lauf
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
    ├── NetworkVisualizer.java   Loss-Kurve + Netzwerkgraph (Demo)
    └── ComparisonPlot.java      Vergleichsplot (compare)
```

## Ausgabedateien

Alle Ausgaben landen im Ordner `output/` (relativ zum Arbeitsverzeichnis).
Der Ordner wird beim ersten Lauf automatisch angelegt.

| Datei | Modus | Inhalt |
|---|---|---|
| `output/grafik_auswertung.png` | demo | Loss-Verlauf + Netzgraph |
| `output/submission.csv` | demo (ShopData) | id,sales-Vorhersagen für test.csv |
| `output/tuning_results.csv` | compare | RMSLE je Modell/Fenster/Lernrate |
| `output/training_history.csv` | compare | Loss und RMSLE je Epoche (FFN + RNN) |
| `output/performance.csv` | compare | Parameter, Trainingszeit, Test-RMSLE |
| `output/vergleich_ffn_rnn.png` | compare | Vergleichsplot |
