# Projekt-Hinweise

- Kein Build-Tool im Repo (kein Maven/Gradle); der Code braucht JDK 25
  (`C:\Users\anton\AppData\Local\Programs\Eclipse Adoptium\jdk-25.0.1.8-hotspot`), das `java` im PATH ist Java 8.
- Kompilieren: `javac -d <out> src/main/java/NeuralNetwork/*.java src/main/java/NeuralNetwork/*/*.java`
- Starten (aus dem Projektverzeichnis): `java -cp <out> NeuralNetwork.App datasets/xor.csv sgd 3000`
  bzw. `java -Xmx4g -cp <out> NeuralNetwork.SalesComparison` (ca. 3 Minuten, schreibt CSV/PNG ins Arbeitsverzeichnis).
- `App` überschreibt bei jedem Lauf das versionierte `grafik_auswertung.png`.
- JUnit-5-Jars liegen nur in `~/.m2` (API 5.14.0, kein Launcher); Tests laufen sonst über IntelliJ.
