# Testdatenmanagement in relationalen Datenbanksystemen

**Eine empirische Untersuchung maskierter und synthetisch erzeugter Testdaten**

Repository zur Masterarbeit · Nils Petsch · Hochschule Campus Wien · Software Design and Engineering · 2026

## Überblick

Dieses Repository begleitet eine Masterarbeit zur vergleichenden Untersuchung der Eignung maskierter und synthetisch erzeugter Testdaten für relationale Datenbanksysteme. Es enthält die experimentelle Implementierung, Modellkonfigurationen, den Evaluierungsrahmen, Datenbankschemata und empirische Messergebnisse zum Vergleich von fünf Verfahren zur Testdatenbereitstellung.

Die zentrale Forschungsfrage lautet:

> Inwieweit eignen sich synthetisch erzeugte Testdaten im Vergleich zu maskierten realen Testdaten für den Einsatz in relationalen Datenbanksystemen?

Die Untersuchung unterscheidet zwischen statistischer Ähnlichkeit, struktureller Integrität, relationaler Datenqualität, fachlicher Konsistenz und Testdateneignung. Ein Datenbestand, der statistisch den Referenzdaten ähnelt, erfüllt nicht zwangsläufig die fachlichen Geschäftsregeln oder enthält die für einen bestimmten Softwaretest erforderlichen Datenkonstellationen.

## Untersuchungsziele

- Vergleich maskierter und synthetischer Datenbestände anhand einheitlicher Qualitätskriterien und Referenzdatenbestände.
- Untersuchung der Abdeckung und Auftretenshäufigkeit vordefinierter Testszenarien.
- Untersuchung der Auswirkungen von Normalisierung und Primärschlüsselreparatur auf die Datenqualität und technische Verwendbarkeit.
- Validierung der resultierenden Datenbestände durch tatsächliche Importe in MySQL.
- Vergleich des beobachteten Bereitstellungsaufwands bei unterschiedlichen Datensatzgrößen und qualitative Betrachtung datenschutzbezogener Aspekte.

## Untersuchte Verfahren

| Verfahren | Ansatz | Implementierung |
| --- | --- | --- |
| Maskierung | HMAC-basierte Ersetzung von Identifikationsmerkmalen und gemeinsame Permutation ausgewählter geografischer Attribute | Eigene Python-Implementierung |
| HMA | Hierarchische Modellierung mittels Gauß-Copulas | Synthetic Data Vault (SDV) |
| RelSynth | Relationale Synthese mittels bayesscher Gauß-Copulas und konfigurierbarer relationaler Bedingungen | RelSynth |
| ARGN | Autoregressive relationale Datengenerierung | MOSTLY AI SDK |
| GRDM | Graph-konditionierte relationale Diffusionsmodellierung | Forschungsimplementierung auf Basis von PyTorch |

Die Maskierung dient als Vergleichsverfahren. Die vier synthetischen Verfahren repräsentieren unterschiedliche Modellierungsansätze und nicht lediglich verschiedene Konfigurationen desselben Generators.

## Datengrundlage

Die Untersuchung verwendet den öffentlich verfügbaren [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). Der ursprüngliche Datenbestand wird nicht über dieses Repository bereitgestellt. Er ist beim ursprünglichen Anbieter unter Beachtung der geltenden Nutzungsbedingungen zu beziehen.

Der Untersuchungsumfang umfasst fünf relationale Tabellen:

| Tabelle | Beschreibung | Primärschlüssel im Zielschema |
| --- | --- | --- |
| `customers` | Kundenidentifikatoren und geografische Attribute | `customer_id` |
| `orders` | Bestellungen, Status und Zeitstempel | `order_id` |
| `order_items` | Produktzuordnungen, Preise und Versandkosten | `order_id`, `order_item_id` |
| `products` | Produkteigenschaften | `product_id` |
| `order_payments` | Zahlungsarten, Ratenzahlungen und Zahlungsbeträge | `order_id`, `payment_sequential` |

```mermaid
erDiagram
    CUSTOMERS ||--o{ ORDERS : customer_id
    ORDERS ||--o{ ORDER_ITEMS : order_id
    PRODUCTS ||--o{ ORDER_ITEMS : product_id
    ORDERS ||--o{ ORDER_PAYMENTS : order_id
```

Das Diagramm stellt die Beziehungen des Zielschemas dar. Es bedeutet nicht, dass jeder erzeugte Datenbestand diese Bedingungen bereits vor der Validierung erfüllt.

Die ursprünglichen zeichenkettenbasierten Identifikatoren werden bei der Referenzdatenaufbereitung konsistent in ganzzahlige Identifikatoren überführt. Diese Umwandlung dient der Vereinheitlichung des experimentellen Schemas und stellt keine Anonymisierungsmaßnahme dar. Darüber hinaus wird zwischen dem Identifikator eines Kundendatensatzes und dem logischen Kundenidentifikator (`customer_unique_id`) unterschieden.

### Untersuchte Datensatzgrößen

| Datensatzgröße | Bestellungen |
| --- | ---: |
| 1k | 1.000 |
| 10k | 10.000 |
| 50k | 50.000 |
| Full | 99.441 |

Die Teilmengen werden mittels eines festen Seeds (42) und verschachtelter Bestellauswahlen erzeugt. Die zugehörigen relationalen Datensätze bleiben erhalten. Jedes Verfahren wird anhand des jeweils zugehörigen Referenzdatenbestands bewertet.

## Versuchsdesign

Die Versuchsmatrix umfasst 20 geplante Kombinationen aus Verfahren und Datensatzgrößen, von denen 18 erfolgreich abgeschlossen wurden. HMA konnte nur für die beiden kleineren Datensatzgrößen abgeschlossen werden. Die beiden größeren Kombinationen werden nicht als erfolgreiche Versuche ausgewiesen.

| Verfahren | 1k | 10k | 50k | Full |
| --- | --- | --- | --- | --- |
| Maskierung | Abgeschlossen | Abgeschlossen | Abgeschlossen | Abgeschlossen |
| HMA | Abgeschlossen | Abgeschlossen | Nicht abgeschlossen | Nicht abgeschlossen |
| RelSynth | Abgeschlossen | Abgeschlossen | Abgeschlossen | Abgeschlossen |
| ARGN | Abgeschlossen | Abgeschlossen | Abgeschlossen | Abgeschlossen |
| GRDM | Abgeschlossen | Abgeschlossen | Abgeschlossen | Abgeschlossen |

Ergänzend wurden Pilotversuche und Sensitivitätsanalysen zur Untersuchung der Modellkonfigurationen und technischen Durchführbarkeit durchgeführt. Diese sind von den finalen Hauptversuchen zu unterscheiden.

Die Definitionen der finalen Versuche befinden sich in [`config/evaluation/final_experiments.json`](config/evaluation/final_experiments.json). Zur Identifikation der relevanten Ergebnisverzeichnisse sind diese Datei und die Orchestrierungsskripte heranzuziehen. Nicht jedes historische Versuchsergebnis ist Bestandteil des finalen Vergleichs.

## Experimenteller Ablauf

```mermaid
flowchart TD
    A[Olist-Ausgangsdaten] --> B[Referenzdatenaufbereitung und ganzzahlige Identifikatoren]
    B --> C[Vier verschachtelte Referenzdatenbestände]
    C --> D[Maskierung]
    C --> E[Synthetische Generierung: HMA, RelSynth, ARGN, GRDM]
    D --> F[Initiale Qualitätsevaluierung]
    E --> F
    F --> G[Gemeinsame Normalisierung]
    G --> H[Evaluierung nach Normalisierung]
    H --> I[Primärschlüsselreparatur]
    I --> J[Evaluierung nach Reparatur]
    J --> K[MySQL-Import und Integritätsvalidierung]
    K --> L[Ergebnisanalyse]
```

Parquet dient als gemeinsames intermediäres Datenformat. Die Evaluierungsergebnisse werden in CSV- und JSON-Berichten gespeichert. Die Bewertung vor dem Datenbankimport ermöglicht die Erfassung von Integritätsverletzungen, ohne ungültige Datensätze vorab unbemerkt auszuschließen.

## Repository-Struktur

```text
master_prototype_final/
├── config/                       # Modellkonfigurationen und Versuchsdefinitionen
│   ├── evaluation/               # Definition der finalen Versuche
│   ├── argn_int/                 # ARGN-Konfigurationen
│   ├── grdm_int/                 # GRDM-Konfigurationen, Revision und Kompatibilitätspatch
│   ├── hma_int/                  # HMA-Metadaten
│   └── relsynth_int/             # RelSynth-Spezifikationen
├── results/                      # Empirische Berichte und Versuchsergebnisse
├── scripts/                      # Orchestrierung der Versuche
│   ├── evaluate_final.py
│   └── postprocess_final.py
├── sql/                          # Definitionen der Datenbankschemata
│   ├── 01_schema.sql
│   └── 03_create_integer_schema.sql
├── src/                          # Aufbereitung, Generierung und Validierung
│   ├── evaluation/               # Implementierung der Qualitätsmetriken
│   └── normalization/            # Gemeinsame Normalisierungspipeline
├── .env.example                  # Beispiel für die Umgebungskonfiguration
├── .gitignore
├── docker-compose.yml            # Lokale MySQL-Umgebung
├── requirements*.txt             # Verfahrensspezifische Python-Abhängigkeiten
└── README.md
```

Das Repository enthält auch frühere Pilot- und Legacy-Implementierungen. Dateien mit `_int` im Namen beziehen sich grundsätzlich auf den ganzzahligen experimentellen Workflow. Zur Unterscheidung finaler Konfigurationen von explorativen Varianten sind die Definition der finalen Versuche und die Masterarbeit heranzuziehen.

## Installation und Einrichtung

### Voraussetzungen

- Git
- Python 3 (eine mit den jeweiligen Verfahrensabhängigkeiten kompatible Version)
- Docker mit Docker Compose
- Ausreichend Speicherplatz und Arbeitsspeicher für die gewählte Datensatzgröße
- Kompatible GPU und CUDA-/PyTorch-Umgebung für GPU-basierte Versuche

Die ursprünglichen Versuche wurden in einer Windows-/WSL2-Linux-Umgebung durchgeführt. Ausgewählte größere ARGN-Versuche wurden auf einem cloudbasierten GPU-System ausgeführt. Zur Datenbankvalidierung wurde MySQL 8.4.8 eingesetzt. Unterschiede hinsichtlich Hardware und Abhängigkeiten können Laufzeiten und numerische Ergebnisse beeinflussen.

### Repository klonen

```bash
git clone https://github.com/NilsPetsch1999/master_prototype_final.git
cd master_prototype_final
```

### Evaluierungsumgebung erstellen

Die folgenden Befehle sind für Linux beziehungsweise WSL vorgesehen:

```bash
python3 -m venv .venv_eval
source .venv_eval/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements_evaluation.txt
```

### Verfahrensspezifische Abhängigkeiten

Aufgrund unterschiedlicher Bibliotheksanforderungen der Generierungsverfahren werden getrennte virtuelle Python-Umgebungen empfohlen.

| Umgebung | Abhängigkeitsdatei |
| --- | --- |
| Basiswerkzeuge | `requirements.txt` |
| Evaluierung | `requirements_evaluation.txt` |
| HMA | `requirements_hma.txt` |
| HMA-Legacy-Versuche | `requirements_hma_legacy.txt` |
| RelSynth | `requirements_relsynth.txt` |
| ARGN | `requirements_argn.txt` |
| ARGN-Cloud-Versuche | `requirements_argn_cloud.txt` |
| GRDM | `config/grdm_int/requirements_grdm.txt` |

Beispiel für die Erstellung einer isolierten HMA-Umgebung:

```bash
python3 -m venv .venv_hma
source .venv_hma/bin/activate
python -m pip install -r requirements_hma.txt
deactivate
```

Dieser Vorgang ist für jedes Verfahren mit der entsprechenden Requirements-Datei und einer kompatiblen Python-Version zu wiederholen. Vor der Installation sind die Dateien auf systemspezifische Paketpfade oder GPU-spezifische Builds zu prüfen. Die dokumentierten Abhängigkeiten beschreiben die ursprüngliche Versuchsumgebung und können plattformspezifische Anpassungen erfordern.

### Externe Implementierungen

Externe Quellcode-Repositories und trainierte Modelle sind bewusst ausgeschlossen. Für GRDM sind [`config/grdm_int/git_commit.txt`](config/grdm_int/git_commit.txt), [`config/grdm_int/compatibility.patch`](config/grdm_int/compatibility.patch) sowie die in der Masterarbeit referenzierte Originalimplementierung heranzuziehen. Die entsprechende Revision der Originalimplementierung ist zu beziehen, der Kompatibilitätspatch bei Bedarf anzuwenden und der von den GRDM-Skripten erwartete lokale Pfad zu konfigurieren.

Externer Quellcode, Datenbestände und Abhängigkeiten unterliegen ihren jeweiligen Lizenzen. Die Revisionskennung und der Patch allein installieren die externe Implementierung nicht.

### Umgebungsvariablen

```bash
cp .env.example .env
```

Vor der Ausführung der Datenbank- und Maskierungsskripte ist die lokale `.env`-Datei zu konfigurieren.

| Variable | Zweck |
| --- | --- |
| `MYSQL_ROOT_PASSWORD` | Passwort der isolierten lokalen MySQL-Instanz |
| `MYSQL_PORT` | Lokaler Datenbankport entsprechend Skript- und Docker-Konfiguration |
| `MASKING_SECRET` | Geheimer Schlüssel für das HMAC-basierte Maskierungsverfahren |

Für Reproduktionsversuche ist ein neuer lokaler Schlüssel zu verwenden. Beispielsweise erzeugt `python3 -c 'import secrets; print(secrets.token_hex(32))'` einen Zufallswert, der lokal hinterlegt werden kann. Die `.env`-Datei und der ursprüngliche Maskierungsschlüssel dürfen nicht in Git eingecheckt werden. Ein anderer Schlüssel kann zu abweichenden Identifikatorzuordnungen führen, während die angestrebten Zuordnungseigenschaften erhalten bleiben.

### MySQL starten

```bash
docker compose up -d
docker compose ps
```

Die Portzuordnungen und Initialisierungseinstellungen sind in [`docker-compose.yml`](docker-compose.yml) beschrieben. Vor Ausführung der Importskripte muss die Datenbank betriebsbereit sein. Die SQL-Dateien definieren die verschiedenen Schemastufen einschließlich des ganzzahligen Zielschemas. Bei einem bestehenden Docker-Volume ist nicht davon auszugehen, dass sämtliche Schemamigrationen automatisch ausgeführt werden.

## Reproduktion der Versuche

Die Befehle sind aus dem Stammverzeichnis des Repositorys mit der jeweils geeigneten Python-Umgebung auszuführen. Die folgende Beschreibung stellt einen Ablaufleitfaden und kein vollständig automatisiertes Installations- oder Ausführungsskript dar. Die konkreten Kommandozeilenparameter und Pfade sind der Implementierung und finalen Versuchskonfiguration zu entnehmen. Bei Skripten mit entsprechender Argumentverarbeitung zeigt `python path/to/script.py --help` die unterstützten Optionen an. Andernfalls ist das Skript vor Ausführung zu prüfen.

### 1. Referenzdaten aufbereiten

Das ursprüngliche Olist-Archiv ist herunterzuladen und entsprechend dem Aufbereitungsworkflow in `data/raw/` abzulegen. Relevante Dateien:

- [`src/import_data.py`](src/import_data.py): Import der ursprünglichen Daten.
- [`src/prepare_data.py`](src/prepare_data.py): Aufbereitung der Referenzdaten.
- [`src/normalize_reference.py`](src/normalize_reference.py): Normalisierung und ganzzahlige Darstellung der Referenzdaten.
- [`sql/03_create_integer_schema.sql`](sql/03_create_integer_schema.sql): Definition des ganzzahligen Zielschemas.

Die vier Referenzdatenbestände werden mit Seed 42 aufbereitet. Vor der Testdatengenerierung sind Schlüsselintegrität und Datensatzanzahlen zu überprüfen. Erforderliche lokale Ausgabeverzeichnisse, die nicht durch Git verwaltet werden, sind gegebenenfalls anzulegen.

### 2. Maskierte und synthetische Testdaten erzeugen

| Verfahren | Relevante Einstiegspunkte |
| --- | --- |
| Maskierung | `src/mask_data_int.py` |
| HMA | `src/create_hma_metadata_int.py`, `src/synthesize_hma_int.py` |
| RelSynth | `src/create_relsynth_config_int.py`, `src/synthesize_relsynth_int.py` |
| ARGN | `src/create_argn_config_int.py`, `src/synthesize_argn_int.py` |
| GRDM | `src/create_grdm_config_int.py`, externe GRDM-Implementierung, `src/restore_grdm_data_int.py` |

Die ausgewählten Konfigurationen und Versuchsinformationen sind der Definition der finalen Versuche zu entnehmen. Bei GRDM muss zusätzlich die Trainingsrepräsentation erneut erzeugt und der Trainings- und Sampling-Workflow der Originalimplementierung ausgeführt werden. Rohe Trainingsdaten und intermediäre generierte Datensätze sind nicht Bestandteil des Repositorys.

Skripte für Sensitivitätsanalysen und Pilotkonfigurationen werden, soweit vorgesehen, zur Dokumentation der Entwicklung der ausgewählten Modellkonfigurationen bereitgestellt. Sie sind nicht als zusätzliche unabhängige Wiederholungen der Hauptversuche zu interpretieren.

### 3. Erzeugte Datenbestände evaluieren

Die zentrale Evaluierung ist in [`src/evaluate_data.py`](src/evaluate_data.py) implementiert. Die Orchestrierung der finalen Versuche erfolgt über [`scripts/evaluate_final.py`](scripts/evaluate_final.py).

Die Evaluierung vergleicht die erzeugten Datenbestände mit den jeweils zugehörigen Referenzdaten und erstellt maschinenlesbare Ergebnisse für mehrere Qualitätsdimensionen.

### 4. Normalisierung und Reparatur durchführen

Relevante Implementierungsdateien:

- [`src/postprocess_data.py`](src/postprocess_data.py)
- [`src/normalization/pipeline.py`](src/normalization/pipeline.py)
- [`scripts/postprocess_final.py`](scripts/postprocess_final.py)

Die gemeinsame Nachbearbeitung gleicht Attributwerte an das Zielschema an und repariert bei Bedarf duplizierte zusammengesetzte Primärschlüssel. Die Untersuchung vergleicht die Datenbestände vor der Nachbearbeitung, nach der Normalisierung und nach der Reparatur. Die technische Reparatur zielt nicht auf die Behebung sämtlicher fachlicher Regelverletzungen ab.

Die nachbearbeiteten Datenbestände sind erneut anhand derselben Referenzdatenbestände und Qualitätskriterien zu evaluieren.

### 5. Validierung in MySQL

Der Workflow zur Datenbankimportvalidierung ist in [`src/import_pilot_mysql.py`](src/import_pilot_mysql.py) implementiert. Die Validierung umfasst den tatsächlichen Datenbankimport, die Durchsetzung der Integritätsbedingungen und den Vergleich der zurückgelesenen Daten. Damit wird die technische Kompatibilität mit dem definierten Zielschema nachgewiesen, nicht jedoch die vollständige fachliche Korrektheit.

## Evaluierungsrahmen

| Dimension | Beispiele untersuchter Eigenschaften |
| --- | --- |
| Strukturelle Integrität | Primärschlüsselduplikate, Fremdschlüsselverletzungen, Datentypenkompatibilität |
| Statistische Ähnlichkeit | Kolmogorov-Smirnov-Distanz, Total-Variation-Distanz, fehlende Werte |
| Attributabhängigkeiten | Spearman-Rangkorrelation, bias-korrigiertes Cramérs V |
| Relationale Datenqualität | Beziehungsmultiplizitäten, tabellenübergreifende Abhängigkeiten, bedingte Verteilungen |
| Fachliche Konsistenz | Zeitliche, numerische, sequenzielle, finanzielle und geografische Konsistenz |
| Testdateneignung | Vorhandensein und Häufigkeit vordefinierter Datenkonstellationen |
| Technische Verwendbarkeit und Aufwand | MySQL-Import, Integritätsvalidierung, beobachtete Verarbeitungszeiten |

Datenschutzbezogene Aspekte werden gesondert qualitativ diskutiert. Die Untersuchung erbringt keine quantitative Datenschutzgarantie.

Die Evaluierungsmodule befinden sich in [`src/evaluation/`](src/evaluation/):

| Modul | Verantwortungsbereich |
| --- | --- |
| `integrity.py` | Schlüsselbedingungen und strukturelle Integrität |
| `relationships.py` | Relationale Beziehungen und Multiplizitäten |
| `datatypes.py` | Datentypenkompatibilität |
| `distributions.py` | Attributverteilungen |
| `correlations.py` | Statistische Abhängigkeiten |
| `cross_table.py` | Tabellenübergreifende Beziehungen und bedingte Verteilungen |
| `business_rules.py` | Geschäftsregelprüfungen |
| `edge_cases.py` | Testszenarien und diagnostische Datenkonstellationen |

### Geschäftsregeln und Testszenarien

Die Untersuchung umfasst 14 Geschäftsregeln und 17 abdeckungsrelevante Testszenarien sowie zwei zusätzliche diagnostische Szenarien zur Erfassung duplizierter zusammengesetzter Primärschlüssel. Die Geschäftsregelprüfungen umfassen unter anderem zeitliche Reihenfolgen, nichtnegative Geldbeträge, konsistente Positions- und Zahlungssequenzen sowie die Übereinstimmung von Bestellkosten und Zahlungen.

Die abdeckungsrelevanten Szenarien umfassen unter anderem Bestellungen mit einer oder mehreren Positionen, mehrere Zahlungseinträge, wiederholte Produktzuordnungen, fehlende Werte, stornierte Bestellungen, verspätete Lieferungen und finanzielle Abweichungen. Die Szenarioabdeckung beschreibt das Vorhandensein definierter Datenkonstellationen. Sie stellt keine tatsächliche Anwendungstestausführung, Codeabdeckung, Fehlererkennungsrate oder Testpassrate dar.

## Veröffentlichte Ergebnisse

Das Verzeichnis [`results/`](results/) enthält die zur Analyse der Versuche verwendeten Messberichte sowie ausgewählte ergänzende Ergebnisse der Pilotversuche und Sensitivitätsanalysen.

| Bericht | Inhalt |
| --- | --- |
| `report.json` | Detaillierter Evaluierungs- oder Versuchsbericht |
| `summary.csv` | Zusammengefasste Metriken |
| `attributes.csv` | Qualitätsmessungen auf Attributebene |
| `dependencies.csv` | Messungen statistischer Abhängigkeiten |
| `conditional_distributions.csv` | Vergleiche bedingter Verteilungen |
| `join_audit.json` | Diagnostische Informationen zu Tabellenverknüpfungen |
| `business_rules.csv` | Anzahl und Ergebnisse der Geschäftsregelprüfungen |
| `test_scenarios.csv` | Szenarioabdeckung und Auftretenshäufigkeiten |
| `metadata.json` | Versuchs- und Evaluierungsmetadaten |

Die Ergebnisverzeichnisse sind nach Verfahren, Datensatzgröße und Versuchskennung gegliedert. Zur Unterscheidung finaler Ergebnisse von historischen Versuchen ist die Definition der finalen Versuche heranzuziehen. Die Ergebnisgruppen `postprocessing_int/` und `mysql_validation/` dokumentieren die technische Nachbearbeitung beziehungsweise die Importvalidierung.

### Ausgewählte Untersuchungsergebnisse

Die folgenden Werte fassen die abgeschlossenen Versuche der Masterarbeit zusammen und stellen keine neue Benchmark-Messung des Repositorys dar.

**Abdeckung der Referenzszenarien**

| Verfahren | 1k | 10k | 50k | Full |
| --- | ---: | ---: | ---: | ---: |
| Maskierung | 15/15 | 16/16 | 17/17 | 17/17 |
| HMA | 14/15 | 16/16 | — | — |
| RelSynth | 14/15 | 16/16 | 17/17 | 17/17 |
| ARGN | 14/15 | 16/16 | 16/17 | 17/17 |
| GRDM | 13/15 | 15/16 | 15/17 | 15/17 |

Im Nenner werden ausschließlich Szenarien berücksichtigt, die im jeweiligen Referenzdatenbestand vorhanden sind. Das Vorhandensein eines Szenarios weist nicht nach, dass dessen Auftretenshäufigkeit oder fachlicher Kontext korrekt nachgebildet wird.

**Beobachtete Verarbeitungszeiten (Sekunden)**

| Verfahren | 1k | 10k | 50k | Full |
| --- | ---: | ---: | ---: | ---: |
| Maskierung | 1,76 | 5,06 | 4,58 | 8,96 |
| HMA | 411,41 | 4.300,11 | Abbruch | — |
| RelSynth | 35,71 | 71,51 | 260,14 | 404,98 |
| ARGN | 1.882,69 | 902,36 | 2.439,66 | 3.271,51 |
| GRDM | 816,15 | 1.436,06 | 4.853,00 | 6.687,00 |

Die Werte entsprechen den dokumentierten verfahrensspezifischen Verarbeitungszeiten vor der gemeinsamen Nachbearbeitung. Die Hardwareumgebungen und Messgrenzen unterscheiden sich. Die Werte dürfen daher nicht als kontrollierte vergleichende Laufzeitbenchmarks interpretiert werden.

**MySQL-Validierung:** Sämtliche 18 erzeugten Testdatenbestände konnten nach gemeinsamer Normalisierung und Reparatur erfolgreich importiert werden. Einschließlich der vier Referenzdatenbestände wurden insgesamt 22 Datenbanken und 3.713.086 Datensätze importiert und validiert.

### Zentrale Erkenntnisse

- Die Maskierung erhält die untersuchten Referenzeigenschaften insgesamt am besten und weist in der untersuchten Umgebung den geringsten beobachteten Bereitstellungsaufwand auf. Die geografische Permutation beeinträchtigt jedoch einzelne bestehende Abhängigkeiten.
- Keines der synthetischen Verfahren erzielt durchgehend die geringsten Abweichungen in sämtlichen Bewertungsdimensionen.
- RelSynth und ARGN decken beim vollständigen Datenbestand sämtliche 17 relevanten Szenarien ab. Dennoch können die Auftretenshäufigkeiten und die fachliche Konsistenz von den Referenzdaten abweichen.
- Die gemeinsame Nachbearbeitung ermöglicht bei allen abgeschlossenen Hauptversuchen einen erfolgreichen technischen Datenbankimport, beseitigt jedoch nicht sämtliche komplexen Geschäftsregelverletzungen.
- Synthetische Testdaten können eine Alternative zu maskierten realen Testdaten darstellen, sofern das gewählte Verfahren und dessen Ergebnisse anhand der Anforderungen des vorgesehenen Testzwecks bewertet werden.

## Reproduzierbarkeit und Limitationen

Das Repository dient der wissenschaftlichen Transparenz und Nachvollziehbarkeit der empirischen Untersuchung. Es handelt sich nicht um ein produktionsreifes Testdatenmanagementsystem und es wird keine exakte Reproduktion auf beliebiger Hardware garantiert.

Die Untersuchung basiert auf einem einzelnen relationalen E-Commerce-Datenbestand und einem Hauptversuch je abgeschlossener Kombination aus Verfahren und Datensatzgröße. Es wurden weder inferenzstatistische Vergleiche noch eine unabhängige Testsuite auf Anwendungsebene durchgeführt. Das Modelltraining kann stochastischen Einflüssen unterliegen. Abweichungen hinsichtlich Seeds, Bibliotheksversionen, Hardware und externer Implementierungen können die Ergebnisse beeinflussen. Der ursprüngliche Maskierungsschlüssel wird nicht veröffentlicht. Laufzeitvergleiche sind deskriptiv und stellen keine kontrollierten Benchmarks dar.

Ursprüngliche Datenbestände, erzeugte Datenbestände auf Datensatzebene, lokale Zugangsdaten, trainierte Modell-Checkpoints, virtuelle Python-Umgebungen und ausgewählte intermediäre Artefakte sind bewusst ausgeschlossen. Zur Reproduktion des vollständigen Workflows sind diese Artefakte mithilfe der bereitgestellten Skripte und Originaldaten unter Beachtung der geltenden Nutzungsbedingungen erneut zu erzeugen. Systemspezifische Pfade in Konfigurationen sind zu prüfen und gegebenenfalls anzupassen.

Weder die Maskierung noch die synthetische Generierung allein weisen eine Anonymisierung oder die Einhaltung datenschutzrechtlicher Anforderungen nach. Die datenschutzbezogene Betrachtung erfolgt qualitativ. Veröffentlichte Qualitätsmetriken sind nicht als Datenschutzgarantien zu interpretieren.

## Externe Ressourcen

- [Olist Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
- [Synthetic Data Vault – Dokumentation](https://docs.sdv.dev/sdv)
- [MOSTLY AI SDK](https://github.com/mostly-ai/mostlyai)
- [MySQL – Dokumentation](https://dev.mysql.com/doc/)
- Die zugehörige Masterarbeit enthält das vollständige Literaturverzeichnis zu den theoretischen Grundlagen, Generierungsverfahren und Evaluierungsmetriken.

## Autor

**Nils Petsch**  
Masterstudiengang: Software Design and Engineering  
Hochschule Campus Wien, Österreich  
2026

GitHub: [NilsPetsch1999](https://github.com/NilsPetsch1999)
