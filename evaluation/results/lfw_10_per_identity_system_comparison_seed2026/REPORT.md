# Head-to-head face system comparison: `lfw_10_per_identity_system_comparison_seed2026`

- Generated (UTC): 2026-12-19T18:16:38.713192+00:00
- Dataset: LFW 10-pictures-per-identity sample (full-frame 250x250) (150 images, 15 identities, seed 2026)
- Threshold for TAR/FAR: 0.4
- Scope: diagnostic on the same 150-image sample; not a guarantee for other collections.

## Kurzfassung der Messergebnisse

- **Erkennung / Einbettung:** `recognize_backend` bettet 150/150 Bilder ein (100.0%), `SchBenedikt/face` 150/150 (100.0%).
- **Retrieval Top-1:** aktuell 99.33% vs. neu 98.67%; Verifikation AUC 0.9906 vs. 0.9813; EER 1.33% vs. 2.67%.
- **Gruppierung (End-to-End):** aktuell bleiben 13/15 Identitäten in genau einer Gruppe (ohne ungruppierte Gesichter), neu 13/15.
- **Unclustered/Noise:** aktuell 1 Gesicht (0.67%), neu 0 (0.00%).
- **Falsch zusammengeführte Cluster:** aktuell 1, neu 0.
- **Nur Gruppierungswechsel (aktuelle Embeddings + SchBenedikt/face Hybrid-Grouper):** Pairwise F1 0.9791 → 0.9859, intakte Identitäten 13 → 14, Noise 1 → 0.

## 1. Exakter Erkennungs- und Embedding-Vergleich

### 1.1 Ende-zu-Ende auf demselben 150-Bilder-Sample

| System | Bilder eingebettet | Abdeckung | Kein Gesicht | Mehrere Gesichter | Retrieval Top-1 | Top-5 | MRR | mAP | AUC | AP | EER | EER-Threshold | TAR@0.4 | FAR@0.4 | TAR@FAR1% | TAR@FAR0.1% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| recognize_backend | 150/150 | 100.0% | 0 | 24 | 99.33% | 99.33% | 0.9934 | 0.9877 | 0.9906 | 0.9871 | 1.33% | 0.1547 | 97.78% | 0.095% | 98.67% | 98.67% |
| SchBenedikt/face | 150/150 | 100.0% | 0 | 32 | 98.67% | 98.67% | 0.9870 | 0.9751 | 0.9813 | 0.9751 | 2.67% | 0.1289 | 90.52% | 0.000% | 97.33% | 96.89% |

### 1.2 Nur auf den gemeinsam eingebetteten Bildern (Embedding-Qualität isoliert)

Beide Systeme haben 150 Bilder gemeinsam eingebettet (675 Same-Pairs, 10500 Different-Pairs).

| System | Bilder | Retrieval Top-1 | Top-5 | MRR | mAP | AUC | AP | EER | TAR@0.4 | FAR@0.4 | TAR@FAR1% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| recognize_backend | 150 | 99.33% | 99.33% | 0.9934 | 0.9877 | 0.9906 | 0.9871 | 1.33% | 97.78% | 0.095% | 98.67% |
| SchBenedikt/face | 150 | 98.67% | 98.67% | 0.9870 | 0.9751 | 0.9813 | 0.9751 | 2.67% | 90.52% | 0.000% | 97.33% |

Große Grafiken:

![System metric comparison](system_metric_comparison.png)

![Verification comparison](verification_comparison.png)

## 2. Gruppierung: aktuelle Gruppen vs. neue Gruppen

Aktuell = `recognize_backend`-Embeddings + PHP HDBSCAN aus Nextcloud Recognize (min_cluster_separation=0.7, max_edge_length=1.0). Neu = `SchBenedikt/face`-Embeddings + Hybrid-Grouper (threshold=0.35, margin=0.04, core_min_size=3). Zusätzlich sind die zwei Kreuzkombinationen sowie die gemeinsame Bild-Teilmenge ausgewiesen.

| Konfiguration | Scope | Punkte | Cluster | Noise | Pairwise P | Pairwise R | Pairwise F1 | BCubed F1 | ARI | Intakte Identitäten | Sauber intakt (ohne False Merge) | In 2+ Gruppen gesplittet | Mit ungruppierten Gesichtern | False-Merge-Cluster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| recognize_backend aktuell (PHP HDBSCAN 0.7/1.0) | end_to_end | 150 | 15 | 0.67% | 0.9850 | 0.9733 | 0.9791 | 0.9819 | 0.9778 | 13/15 | 12/15 | 1 | 1 | 1 |
| SchBenedikt/face aktuell (Hybrid-Grouper 0.35/0.04) | end_to_end | 150 | 17 | 0.00% | 1.0000 | 0.9733 | 0.9865 | 0.9879 | 0.9856 | 13/15 | 13/15 | 2 | 0 | 0 |
| recognize_backend Embeddings + SchBenedikt/face Hybrid-Grouper | end_to_end | 150 | 15 | 0.00% | 0.9852 | 0.9867 | 0.9859 | 0.9879 | 0.9850 | 14/15 | 13/15 | 1 | 0 | 1 |
| SchBenedikt/face Embeddings + PHP HDBSCAN 0.7/1.0 | end_to_end | 150 | 15 | 7.33% | 1.0000 | 0.8593 | 0.9243 | 0.9324 | 0.9198 | 7/15 | 7/15 | 0 | 8 | 0 |
| recognize_backend aktuell (gemeinsame Bild-Teilmenge) | common_subset | 150 | 15 | 0.67% | 0.9850 | 0.9733 | 0.9791 | 0.9819 | 0.9778 | 13/15 | 12/15 | 1 | 1 | 1 |
| SchBenedikt/face aktuell (gemeinsame Bild-Teilmenge) | common_subset | 150 | 17 | 0.00% | 1.0000 | 0.9733 | 0.9865 | 0.9879 | 0.9856 | 13/15 | 13/15 | 2 | 0 | 0 |

![Grouping outcomes](grouping_outcome_comparison.png)

![Clustering metric comparison](clustering_metric_comparison.png)

## 3. Problemfall gleiche Person → mehrere Gruppen / nicht gruppiert

Die folgenden Tabellen und Grafiken benennen genau die Identitäten, bei denen eine Person auf mehrere erkannte Gruppen verteilt oder gar nicht gruppiert (Noise) wurde. Spalten: `groups` = Gruppenanzahl ohne Noise; `grouping` = Gruppengrößen plus `noise:n`; `intakt` = alle Gesichter in genau einer Gruppe und kein Noise.

| Identität | Gesichter | aktuell: Gruppen | aktuell: Noise | aktuell: Gruppierung | neu: Gruppen | neu: Noise | neu: Gruppierung | aktuell intakt? | neu intakt? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Arnold Schwarzenegger | 10 | 1 | 1 | 9 + noise:1 | 1 | 0 | 10 | no | yes |
| Donald Rumsfeld | 10 | 2 | 0 | 9 + 1 | 2 | 0 | 9 + 1 | no | no |
| David Beckham | 10 | 1 | 0 | 10 | 2 | 0 | 9 + 1 | yes | no |

![Worst identity grouping examples](identity_grouping_examples.png)

Die vollständige Liste pro Identität für alle Konfigurationen liegt in `per_identity_grouping_diagnostics.csv`.

## 4. Schwellwert-Sensitivität des Hybrid-Groupers

Explorativ (nicht zum Tuning auf diesem Sample gedacht): Varianten des SchBenedikt/face-Hybrid-Groupers mit unterschiedlichem `threshold` auf beiden Embedding-Sätzen. Zeigt, ob die Verbesserung von einem einzelnen Schwellwert abhängt.

| Embeddings | Threshold | Cluster | Noise | Pairwise F1 | BCubed F1 | ARI | Intakte Identitäten | In 2+ Gruppen | Mit ungruppierten Gesichtern |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| recognize_backend embeddings | 0.25 | 15 | 0.00% | 0.9859 | 0.9879 | 0.9850 | 14 | 1 | 0 |
| recognize_backend embeddings | 0.30 | 15 | 0.00% | 0.9859 | 0.9879 | 0.9850 | 14 | 1 | 0 |
| recognize_backend embeddings | 0.35 | 15 | 0.00% | 0.9859 | 0.9879 | 0.9850 | 14 | 1 | 0 |
| recognize_backend embeddings | 0.40 | 15 | 0.00% | 0.9859 | 0.9879 | 0.9850 | 14 | 1 | 0 |
| recognize_backend embeddings | 0.45 | 15 | 0.00% | 0.9859 | 0.9879 | 0.9850 | 14 | 1 | 0 |
| recognize_backend embeddings | 0.50 | 16 | 0.00% | 0.9791 | 0.9819 | 0.9778 | 13 | 2 | 0 |
| recognize_backend embeddings | 0.55 | 16 | 0.00% | 0.9791 | 0.9819 | 0.9778 | 13 | 2 | 0 |
| SchBenedikt/face embeddings | 0.25 | 17 | 0.00% | 0.9865 | 0.9879 | 0.9856 | 13 | 2 | 0 |
| SchBenedikt/face embeddings | 0.30 | 17 | 0.00% | 0.9865 | 0.9879 | 0.9856 | 13 | 2 | 0 |
| SchBenedikt/face embeddings | 0.35 | 17 | 0.00% | 0.9865 | 0.9879 | 0.9856 | 13 | 2 | 0 |
| SchBenedikt/face embeddings | 0.40 | 18 | 0.00% | 0.9796 | 0.9817 | 0.9783 | 12 | 3 | 0 |
| SchBenedikt/face embeddings | 0.45 | 19 | 0.00% | 0.9726 | 0.9754 | 0.9709 | 11 | 4 | 0 |
| SchBenedikt/face embeddings | 0.50 | 22 | 0.00% | 0.9519 | 0.9569 | 0.9489 | 9 | 6 | 0 |
| SchBenedikt/face embeddings | 0.55 | 24 | 0.00% | 0.9378 | 0.9444 | 0.9341 | 8 | 7 | 0 |

## 5. Konkrete Verbesserungstipps (mit gemessenem Effekt)

### Tipp 1: Gruppierungsalgorithmus der Nextcloud-Recognize-App durch Hybrid-Grouper ersetzen oder ergänzen

Auf denselben `recognize_backend`-Embeddings verbessert der SchBenedikt/face Hybrid-Grouper (0.35/0.04/core_min_size=3) den Pairwise F1 von 0.9791 → 0.9859 und BCubed F1 von 0.9819 → 0.9879; die Zahl intakter Identitäten steigt von 13 auf 14, während Noise von 1 auf 0 fällt. False-Merge-Cluster bleiben 1 → 1. Konkret: Der Hybrid-Grouper clustert alle Gesichter ohne Noise, nutzt einen Centroid-Margin gegen Mehrdeutigkeit und eine Core-Refinement-Stufe gegen Brücken-Gesichter. In der App wäre das als alternative Grouping-Implementierung mit denselben Review-Mechanismen umsetzbar; die Schwellwerte sind modellabhängig (Buffalo_L 0.35, ArcFace 0.55).

### Tipp 2: Pipeline-/Modellwechsel auf SchBenedikt/face prüfen (oder dessen Detektor-/Alignment-Vorteile übernehmen)

End-to-End bettet SchBenedikt/face 150/150 Bilder ein gegenüber 150/150 bei `recognize_backend`. Retrieval Top-1: 99.33% vs. 98.67%; Verifikation AUC: 0.9906 vs. 0.9813; EER: 1.33% vs. 2.67%. Auf der gemeinsamen Bild-Teilmenge (150 Bilder) bleibt der Vergleich fair: AUC 0.9906 vs. 0.9813, EER 1.33% vs. 2.67%. Der Wechsel bringt vor allem beim Gruppieren sehr viel (siehe oben), bei der Embedding-Qualität auf LFW ist der Unterschied kleiner. Daher lohnt sich zuerst der Grouping-Wechsel; ein Detektor-/Alignment-Wechsel ist sinnvoll, wenn auch die Bilderfassung/Abdeckung verbessert werden soll.

### Tipp 3: Enge Bildausschnitte vor der Detektion mit neutralem Rand/Letterbox behandeln

Der größte Abdeckungs-Engpass sind enge Bildausschnitte. Bei exakt zugeschnittenen LFW-Crops erkannte die Produktions-SCRFD nur 1/300 Bilder. Bei CFP-FP waren es 137/1699 eingebettete Bilder und 0/1000 auswertbare Paare; mit 64-px-Rand 1620/1699 Bilder (AUC 0.9990, EER 0.88%). Tipp: Vor SCRFD eine aspect-preserving Letterbox bzw. neutralen Rand für sehr eng beschnittene Uploads prüfen. Erwarteter Effekt: nahezu vollständige Detektion statt Totalausfall bei engen Crops, ohne Änderung an Modell oder Schwellwert.

### Tipp 4: Inkrementelles/Batch-Gruppieren nicht als alleinige Qualitätsquelle verwenden

Die bestehende Batch-/Inkremental-Emulation der Recognize-App auf dem 300-Bilder-LFW-Sample fällt über 3 Batches von Pairwise F1 0.8302 (Batch 1) auf 0.4571 (Batch 3) und Noise auf 64.5% (Final). Ursache im Harness: Referenz-Sampling/Overlap-Voting behält nur einen Teil der frischen Gesichter in Clustern; viele frische Gesichter bleiben unclustered. Tipp: Regelmäßiges vollständiges Re-Clustering mit dem Hybrid-Grouper oder ein inkrementeller Modus mit Multi-Prototype-/Centroid-Prüfung (wie in SchBenedikt/face `incremental_identity`/Review-Vorschlägen). Erwarteter Effekt: kein Einbruch der Recall-/Noise-Werte über Batches; auf dem Einzelbatch-Sample zeigt der Hybrid-Grouper Pairwise F1 0.9865 und 0 Noise-Gesichter.

### Tipp 5: Manuelle Review-Vorschläge für verbleibende Fragmentierung einbauen

Auch nach der Verbesserung bleiben im 15-Identitäten-Sample noch 2 fragmentierte Identitäten (davon 2 in 2+ Gruppen, 0 mit ungruppierten Gesichtern). SchBenedikt/face bietet dafür `propose_cluster_merges` und `propose_cluster_splits` (Centroid-Nähe bzw. schwächstes Gruppenmitglied). Tipp: Diese Vorschläge in der Nextcloud-Review-Oberfläche anzeigen und nur nach Bestätigung anwenden; so bleibt die automatische Precision hoch, während Nutzer die verbleibenden Fehler schnell korrigieren können. Zusätzlich: `identity_feedback` (same/different) als Must-/Cannot-Link-Constraints nutzen; der Hybrid-Grouper unterstützt sie bereits.

### Tipp 6: Schwellwert 0.40 beibehalten, aber pro Modell kalibrieren

Für `recognize_backend` auf diesem Sample gilt bei Threshold 0.40: TAR 97.78% bei FAR 0.095%; EER liegt bei 1.33% (Threshold 0.1547). Bei 0.30 wäre TAR 98.52% bei FAR 0.095%. Auf dem 300-Bilder-LFW-Sample bringt 0.30 nur einen kleinen TAR-Gewinn (97.87% → 98.05%, FAR unverändert 0.0116%), bei CFP/Profilbildern ist der Unterschied größer. Tipp: Threshold nicht global ändern, sondern pro Embedding-Modell und Qualitäts-/Pose-Signal kalibrieren; bei unsicheren Grenzfällen lieber Review anzeigen als automatisch zu mergen.

### Tipp 7: Detektions-Coverage und Mehrfachgesichter getrennt überwachen

Auf diesem 150-Bilder-Sample erkennt `recognize_backend` 150/150 Bilder, davon 24 mit mehreren Gesichtern; SchBenedikt/face erkennt 150/150 bei 32 Mehrfachgesichtern. Die aktuelle Produktion wählt im Retrieval/Verification-Protokoll nur das größte Gesicht pro Bild; für echte Fotoalben sollten alle Gesichter eines Bildes als separate Detektionen in die Gruppierung eingehen (das tut der Produktionspfad bereits, die Evaluation hier nutzt bewusst ein Embedding pro Bild). Tipp: Zusätzlich eine bildbasierte Auswertung mit allen Gesichtern und eine Qualitäts-/Pose-Prüfung ergänzen.

## 6. Reproduktion und Artefakte

```bash
# 1) recognize_backend Embeddings (bereits vorhanden):
.venv/bin/python scripts/evaluate_face_recognition.py --protocol lfw-people --lfw-data-home /path/to/lfw --lfw-image-variant full_frame --max-images 300 --seed 2026 --storage-root /path/to/storage --output-dir evaluation/results --run-name lfw_people_seed2026
# 2) SchBenedikt/face Embeddings auf exakt demselben Manifest:
FACE_DATA_DIR=/tmp/face-eval-data /path/to/face/.venv/bin/python scripts/extract_schbenedikt_embeddings.py --face-repo /path/to/face --manifest evaluation/results/lfw_people_seed2026/manifest.json --output-npz /path/to/cache/schbenedikt_lfw_people_full_frame_embeddings.npz --output-status /path/to/cache/schbenedikt_lfw_people_full_frame_embeddings_status.json
# 3) Vergleich, Tabellen, Grafiken, Report:
.venv/bin/python scripts/compare_face_systems.py --recognize-manifest evaluation/results/lfw_people_seed2026/manifest.json --recognize-summary evaluation/results/lfw_people_seed2026/summary.json --recognize-npz /path/to/cache/lfw_people_full_frame_embeddings.npz --schbenedikt-npz /path/to/cache/schbenedikt_lfw_people_full_frame_embeddings.npz --schbenedikt-status /path/to/cache/schbenedikt_lfw_people_full_frame_embeddings_status.json --recognize-root ../recognize --run-name lfw_10_per_identity_system_comparison_seed2026
```

Artefakte in diesem Verzeichnis: `REPORT.md`, `clustering_comparison.csv`, `clustering_metric_comparison_algorithm_comparison.png`, `clustering_threshold_sweep.csv`, `grouping_outcome_comparison.png`, `identity_grouping_examples.csv`, `identity_grouping_examples.png`, `per_identity_grouping_diagnostics.csv`, `provenance.json`, `summary.json`, `system_comparison.csv`, `system_metric_comparison.png`, `verification_comparison.png`

## Grenzen und Fairness-Hinweise

- Das Sample umfasst 150 Bilder von 15 Identitäten (Seed 2026). Es ist ein diagnostischer Ausschnitt, kein offizieller zertifizierter Benchmark.
- Beide Pipelines nutzen unterschiedliche Detektoren/Alignment (SCRFD-10G + InsightFace vs. DeepFace RetinaFace-first + DeepFace-Alignment) und leicht unterschiedliche Modellgewichte; die gemeinsame Bild-Teilmenge isoliert die Embedding-Qualität, die Ende-zu-Ende-Zeile zeigt das Gesamtsystem.
- Die Clustering-Metriken behandeln Noise als Singletons; `noise_rate` und `identities_with_ungrouped_faces` zeigen das getrennt.
- Die Hybrid-Grouper-Auswertung nutzt eine Portierung des aktuellen SchBenedikt/face-Algorithmus ohne Benutzer-Feedback-Constraints (im Evaluation-Sample nicht vorhanden).
- Alle Messungen laufen auf einer CPU (kein GPU-Nachweis); Zeiten sind nur grobe Orientierung.

