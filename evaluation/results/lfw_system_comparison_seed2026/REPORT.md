# Head-to-head face system comparison: `lfw_system_comparison_seed2026`

- Generated (UTC): 2026-12-19T18:19:31.318947+00:00
- Dataset: LFW people retrieval sample (full-frame 250x250) (300 images, 62 identities, seed 2026)
- Threshold for TAR/FAR: 0.4
- Scope: diagnostic on the same 300-image sample; not a guarantee for other collections.

## Kurzfassung der Messergebnisse

- **Erkennung / Einbettung:** `recognize_backend` bettet 296/300 Bilder ein (98.7%), `SchBenedikt/face` 300/300 (100.0%).
- **Retrieval Top-1:** aktuell 98.99% vs. neu 98.00%; Verifikation AUC 0.9914 vs. 0.9844; EER 1.95% vs. 3.62%.
- **Gruppierung (End-to-End):** aktuell bleiben 54/62 Identitäten in genau einer Gruppe (ohne ungruppierte Gesichter), neu 56/62.
- **Unclustered/Noise:** aktuell 15 Gesichter (5.07%), neu 0 (0.00%).
- **Falsch zusammengeführte Cluster:** aktuell 1, neu 1.
- **Nur Gruppierungswechsel (aktuelle Embeddings + SchBenedikt/face Hybrid-Grouper):** Pairwise F1 0.9560 → 0.9857, intakte Identitäten 54 → 59, Noise 15 → 0.

## 1. Exakter Erkennungs- und Embedding-Vergleich

### 1.1 Ende-zu-Ende auf demselben 300-Bilder-Sample

| System | Bilder eingebettet | Abdeckung | Kein Gesicht | Mehrere Gesichter | Retrieval Top-1 | Top-5 | MRR | mAP | AUC | AP | EER | EER-Threshold | TAR@0.4 | FAR@0.4 | TAR@FAR1% | TAR@FAR0.1% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| recognize_backend | 296/300 | 98.7% | 4 | 46 | 98.99% | 98.99% | 0.9901 | 0.9807 | 0.9914 | 0.9803 | 1.95% | 0.1318 | 97.87% | 0.012% | 98.05% | 98.05% |
| SchBenedikt/face | 300/300 | 100.0% | 0 | 56 | 98.00% | 98.33% | 0.9823 | 0.9632 | 0.9844 | 0.9614 | 3.62% | 0.1160 | 85.17% | 0.005% | 96.21% | 95.69% |

### 1.2 Nur auf den gemeinsam eingebetteten Bildern (Embedding-Qualität isoliert)

Beide Systeme haben 296 Bilder gemeinsam eingebettet (564 Same-Pairs, 43096 Different-Pairs).

| System | Bilder | Retrieval Top-1 | Top-5 | MRR | mAP | AUC | AP | EER | TAR@0.4 | FAR@0.4 | TAR@FAR1% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| recognize_backend | 296 | 98.99% | 98.99% | 0.9901 | 0.9807 | 0.9914 | 0.9803 | 1.95% | 97.87% | 0.012% | 98.05% |
| SchBenedikt/face | 296 | 97.97% | 98.31% | 0.9820 | 0.9627 | 0.9845 | 0.9620 | 3.55% | 85.64% | 0.005% | 96.28% |

Große Grafiken:

![System metric comparison](system_metric_comparison.png)

![Verification comparison](verification_comparison.png)

## 2. Gruppierung: aktuelle Gruppen vs. neue Gruppen

Aktuell = `recognize_backend`-Embeddings + PHP HDBSCAN aus Nextcloud Recognize (min_cluster_separation=0.7, max_edge_length=1.0). Neu = `SchBenedikt/face`-Embeddings + Hybrid-Grouper (threshold=0.35, margin=0.04, core_min_size=3). Zusätzlich sind die zwei Kreuzkombinationen sowie die gemeinsame Bild-Teilmenge ausgewiesen.

| Konfiguration | Scope | Punkte | Cluster | Noise | Pairwise P | Pairwise R | Pairwise F1 | BCubed F1 | ARI | Intakte Identitäten | Sauber intakt (ohne False Merge) | In 2+ Gruppen gesplittet | Mit ungruppierten Gesichtern | False-Merge-Cluster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| recognize_backend aktuell (PHP HDBSCAN 0.7/1.0) | end_to_end | 296 | 60 | 5.07% | 0.9905 | 0.9238 | 0.9560 | 0.9663 | 0.9554 | 54/62 | 53/62 | 1 | 7 | 1 |
| SchBenedikt/face aktuell (Hybrid-Grouper 0.35/0.04) | end_to_end | 300 | 67 | 0.00% | 0.9911 | 0.9586 | 0.9746 | 0.9810 | 0.9743 | 56/62 | 55/62 | 6 | 0 | 1 |
| recognize_backend Embeddings + SchBenedikt/face Hybrid-Grouper | end_to_end | 296 | 64 | 0.00% | 0.9910 | 0.9805 | 0.9857 | 0.9892 | 0.9856 | 59/62 | 58/62 | 3 | 0 | 1 |
| SchBenedikt/face Embeddings + PHP HDBSCAN 0.7/1.0 | end_to_end | 300 | 39 | 43.33% | 1.0000 | 0.5052 | 0.6712 | 0.7542 | 0.6684 | 21/62 | 21/62 | 0 | 41 | 0 |
| recognize_backend aktuell (gemeinsame Bild-Teilmenge) | common_subset | 296 | 60 | 5.07% | 0.9905 | 0.9238 | 0.9560 | 0.9663 | 0.9554 | 54/62 | 53/62 | 1 | 7 | 1 |
| SchBenedikt/face aktuell (gemeinsame Bild-Teilmenge) | common_subset | 296 | 67 | 0.00% | 0.9908 | 0.9592 | 0.9748 | 0.9810 | 0.9745 | 56/62 | 55/62 | 6 | 0 | 1 |

![Grouping outcomes](grouping_outcome_comparison.png)

![Clustering metric comparison](clustering_metric_comparison.png)

## 3. Problemfall gleiche Person → mehrere Gruppen / nicht gruppiert

Die folgenden Tabellen und Grafiken benennen genau die Identitäten, bei denen eine Person auf mehrere erkannte Gruppen verteilt oder gar nicht gruppiert (Noise) wurde. Spalten: `groups` = Gruppenanzahl ohne Noise; `grouping` = Gruppengrößen plus `noise:n`; `intakt` = alle Gesichter in genau einer Gruppe und kein Noise.

| Identität | Gesichter | aktuell: Gruppen | aktuell: Noise | aktuell: Gruppierung | neu: Gruppen | neu: Noise | neu: Gruppierung | aktuell intakt? | neu intakt? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Jennifer Capriati | 5 | 0 | 5 | noise:5 | 1 | 0 | 5 | no | yes |
| George W Bush | 5 | 2 | 0 | 4 + 1 | 1 | 0 | 5 | no | yes |
| Arnold Schwarzenegger | 5 | 1 | 1 | 4 + noise:1 | 1 | 0 | 5 | no | yes |
| Jeremy Greenstock | 5 | 1 | 1 | 4 + noise:1 | 1 | 0 | 5 | no | yes |
| Serena Williams | 5 | 1 | 1 | 4 + noise:1 | 1 | 0 | 5 | no | yes |
| Winona Ryder | 5 | 0 | 4 | noise:4 | 2 | 0 | 4 + 1 | no | no |
| Jennifer Aniston | 5 | 1 | 2 | 3 + noise:2 | 2 | 0 | 4 + 1 | no | no |
| Mahmoud Abbas | 5 | 1 | 1 | 4 + noise:1 | 2 | 0 | 4 + 1 | no | no |
| Colin Powell | 5 | 1 | 0 | 5 | 2 | 0 | 4 + 1 | yes | no |
| David Beckham | 5 | 1 | 0 | 5 | 2 | 0 | 4 + 1 | yes | no |
| Megawati Sukarnoputri | 5 | 1 | 0 | 5 | 2 | 0 | 4 + 1 | yes | no |

![Worst identity grouping examples](identity_grouping_examples.png)

Die vollständige Liste pro Identität für alle Konfigurationen liegt in `per_identity_grouping_diagnostics.csv`.

## 4. Schwellwert-Sensitivität des Hybrid-Groupers

Explorativ (nicht zum Tuning auf diesem Sample gedacht): Varianten des SchBenedikt/face-Hybrid-Groupers mit unterschiedlichem `threshold` auf beiden Embedding-Sätzen. Zeigt, ob die Verbesserung von einem einzelnen Schwellwert abhängt.

| Embeddings | Threshold | Cluster | Noise | Pairwise F1 | BCubed F1 | ARI | Intakte Identitäten | In 2+ Gruppen | Mit ungruppierten Gesichtern |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| recognize_backend embeddings | 0.25 | 63 | 0.00% | 0.9685 | 0.9817 | 0.9681 | 59 | 3 | 0 |
| recognize_backend embeddings | 0.30 | 64 | 0.00% | 0.9857 | 0.9892 | 0.9856 | 59 | 3 | 0 |
| recognize_backend embeddings | 0.35 | 64 | 0.00% | 0.9857 | 0.9892 | 0.9856 | 59 | 3 | 0 |
| recognize_backend embeddings | 0.40 | 64 | 0.00% | 0.9857 | 0.9892 | 0.9856 | 59 | 3 | 0 |
| recognize_backend embeddings | 0.45 | 64 | 0.00% | 0.9857 | 0.9892 | 0.9856 | 59 | 3 | 0 |
| recognize_backend embeddings | 0.50 | 65 | 0.00% | 0.9821 | 0.9865 | 0.9819 | 58 | 4 | 0 |
| recognize_backend embeddings | 0.55 | 66 | 0.00% | 0.9803 | 0.9848 | 0.9800 | 58 | 4 | 0 |
| SchBenedikt/face embeddings | 0.25 | 65 | 0.00% | 0.9416 | 0.9664 | 0.9408 | 56 | 6 | 0 |
| SchBenedikt/face embeddings | 0.30 | 66 | 0.00% | 0.9578 | 0.9738 | 0.9572 | 56 | 6 | 0 |
| SchBenedikt/face embeddings | 0.35 | 67 | 0.00% | 0.9746 | 0.9810 | 0.9743 | 56 | 6 | 0 |
| SchBenedikt/face embeddings | 0.40 | 71 | 0.00% | 0.9581 | 0.9686 | 0.9576 | 52 | 10 | 0 |
| SchBenedikt/face embeddings | 0.45 | 83 | 0.00% | 0.9289 | 0.9459 | 0.9280 | 47 | 15 | 0 |
| SchBenedikt/face embeddings | 0.50 | 89 | 0.00% | 0.9118 | 0.9326 | 0.9108 | 44 | 18 | 0 |
| SchBenedikt/face embeddings | 0.55 | 116 | 0.00% | 0.8187 | 0.8634 | 0.8168 | 32 | 30 | 0 |

## 4b. Enger Bildzuschnitt (Crop) vs. Padding: der größte Detektions-Engpass

Enge Ausschnitte (125×94 LFW-Crops oder CFP-Profilbilder) scheitern bei SCRFD ohne Rand fast vollständig. Ein 64-px-Rand ist in der Produktion noch nicht aktiv, zeigt aber das Potenzial. Die Zeilen mit `diagnostic_only=yes` sind ausdrücklich Diagnose, keine Produktionseinstellung.

| Variante | Bilder eingebettet | Abdeckung | Retrieval Top-1 | AUC | EER | Nur Diagnose? |
| --- | --- | --- | --- | --- | --- | --- |
| LFW Full-Frame 250×250 (aktuell, Produktion) | 296/300 | 98.7% | 98.99% | 0.9914 | 1.95% | no |
| LFW enger Crop 125×94, ohne Rand | 1/300 | 0.3% | n/a | n/a | n/a | no |
| LFW enger Crop + 64 px Rand | 300/300 | 100.0% | 99.67% | 0.9962 | 0.69% | yes |
| CFP-FP Profilbilder, ohne Rand | 137/1699 | 8.1% | n/a | n/a | n/a | no |
| CFP-FP Profilbilder + 64 px Rand | 1620/1699 | 95.4% | n/a | 0.9990 | 0.88% | yes |

![Detection coverage by framing](detection_framing_comparison.png)

## 5. Konkrete Verbesserungstipps (mit gemessenem Effekt)

### Tipp 1: Gruppierungsalgorithmus der Nextcloud-Recognize-App durch Hybrid-Grouper ersetzen oder ergänzen

Auf denselben `recognize_backend`-Embeddings verbessert der SchBenedikt/face Hybrid-Grouper (0.35/0.04/core_min_size=3) den Pairwise F1 von 0.9560 → 0.9857 und BCubed F1 von 0.9663 → 0.9892; die Zahl intakter Identitäten steigt von 54 auf 59, während Noise von 15 auf 0 fällt. False-Merge-Cluster bleiben 1 → 1. Konkret: Der Hybrid-Grouper clustert alle Gesichter ohne Noise, nutzt einen Centroid-Margin gegen Mehrdeutigkeit und eine Core-Refinement-Stufe gegen Brücken-Gesichter. In der App wäre das als alternative Grouping-Implementierung mit denselben Review-Mechanismen umsetzbar; die Schwellwerte sind modellabhängig (Buffalo_L 0.35, ArcFace 0.55).

### Tipp 2: Pipeline-/Modellwechsel auf SchBenedikt/face prüfen (oder dessen Detektor-/Alignment-Vorteile übernehmen)

End-to-End bettet SchBenedikt/face 300/300 Bilder ein gegenüber 296/300 bei `recognize_backend`. Retrieval Top-1: 98.99% vs. 98.00%; Verifikation AUC: 0.9914 vs. 0.9844; EER: 1.95% vs. 3.62%. Auf der gemeinsamen Bild-Teilmenge (296 Bilder) bleibt der Vergleich fair: AUC 0.9914 vs. 0.9845, EER 1.95% vs. 3.55%. Der Wechsel bringt vor allem beim Gruppieren sehr viel (siehe oben), bei der Embedding-Qualität auf LFW ist der Unterschied kleiner. Daher lohnt sich zuerst der Grouping-Wechsel; ein Detektor-/Alignment-Wechsel ist sinnvoll, wenn auch die Bilderfassung/Abdeckung verbessert werden soll.

### Tipp 3: Enge Bildausschnitte vor der Detektion mit neutralem Rand/Letterbox behandeln

Der größte Abdeckungs-Engpass sind enge Bildausschnitte. LFW-Crop 125×94: ohne Rand 1/300 (0.3%), mit 64-px-Rand 300/300 (100.0%), dabei Top-1 99.67% und AUC 0.9962 (Rand nur diagnostisch). CFP-FP: ohne Rand 137/1699 (8.1%), mit 64-px-Rand 1620/1699 (95.4%), AUC 0.9990, EER 0.88%. Tipp: Vor SCRFD eine aspect-preserving Letterbox bzw. neutralen Rand für sehr eng beschnittene Uploads prüfen. Erwarteter Effekt: nahezu vollständige Detektion statt Totalausfall bei engen Crops, ohne Änderung an Modell oder Schwellwert.

### Tipp 4: Inkrementelles/Batch-Gruppieren nicht als alleinige Qualitätsquelle verwenden

Die bestehende Batch-/Inkremental-Emulation der Recognize-App auf dem 300-Bilder-LFW-Sample fällt über 3 Batches von Pairwise F1 0.8302 (Batch 1) auf 0.4571 (Batch 3) und Noise auf 64.5% (Final). Ursache im Harness: Referenz-Sampling/Overlap-Voting behält nur einen Teil der frischen Gesichter in Clustern; viele frische Gesichter bleiben unclustered. Tipp: Regelmäßiges vollständiges Re-Clustering mit dem Hybrid-Grouper oder ein inkrementeller Modus mit Multi-Prototype-/Centroid-Prüfung (wie in SchBenedikt/face `incremental_identity`/Review-Vorschlägen). Erwarteter Effekt: kein Einbruch der Recall-/Noise-Werte über Batches; auf dem Einzelbatch-Sample zeigt der Hybrid-Grouper Pairwise F1 0.9746 und 0 Noise-Gesichter.

### Tipp 5: Manuelle Review-Vorschläge für verbleibende Fragmentierung einbauen

Auch nach der Verbesserung bleiben im 62-Identitäten-Sample noch 6 fragmentierte Identitäten (davon 6 in 2+ Gruppen, 0 mit ungruppierten Gesichtern). SchBenedikt/face bietet dafür `propose_cluster_merges` und `propose_cluster_splits` (Centroid-Nähe bzw. schwächstes Gruppenmitglied). Tipp: Diese Vorschläge in der Nextcloud-Review-Oberfläche anzeigen und nur nach Bestätigung anwenden; so bleibt die automatische Precision hoch, während Nutzer die verbleibenden Fehler schnell korrigieren können. Zusätzlich: `identity_feedback` (same/different) als Must-/Cannot-Link-Constraints nutzen; der Hybrid-Grouper unterstützt sie bereits.

### Tipp 6: Schwellwert 0.40 beibehalten, aber pro Modell kalibrieren

Für `recognize_backend` auf diesem Sample gilt bei Threshold 0.40: TAR 97.87% bei FAR 0.012%; EER liegt bei 1.95% (Threshold 0.1318). Bei 0.30 wäre TAR 98.05% bei FAR 0.012%. Auf dem 300-Bilder-LFW-Sample bringt 0.30 nur einen kleinen TAR-Gewinn (97.87% → 98.05%, FAR unverändert 0.0116%), bei CFP/Profilbildern ist der Unterschied größer. Tipp: Threshold nicht global ändern, sondern pro Embedding-Modell und Qualitäts-/Pose-Signal kalibrieren; bei unsicheren Grenzfällen lieber Review anzeigen als automatisch zu mergen.

### Tipp 7: Detektions-Coverage und Mehrfachgesichter getrennt überwachen

Auf diesem 300-Bilder-Sample erkennt `recognize_backend` 296/300 Bilder, davon 46 mit mehreren Gesichtern; SchBenedikt/face erkennt 300/300 bei 56 Mehrfachgesichtern. Die aktuelle Produktion wählt im Retrieval/Verification-Protokoll nur das größte Gesicht pro Bild; für echte Fotoalben sollten alle Gesichter eines Bildes als separate Detektionen in die Gruppierung eingehen (das tut der Produktionspfad bereits, die Evaluation hier nutzt bewusst ein Embedding pro Bild). Tipp: Zusätzlich eine bildbasierte Auswertung mit allen Gesichtern und eine Qualitäts-/Pose-Prüfung ergänzen.

## 6. Reproduktion und Artefakte

```bash
# 1) recognize_backend Embeddings (bereits vorhanden):
.venv/bin/python scripts/evaluate_face_recognition.py --protocol lfw-people --lfw-data-home /home/schaechner/datasets/lfw/sklearn --lfw-image-variant full_frame --max-images 300 --seed 2026 --storage-root /path/to/storage --output-dir evaluation/results --run-name lfw_people_seed2026
# 2) SchBenedikt/face Embeddings auf exakt demselben Manifest:
FACE_DATA_DIR=/tmp/face-eval-data /path/to/face/.venv/bin/python scripts/extract_schbenedikt_embeddings.py --face-repo /path/to/face --manifest evaluation/results/lfw_people_seed2026/manifest.json --output-npz /path/to/cache/schbenedikt_lfw_people_full_frame_embeddings.npz --output-status /path/to/cache/schbenedikt_lfw_people_full_frame_embeddings_status.json
# 3) Vergleich, Tabellen, Grafiken, Report:
.venv/bin/python scripts/compare_face_systems.py --recognize-manifest evaluation/results/lfw_people_seed2026/manifest.json --recognize-summary evaluation/results/lfw_people_seed2026/summary.json --recognize-npz /path/to/cache/lfw_people_full_frame_embeddings.npz --schbenedikt-npz /path/to/cache/schbenedikt_lfw_people_full_frame_embeddings.npz --schbenedikt-status /path/to/cache/schbenedikt_lfw_people_full_frame_embeddings_status.json --recognize-root ../recognize --run-name lfw_system_comparison_seed2026
```

Artefakte in diesem Verzeichnis: `REPORT.md`, `clustering_comparison.csv`, `clustering_metric_comparison_algorithm_comparison.png`, `clustering_threshold_sweep.csv`, `detection_framing_comparison.png`, `grouping_outcome_comparison.png`, `identity_grouping_examples.csv`, `identity_grouping_examples.png`, `per_identity_grouping_diagnostics.csv`, `provenance.json`, `summary.json`, `system_comparison.csv`, `system_metric_comparison.png`, `verification_comparison.png`

## Grenzen und Fairness-Hinweise

- Das Sample umfasst 300 Bilder von 62 Identitäten (Seed 2026). Es ist ein diagnostischer Ausschnitt, kein offizieller zertifizierter Benchmark.
- Beide Pipelines nutzen unterschiedliche Detektoren/Alignment (SCRFD-10G + InsightFace vs. DeepFace RetinaFace-first + DeepFace-Alignment) und leicht unterschiedliche Modellgewichte; die gemeinsame Bild-Teilmenge isoliert die Embedding-Qualität, die Ende-zu-Ende-Zeile zeigt das Gesamtsystem.
- Die Clustering-Metriken behandeln Noise als Singletons; `noise_rate` und `identities_with_ungrouped_faces` zeigen das getrennt.
- Die Hybrid-Grouper-Auswertung nutzt eine Portierung des aktuellen SchBenedikt/face-Algorithmus ohne Benutzer-Feedback-Constraints (im Evaluation-Sample nicht vorhanden).
- Alle Messungen laufen auf einer CPU (kein GPU-Nachweis); Zeiten sind nur grobe Orientierung.

