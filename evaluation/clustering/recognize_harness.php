<?php
// SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Integration harness invoking the ACTUAL Nextcloud Recognize clustering core
// (`OCA\Recognize\Clustering\HDBSCAN`) from the recognize PHP app.
//
// Usage:
//   RECOGNIZE_APP_ROOT=/path/to/recognize php recognize_harness.php < input.json
// or
//   php recognize_harness.php /path/to/recognize < input.json
//
// Input JSON:
//   {
//     "embeddings": [[float, ...], ...],
//     "labels": [string, ...]          (optional; unique detection ids)
//     "min_cluster_size": int,          (optional; default 2)
//     "min_sample_size": int,           (optional; default 2)
//     "min_cluster_separation": float,  (optional; default 0.7)
//     "max_edge_length": float          (optional; default 1.0)
//   }
//
// Output JSON: clusters (lists of zero-based vertex indices), runtime and
// implementation metadata.  The harness performs no clustering logic itself;
// it only constructs the dataset and calls HDBSCAN::predict().

declare(strict_types=1);

$root = getenv('RECOGNIZE_APP_ROOT') ?: ($argv[1] ?? '');
if ($root === '' || !is_file($root . '/vendor/autoload.php')) {
    fwrite(STDERR, "recognize app root/autoload.php not found. Set RECOGNIZE_APP_ROOT or pass the recognize checkout path.\n");
    exit(2);
}
require $root . '/vendor/autoload.php';

use OCA\Recognize\Clustering\HDBSCAN;
use OCA\Recognize\Vendor\Rubix\ML\Datasets\Labeled;

$raw = stream_get_contents(STDIN);
$input = json_decode($raw, true);
if (!is_array($input) || !isset($input['embeddings']) || !is_array($input['embeddings'])) {
    fwrite(STDERR, "Invalid input JSON: expected an 'embeddings' array.\n");
    exit(2);
}
$samples = $input['embeddings'];
$n = count($samples);
if ($n === 0) {
    echo json_encode([
        'clusters' => [],
        'seconds' => 0.0,
        'peak_memory_bytes' => memory_get_peak_usage(true),
        'implementation' => 'OCA\\Recognize\\Clustering\\HDBSCAN',
        'php_version' => PHP_VERSION,
        'parameters' => [
            'min_cluster_size' => $input['min_cluster_size'] ?? 2,
            'min_sample_size' => $input['min_sample_size'] ?? 2,
            'min_cluster_separation' => $input['min_cluster_separation'] ?? 0.7,
            'max_edge_length' => $input['max_edge_length'] ?? 1.0,
        ],
    ]);
    exit(0);
}
$labels = $input['labels'] ?? range(0, $n - 1);
$minClusterSize = (int) ($input['min_cluster_size'] ?? 2);
$minSampleSize = (int) ($input['min_sample_size'] ?? 2);
$minClusterSeparation = (float) ($input['min_cluster_separation'] ?? 0.7);
$maxEdgeLength = (float) ($input['max_edge_length'] ?? 1.0);

$start = microtime(true);
try {
    $dataset = new Labeled($samples, $labels, false);
    $hdbscan = new HDBSCAN($dataset, $minClusterSize, $minSampleSize);
    $clusters = $hdbscan->predict($minClusterSeparation, $maxEdgeLength);
    $serialisedClusters = [];
    foreach ($clusters as $cluster) {
        $vertices = array_map('intval', array_keys($cluster->getClusterVertices()));
        sort($vertices);
        $serialisedClusters[] = $vertices;
    }
    echo json_encode([
        'clusters' => $serialisedClusters,
        'seconds' => microtime(true) - $start,
        'peak_memory_bytes' => memory_get_peak_usage(true),
        'implementation' => 'OCA\\Recognize\\Clustering\\HDBSCAN',
        'php_version' => PHP_VERSION,
        'parameters' => [
            'min_cluster_size' => $minClusterSize,
            'min_sample_size' => $minSampleSize,
            'min_cluster_separation' => $minClusterSeparation,
            'max_edge_length' => $maxEdgeLength,
        ],
    ]);
} catch (Throwable $exception) {
    fwrite(STDERR, get_class($exception) . ': ' . $exception->getMessage() . "\n");
    echo json_encode([
        'error' => get_class($exception) . ': ' . $exception->getMessage(),
        'seconds' => microtime(true) - $start,
    ]);
    exit(1);
}
