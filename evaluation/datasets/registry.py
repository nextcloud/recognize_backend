# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Dataset registry documenting supported and optional evaluation datasets."""

from __future__ import annotations

from typing import Any

DATASET_REGISTRY: dict[str, dict[str, Any]] = {
    "lfw-people": {
        "task": "retrieval, all-pairs verification, clustering",
        "loader": "evaluation.datasets.lfw.load_lfw_people",
        "status": "implemented",
        "protocol": "sklearn fetch_lfw_people (min_faces_per_person=20), seeded balanced sample; crop export matches v1.2.0, full_frame uses original 250x250 frames",
        "default_seed": 2026,
        "default_max_images": 300,
        "homepage": "http://vis-www.cs.umass.edu/lfw/",
        "notes": "Selection matched to SchBenedikt/face v1.2.0 diagnostic; not the official cross-validated LFW protocol. Production SCRFD does not detect the edge-to-edge 125x94 sklearn crops, so full_frame is used for production retrieval/clustering metrics and crop is a detector diagnostic.",
    },
    "lfw-pairs": {
        "task": "verification",
        "loader": "evaluation.datasets.lfw.load_lfw_pairs",
        "status": "implemented",
        "protocol": "LFW test pairs (pairsDevTest.txt), full 250x250 frames, seeded pairs-per-class sample",
        "default_seed": 42,
        "default_pairs_per_class": 200,
        "homepage": "http://vis-www.cs.umass.edu/lfw/",
        "notes": "Additional diagnostic, not the official 10-fold LFW verification benchmark.",
    },
    "cfp-fp": {
        "task": "verification (frontal-profile)",
        "loader": "evaluation.datasets.cfp.load_cfp(protocol='FP')",
        "status": "implemented",
        "protocol": "CFP 10 official FP folds, seeded 50 same + 50 different pairs per fold, seed 20261123",
        "default_seed": 20261123,
        "default_pairs_per_class": 50,
        "homepage": "http://www.cfpw.io/",
        "notes": "Official CFP-FP verification protocol sample; pairs without usable faces are skipped and counted.",
    },
    "cfp-ff": {
        "task": "verification (frontal-frontal)",
        "loader": "evaluation.datasets.cfp.load_cfp(protocol='FF')",
        "status": "implemented",
        "protocol": "CFP 10 official FF folds, seeded 50 same + 50 different pairs per fold, seed 20261123",
        "default_seed": 20261123,
        "default_pairs_per_class": 50,
        "homepage": "http://www.cfpw.io/",
        "notes": "Official CFP-FF verification protocol sample; pairs without usable faces are skipped and counted.",
    },
    "wider-face": {
        "task": "face detection",
        "loader": "evaluation.datasets.wider.discover_wider_layout",
        "status": "implemented",
        "protocol": "WIDER FACE validation set, official easy/medium/hard ground truth mats and 1000-threshold AP",
        "default_seed": 0,
        "homepage": "http://shuoyang1213.me/WIDERFACE/",
        "notes": "Official mats (eval_tools/ground_truth) required for easy/medium/hard; annotation text enables attribute diagnostics.",
    },
    "agedb-30": {
        "task": "verification (age)",
        "loader": "evaluation.datasets.pairs.load_pair_list",
        "status": "generic-adapter",
        "protocol": "Official AgeDB-30 pair list (text)",
        "homepage": "https://ibug.doc.ic.ac.uk/resources/agedb/",
        "notes": "Use generic --protocol pair-list with the official pair file; verify layout/license locally.",
    },
    "calfw": {
        "task": "verification (cross-age)",
        "loader": "evaluation.datasets.pairs.load_pair_list",
        "status": "generic-adapter",
        "protocol": "Calendar Age LFW pair list (text)",
        "homepage": "https://github.com/taoliu-casia/CALFW",
        "notes": "Use generic --protocol pair-list with the official pair file; verify layout/license locally.",
    },
    "cplfw": {
        "task": "verification (cross-pose)",
        "loader": "evaluation.datasets.pairs.load_pair_list",
        "status": "generic-adapter",
        "protocol": "Cross-Pose LFW pair list (text)",
        "homepage": "https://github.com/taoliu-casia/CPLFW",
        "notes": "Use generic --protocol pair-list with the official pair file; verify layout/license locally.",
    },
    "ijb-b": {
        "task": "verification / identification (1:N)",
        "loader": None,
        "status": "restricted",
        "protocol": "NIST IJB-B template/protocol files",
        "homepage": "https://www.nist.gov/programs-projects/face-challenges",
        "notes": "Not downloaded: requires licensed NIST data and template protocol; no adapted loader shipped.",
    },
    "ijb-c": {
        "task": "verification / identification (1:N)",
        "loader": None,
        "status": "restricted",
        "protocol": "NIST IJB-C template/protocol files",
        "homepage": "https://www.nist.gov/programs-projects/face-challenges",
        "notes": "Not downloaded: requires licensed NIST data and template protocol; no adapted loader shipped.",
    },
}


def dataset_registry_summary() -> dict[str, Any]:
    return {key: dict(value) for key, value in DATASET_REGISTRY.items()}


def get_dataset_info(name: str) -> dict[str, Any]:
    """Return a copy of the registry entry for ``name``."""
    if name not in DATASET_REGISTRY:
        raise KeyError(name)
    return dict(DATASET_REGISTRY[name])


def list_datasets() -> list[dict[str, Any]]:
    """Return the registry entries as a list, each including its key as ``name``."""
    return [{"name": key, **value} for key, value in DATASET_REGISTRY.items()]
