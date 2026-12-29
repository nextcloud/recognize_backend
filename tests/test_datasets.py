# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from evaluation.datasets.cfp import load_cfp
from evaluation.datasets.labeled import (
    labeled_images,
    load_labeled_directory,
    select_balanced_subset,
)
from evaluation.datasets.lfw import _parse_lfw_pairs_metadata, load_lfw_people
from evaluation.datasets.pairs import load_pair_list
from evaluation.datasets.wider import discover_wider_layout
from evaluation.datasets.registry import get_dataset_info, list_datasets


def _make_image(path: Path, color: tuple[int, int, int] = (255, 0, 0)) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color).save(path)


def test_select_balanced_subset_is_seeded_and_round_robin():
    identities = {
        "alice": [f"a{i}" for i in range(5)],
        "bob": [f"b{i}" for i in range(5)],
        "carol": [f"c{i}" for i in range(5)],
    }
    first = select_balanced_subset(identities, 7, seed=2026)
    second = select_balanced_subset(identities, 7, seed=2026)
    different = select_balanced_subset(identities, 7, seed=7)
    assert first == second
    assert first != different
    assert sum(len(values) for values in first.values()) == 7
    assert set(first) == {"alice", "bob", "carol"}
    # Round-robin keeps counts within one of each other.
    counts = [len(values) for values in first.values()]
    assert max(counts) - min(counts) <= 1
    # No duplicates.
    all_selected = [item for values in first.values() for item in values]
    assert len(all_selected) == len(set(all_selected))
    # Unlimited returns everything untouched.
    complete = select_balanced_subset(identities, 100, seed=1)
    assert sum(len(values) for values in complete.values()) == 15


def test_labeled_directory_loader_orders_and_metadata(tmp_path):
    root = tmp_path / "labeled"
    _make_image(root / "alice" / "1.jpg")
    _make_image(root / "alice" / "2.jpg")
    _make_image(root / "bob" / "1.png")
    (root / "empty").mkdir()
    (root / "notes.txt").write_text("ignore", encoding="utf-8")
    identities = labeled_images(root)
    assert set(identities) == {"alice", "bob"}
    bundle = load_labeled_directory(root, max_images=10, seed=1)
    try:
        assert bundle.name == "labeled-dir"
        assert [item.label for item in bundle.items] == ["alice", "alice", "bob"]
        assert [item.id for item in bundle.items] == [
            "alice/1.jpg",
            "alice/2.jpg",
            "bob/1.png",
        ]
        assert bundle.metadata["selected_images"] == 3
        assert bundle.metadata["selected_identities"] == 2
        assert bundle.pairs is None
    finally:
        bundle.close()


def test_generic_pair_list_loader(tmp_path):
    root = tmp_path / "pairs"
    _make_image(root / "imgs" / "a.jpg")
    _make_image(root / "imgs" / "b.jpg")
    _make_image(root / "imgs" / "c.jpg")
    pairs_file = root / "pairs.txt"
    pairs_file.write_text(
        "# comment\n"
        "imgs/a.jpg imgs/b.jpg 1\n"
        "imgs/a.jpg,imgs/c.jpg,different\n"
        "\n",
        encoding="utf-8",
    )
    bundle = load_pair_list(root, pairs_file, name="toy-pairs")
    try:
        assert bundle.name == "toy-pairs"
        assert len(bundle.pairs) == 2
        assert [pair.label for pair in bundle.pairs] == [True, False]
        assert len(bundle.items) == 3
        assert bundle.pairs[0].left == "imgs/a.jpg"
        assert bundle.pairs[0].right == "imgs/b.jpg"
        assert bundle.metadata["pair_count"] == 2
        assert bundle.metadata["unique_images"] == 3
    finally:
        bundle.close()


def test_generic_pair_list_rejects_unknown_token(tmp_path):
    pairs_file = tmp_path / "bad.txt"
    pairs_file.write_text("a.jpg b.jpg maybe\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_pair_list(tmp_path, pairs_file)


def test_cfp_loader_sampling_and_fold_groups(tmp_path):
    root = tmp_path / "cfp"
    protocol = root / "Protocol"
    _make_image(protocol / "Data" / "Images" / "frontal" / "subject_1" / "f1.jpg")
    _make_image(protocol / "Data" / "Images" / "frontal" / "subject_2" / "f2.jpg")
    _make_image(protocol / "Data" / "Images" / "profile" / "subject_1" / "p1.jpg")
    _make_image(protocol / "Data" / "Images" / "profile" / "subject_2" / "p2.jpg")
    (protocol / "Pair_list_F.txt").write_text(
        "1 Data/Images/frontal/subject_1/f1.jpg\n"
        "2 Data/Images/frontal/subject_2/f2.jpg\n",
        encoding="utf-8",
    )
    (protocol / "Pair_list_P.txt").write_text(
        "1 Data/Images/profile/subject_1/p1.jpg\n"
        "2 Data/Images/profile/subject_2/p2.jpg\n",
        encoding="utf-8",
    )
    for fold in range(1, 11):
        directory = protocol / "Split" / "FP" / f"{fold:02d}"
        directory.mkdir(parents=True)
        # Same pair: frontal 1 vs profile 1. Different: frontal 2 vs profile 1.
        (directory / "same.txt").write_text("1,1\n1,1\n", encoding="utf-8")
        (directory / "diff.txt").write_text("2,1\n2,1\n", encoding="utf-8")
        ff_directory = protocol / "Split" / "FF" / f"{fold:02d}"
        ff_directory.mkdir(parents=True)
        (ff_directory / "same.txt").write_text("1,1\n", encoding="utf-8")
        (ff_directory / "diff.txt").write_text("1,2\n", encoding="utf-8")

    bundle = load_cfp(root, protocol="FP", pairs_per_class=1, seed=20261123)
    try:
        # 10 folds * (1 same + 1 diff) = 20 pairs.
        assert len(bundle.pairs) == 20
        assert len({pair.group for pair in bundle.pairs}) == 10
        same_pairs = [pair for pair in bundle.pairs if pair.label]
        diff_pairs = [pair for pair in bundle.pairs if not pair.label]
        assert len(same_pairs) == 10 and len(diff_pairs) == 10
        first_same = same_pairs[0]
        assert first_same.left == "Protocol/Data/Images/frontal/subject_1/f1.jpg"
        assert first_same.right == "Protocol/Data/Images/profile/subject_1/p1.jpg"
        first_diff = diff_pairs[0]
        assert first_diff.left == "Protocol/Data/Images/frontal/subject_2/f2.jpg"
        assert first_diff.right == "Protocol/Data/Images/profile/subject_1/p1.jpg"
        # Unique images are deduplicated across pairs.
        assert len(bundle.items) == 3
        assert bundle.metadata["protocol"] == "FP"
    finally:
        bundle.close()
    ff_bundle = load_cfp(root, protocol="FF", pairs_per_class=1, seed=1)
    try:
        assert len(ff_bundle.pairs) == 20
        # FF uses frontal images on both sides.
        assert all("frontal" in pair.left for pair in ff_bundle.pairs)
    finally:
        ff_bundle.close()


def test_lfw_pairs_metadata_parser(tmp_path):
    lfw_home = tmp_path / "lfw_home"
    data_folder = lfw_home / "lfw_funneled"
    for name, files in {
        "Alice": ["Alice_0001.jpg", "Alice_0002.jpg", "Alice_0003.jpg"],
        "Bob": ["Bob_0001.jpg", "Bob_0002.jpg"],
    }.items():
        for file_name in files:
            _make_image(data_folder / name / file_name, (1, 2, 3))
    (lfw_home / "pairsDevTest.txt").write_text(
        "Alice\t1\t2\n"
        "Alice\t2\tBob\t1\n",
        encoding="utf-8",
    )
    targets, pairs = _parse_lfw_pairs_metadata(lfw_home, data_folder)
    assert targets == [True, False]
    assert pairs[0][0].name == "Alice_0001.jpg"
    assert pairs[0][1].name == "Alice_0002.jpg"
    assert pairs[1][0].name == "Alice_0002.jpg"
    assert pairs[1][1].name == "Bob_0001.jpg"


def test_lfw_people_rejects_unknown_image_variant(tmp_path):
    with pytest.raises(ValueError, match="image_variant"):
        load_lfw_people(data_home=tmp_path / "missing", image_variant="thumbnail")


def test_wider_layout_discovery(tmp_path):
    wider = tmp_path / "wider"
    _make_image(wider / "val" / "WIDER_val" / "images" / "0--Parade" / "a.jpg")
    annotation = wider / "annotations" / "wider_face_split" / "wider_face_val_bbx_gt.txt"
    annotation.parent.mkdir(parents=True)
    annotation.write_text("0--Parade/a.jpg\n0\n", encoding="utf-8")
    gt_dir = wider / "eval_tools" / "eval_tools" / "ground_truth"
    gt_dir.mkdir(parents=True)
    for setting in ("easy", "medium", "hard"):
        (gt_dir / f"wider_{setting}_val.mat").write_bytes(b"placeholder")
    layout = discover_wider_layout(wider)
    assert layout.images_root == wider / "val" / "WIDER_val" / "images"
    assert layout.annotations_path == annotation
    assert layout.ground_truth_dir == gt_dir
    summary = layout.summary()
    assert summary["images_found"] == 1
    assert summary["official_subset_mats_available"] is True


def test_dataset_registry_lists_protocols():
    infos = {item["name"]: item for item in list_datasets()}
    for expected in ("lfw-people", "cfp-fp", "cfp-ff", "wider-face", "ijb-b"):
        assert expected in infos
    assert get_dataset_info("ijb-b")["status"] == "restricted"
    assert get_dataset_info("lfw-people")["status"] == "implemented"
    with pytest.raises(KeyError):
        get_dataset_info("does-not-exist")
