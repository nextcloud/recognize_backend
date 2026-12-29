# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reproducible evaluation suite for the Nextcloud face recognition pipeline.

The suite exercises the production detection, alignment and embedding code in
``lib/classifiers/face.py``.  It is intentionally kept outside the runtime
image: datasets, model weights and derived embedding caches stay in external
directories and are never written into the repository by the evaluation
tools.
"""

__all__ = ["__version__"]
__version__ = "1.0.0"
