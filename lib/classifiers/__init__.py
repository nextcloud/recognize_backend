# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Classifier task processors for the recognize_backend ex-app.

Each module exposes a factory ``build()`` that returns a
:class:`~classifiers._processor.Processor`: ``load`` decodes one local media
file (run in the download thread), ``infer`` turns a batch of loaded items
into one string per item (the value to report back for that task input).
"""

from pillow_heif import register_heif_opener

from . import audio, face, image, video

# Teach Pillow to decode HEIC/HEIF. Task files arrive as extension-less
# temporary downloads, so the format has to be recognized from the content;
# register_heif_opener() hooks into Pillow's open registry by signature and
# is idempotent. Registering here (before any task runs) covers every
# classifier that decodes through PIL, i.e. image and face.
register_heif_opener()

TASK_TYPES = {
    "recognize:audio:classification": audio,
    "recognize:image:classification": image,
    "recognize:image:facerecognition": face,
    "recognize:video:classification": video,
}
