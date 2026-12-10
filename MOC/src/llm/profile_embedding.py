import hashlib
import os

import numpy as np

_model = None

def get_sentence_embedding(sentence):
    if os.getenv("MOC_USE_MOCK_EMBEDDINGS") == "1":
        return _mock_embedding(sentence)

    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        default_path = "~/.cache/modelscope/hub/models/sentence-transformers/all-MiniLM-L6-v2"
        model_name = os.getenv("MOC_SENTENCE_TRANSFORMER_MODEL", os.path.expanduser(default_path))
        _model = SentenceTransformer(model_name)
    embeddings = _model.encode(sentence)
    return embeddings


def _mock_embedding(sentence, dim=384):
    digest = hashlib.sha256(str(sentence).encode("utf-8")).digest()
    values = np.frombuffer((digest * ((dim // len(digest)) + 1))[:dim], dtype=np.uint8)
    return (values.astype(np.float32) / 127.5) - 1.0
