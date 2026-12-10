import hashlib
import os

import numpy as np


def get_sentence_embedding(sentence):
    if os.getenv("GDESIGNER_USE_MOCK_EMBEDDINGS") == "1":
        return _mock_embedding(sentence)
    from sentence_transformers import SentenceTransformer

    model_name = os.getenv("GDESIGNER_SENTENCE_TRANSFORMER_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    model = _encoder(model_name)
    embeddings = model.encode(sentence)
    return embeddings


def _mock_embedding(sentence, dim=384):
    digest = hashlib.sha256(str(sentence).encode("utf-8")).digest()
    values = np.frombuffer((digest * ((dim // len(digest)) + 1))[:dim], dtype=np.uint8)
    return (values.astype(np.float32) / 127.5) - 1.0

from functools import lru_cache
@lru_cache(maxsize=2)
def _encoder(name):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name,device="cpu")
