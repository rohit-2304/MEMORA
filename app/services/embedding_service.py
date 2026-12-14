"""CPU-compatible embedding service built on Sentence Transformers."""

import logging
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Generates normalized dense embeddings on CPU."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._model: Optional[SentenceTransformer] = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazily load SentenceTransformer, falling back to local cache if offline."""
        if self._model is None:
            logger.info("Loading embedding model '%s' on device '%s'", self.model_name, self.device)
            try:
                self._model = SentenceTransformer(
                    self.model_name,
                    device=self.device,
                    local_files_only=True,
                )
            except Exception as exc:
                logger.info(
                    "Local-only model load missed (%s); trying standard HuggingFace load.",
                    exc,
                )
                self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def is_loaded(self) -> bool:
        """Return True when the underlying model has been initialized."""
        return self._model is not None

    def embed_text(self, text: str) -> list[float]:
        """Generate a single L2-normalized embedding vector."""
        vectors = self.embed_batch([text])
        return vectors[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate L2-normalized embedding vectors for a batch of texts."""
        if not texts:
            return []
        encoded = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        arr = np.asarray(encoded, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr.tolist()

    @staticmethod
    def cosine_similarity_matrix(query_vec: list[float], candidate_vecs: list[list[float]]) -> np.ndarray:
        """Compute cosine similarities between one query vector and N candidate vectors."""
        if not candidate_vecs:
            return np.array([], dtype=np.float32)
        q = np.asarray(query_vec, dtype=np.float32)
        q_norm = np.linalg.norm(q)
        if q_norm > 0:
            q = q / q_norm
        mat = np.asarray(candidate_vecs, dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        mat = mat / norms
        return mat @ q
