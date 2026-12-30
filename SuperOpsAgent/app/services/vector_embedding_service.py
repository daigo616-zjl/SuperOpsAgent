"""Local sentence-transformers embedding service."""

from langchain_core.embeddings import Embeddings
from loguru import logger

from app.config import config


class LocalSentenceTransformerEmbeddings(Embeddings):
    """Load a local embedding model and expose LangChain's Embeddings API."""

    def __init__(self, model_path: str, device: str = "cpu", dimensions: int = 0):
        if not model_path:
            raise ValueError("配置本地向量模型时必须设置 LOCAL_EMBEDDING_MODEL_PATH")

        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_path, device=device)
        self.dimensions = self.model.get_sentence_embedding_dimension() or 0
        if dimensions and self.dimensions != dimensions:
            raise ValueError(
                f"本地向量模型维度为 {self.dimensions}，但 LOCAL_EMBEDDING_DIMENSIONS 配置为 {dimensions}"
            )
        logger.info(
            f"本地 SentenceTransformer 向量模型初始化完成 - 模型: {model_path}, "
            f"设备: {device}, 维度: {self.dimensions}"
        )

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts)

    def embed_query(self, text: str) -> list[float]:
        if not text or not text.strip():
            raise ValueError("查询文本不能为空")
        return self._encode([text])[0]


vector_embedding_service = LocalSentenceTransformerEmbeddings(
    model_path=config.local_embedding_model_path,
    device=config.local_embedding_device,
    dimensions=config.local_embedding_dimensions,
)
