from langchain_huggingface import HuggingFaceEmbeddings
from app.core.config import settings
import torch

def get_embedding_model():
    """
    Initializes and returns the local HuggingFace embedding model.
    Using a model optimized for Korean (e.g., jhgan/ko-sroberta-multitask).
    """
    device = settings.EMBEDDING_DEVICE
    if device == "mps" and not torch.backends.mps.is_available():
        print("MPS not available, falling back to cpu")
        device = "cpu"

    print(f"Loading embedding model: {settings.EMBEDDING_MODEL_NAME} on {device}...")
    embeddings = HuggingFaceEmbeddings(
        model_name=settings.EMBEDDING_MODEL_NAME,
        model_kwargs={'device': device},
        encode_kwargs={'normalize_embeddings': True}
    )
    return embeddings
