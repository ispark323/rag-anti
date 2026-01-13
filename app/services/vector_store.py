from langchain_community.vectorstores import Milvus
from app.core.config import settings
from app.services.embedding import get_embedding_model

class MilvusService:
    def __init__(self):
        self.embeddings = get_embedding_model()
        self.connection_args = {
            "host": settings.MILVUS_HOST,
            "port": settings.MILVUS_PORT
        }
        self.collection_name = settings.MILVUS_COLLECTION_NAME

    def get_vector_store(self):
        """
        Returns a Milvus vector store instance.
        """
        return Milvus(
            embedding_function=self.embeddings,
            connection_args=self.connection_args,
            collection_name=self.collection_name,
            auto_id=True,
            drop_old=False 
        )

    def add_documents(self, texts: list[str], metadatas: list[dict] = None):
        """
        Adds texts to the Milvus collection.
        """
        vector_store = self.get_vector_store()
        vector_store.add_texts(texts=texts, metadatas=metadatas)

    def search(self, query: str, k: int = 4):
        """
        Similarity search.
        """
        vector_store = self.get_vector_store()
        return vector_store.similarity_search_with_score(query, k=k)
