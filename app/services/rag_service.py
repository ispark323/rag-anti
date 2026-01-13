from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from app.core.config import settings
from app.services.vector_store import MilvusService

class RAGService:
    def __init__(self):
        self.milvus_service = MilvusService()
        if settings.OPENAI_API_KEY:
            self.llm = ChatOpenAI(
                model_name="gpt-3.5-turbo", 
                openai_api_key=settings.OPENAI_API_KEY,
                temperature=0
            )
        else:
            print("Warning: OPENAI_API_KEY not found. RAG generation will not work.")
            self.llm = None 

    def get_chain(self):
        if not self.llm:
            raise ValueError("LLM is not initialized. Please check your API keys.")

        retriever = self.milvus_service.get_vector_store().as_retriever(search_kwargs={"k": 3})

        # Korean Prompt Template
        prompt_template = """다음 정보를 바탕으로 질문에 답하세요. 만약 정보가 부족하다면 모른다고 답하세요.
        
        문맥(Context):
        {context}
        
        질문(Question):
        {question}
        
        답변(Answer):"""
        
        PROMPT = PromptTemplate(
            template=prompt_template, input_variables=["context", "question"]
        )

        chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            chain_type_kwargs={"prompt": PROMPT},
            return_source_documents=True
        )
        return chain

    def add_document(self, content: str, metadata: dict = None):
        if metadata is None:
            metadata = {}
        self.milvus_service.add_documents([content], [metadata])
        return True

    def query(self, question: str):
        chain = self.get_chain()
        result = chain.invoke({"query": question})
        return result
