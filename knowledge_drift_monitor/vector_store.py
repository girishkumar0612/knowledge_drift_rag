from langchain_community.vectorstores import Chroma
def create_vector_store(embedding_model):
    vector_store = Chroma(
        collection_name="knowledge_base",
        embedding_function=embedding_model,
        persist_directory="./chroma_db"
    )
    return vector_store