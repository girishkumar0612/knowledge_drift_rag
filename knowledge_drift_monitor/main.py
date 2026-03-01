from conflict_detection import check_conflict
from langchain_core.documents import Document
from embedding import get_embedding_model
from vector_store import create_vector_store
def show_versions(vector_store):
    print("\nKnowledge Base Versions:\n")
    all_docs = vector_store.get()
    version_map = {}
    for content, metadata in zip(all_docs["documents"], all_docs["metadatas"]):
        doc_id = metadata["doc_id"]
        version = metadata["version"]
        if doc_id not in version_map:
            version_map[doc_id] = []
        version_map[doc_id].append((version, content))
    for doc_id, versions in version_map.items():
        print(f"Policy: {doc_id}")
        for version, content in sorted(versions):
            print(f"  Version {version}: {content}")
        print("-" * 50)
embedding_model = get_embedding_model()
vector_store = create_vector_store(embedding_model)
base_documents = [
    Document(
        page_content="Employees must work from office 5 days a week.",
        metadata={"doc_id": "work_policy", "version": 1}
    ),
    Document(
        page_content="Minimum password length is 8 characters.",
        metadata={"doc_id": "password_policy", "version": 1}
    ),
    Document(
        page_content="Loan approval requires minimum credit score of 650.",
        metadata={"doc_id": "loan_policy", "version": 1}
    ),
]
existing_docs = vector_store.get()
existing_doc_ids = set(
    metadata["doc_id"]
    for metadata in existing_docs["metadatas"]
)
for doc in base_documents:
    if doc.metadata["doc_id"] not in existing_doc_ids:
        vector_store.add_documents([doc])
new_doc = "Employees must work from office 3 days a week."
print("\n🔎 Conflict Analysis:\n")
results = vector_store.similarity_search_with_score(new_doc, k=5)
latest_versions = {}
for doc, score in results:
    doc_id = doc.metadata["doc_id"]
    version = doc.metadata["version"]
    if doc_id not in latest_versions or version > latest_versions[doc_id][1]:
        latest_versions[doc_id] = (doc, version, score)
for doc_id, (doc, version, score) in latest_versions.items():
    if score < 0.8:
        print("Comparing with:", doc.page_content)
        result = check_conflict(doc.page_content, new_doc)
        print(result)
        if "CONFLICT: YES" in result:
            print("⚠️ Drift detected! Updating knowledge base...")
            new_version = version + 1
            new_document = Document(
                page_content=new_doc,
                metadata={
                    "doc_id": doc_id,
                    "version": new_version
                }
            )
            vector_store.add_documents([new_document])
            print(f"New version {new_version} stored.")
            with open("drift_log.txt", "a") as f:
                f.write(f"\nDrift detected in {doc_id}\n")
                f.write(f"Old version: {version}\n")
                f.write(f"New version: {new_version}\n")
                f.write(f"Reason: {result}\n")
                f.write("-" * 50 + "\n")
        print("-" * 50)
show_versions(vector_store)