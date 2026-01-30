from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

def split_text(documents, chunk_size=1200, chunk_overlap=100):
    """
    Splits the input documents into smaller chunks using RecursiveCharacterTextSplitter.

    Args:
        documents (list): A list of Document objects to be split.
        chunk_size (int): The maximum size of each chunk.
        chunk_overlap (int): The overlap size between chunks.

    Returns:
        list: A list of Document objects containing the split chunks.
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = []

    for doc in documents:
        # Use page_content instead of text
        doc_chunks = splitter.split_text(doc.page_content)
        #print(f"Document '{doc.metadata.get('name', 'Unnamed')}' split into {len(doc_chunks)} chunks.")
        #for i, chunk in enumerate(doc_chunks):
            #print(f"Chunk {i + 1}:\n{chunk}\n{'-' * 80}")
        chunks.extend(doc_chunks)

    # Convert chunks into Document objects
    nodes = [Document(page_content=chunk) for chunk in chunks]
    return nodes