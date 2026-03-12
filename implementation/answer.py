import glob
import os
import re
from pathlib import Path

from langchain_openai import ChatOpenAI
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.messages import SystemMessage, HumanMessage, convert_to_messages
from langchain_core.documents import Document
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import MarkdownTextSplitter
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from dotenv import load_dotenv


load_dotenv(override=True)

USE_OPENROUTER = bool(os.getenv("OPENROUTER_API_KEY"))
DEFAULT_OPENROUTER_MODEL = "openai/gpt-4o-mini"
MODEL = (
    os.getenv("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL)
    if USE_OPENROUTER
    else "gpt-4.1-nano"
)
DB_NAME = str(Path(__file__).parent.parent / "vector_db")
KNOWLEDGE_BASE = str(Path(__file__).parent.parent / "knowledge-base")

embeddings = HuggingFaceEmbeddings(model_name="intfloat/e5-base-v2")
RETRIEVAL_K = 3
DENSE_K = 10
SPARSE_K = 10
RRF_K = 60
RERANK_K = 30
EVIDENCE_K = 10
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

SYSTEM_PROMPT = """
You are a knowledgeable, friendly assistant representing the company Insurellm.
You are chatting with a user about Insurellm.
Use ALL relevant evidence when answering. Combine information across multiple sources if needed.
If some evidence is missing, say so.
Be concise and factual, and ensure your answer covers all aspects of the question.

Evidence:
{evidence}
"""

vectorstore = Chroma(persist_directory=DB_NAME, embedding_function=embeddings)

if USE_OPENROUTER:
    from langchain_openrouter import ChatOpenRouter

    llm = ChatOpenRouter(
        model=MODEL,
        temperature=0,
        api_key=os.getenv("OPENROUTER_API_KEY"),
        app_url=os.getenv("OPENROUTER_APP_URL"),
        app_title=os.getenv("OPENROUTER_APP_TITLE"),
    )
else:
    llm = ChatOpenAI(temperature=0, model_name=MODEL)

_word_re = re.compile(r"[A-Za-z0-9']+")


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _word_re.findall(text)]


def _load_kb_documents() -> list[Document]:
    folders = glob.glob(str(Path(KNOWLEDGE_BASE) / "*"))
    documents: list[Document] = []
    for folder in folders:
        doc_type = os.path.basename(folder)
        loader = DirectoryLoader(
            folder, glob="**/*.md", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"}
        )
        folder_docs = loader.load()
        for doc in folder_docs:
            doc.metadata["doc_type"] = doc_type
            documents.append(doc)
    return documents


def _split_documents(documents: list[Document]) -> list[Document]:
    splitter = MarkdownTextSplitter(chunk_size=1000, chunk_overlap=200)
    return splitter.split_documents(documents)


def _build_bm25_index(chunks: list[Document]) -> tuple[BM25Okapi, list[list[str]]]:
    corpus_tokens = [_tokenize(doc.page_content) for doc in chunks]
    return BM25Okapi(corpus_tokens), corpus_tokens


_kb_docs = _load_kb_documents()
_kb_chunks = _split_documents(_kb_docs)
_bm25, _bm25_tokens = _build_bm25_index(_kb_chunks)
_reranker = CrossEncoder(RERANK_MODEL)
def fetch_context(question: str) -> list[Document]:
    """
    Retrieve relevant context documents for a question.
    """
    dense_docs = vectorstore.similarity_search(question, k=DENSE_K)

    query_tokens = _tokenize(question)
    bm25_scores = _bm25.get_scores(query_tokens)
    sparse_ranked = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)
    sparse_docs = [_kb_chunks[i] for i in sparse_ranked[:SPARSE_K]]

    rrf_scores: dict[str, float] = {}
    doc_by_id: dict[str, Document] = {}

    def add_ranked(docs: list[Document]):
        for rank, doc in enumerate(docs, start=1):
            doc_id = f"{doc.metadata.get('source','')}::{doc.metadata.get('doc_type','')}::{doc.page_content[:80]}"
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)
            doc_by_id[doc_id] = doc

    add_ranked(dense_docs)
    add_ranked(sparse_docs)

    fused_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)
    fused_docs = [doc_by_id[i] for i in fused_ids[:RERANK_K]]

    pairs = [(question, doc.page_content) for doc in fused_docs]
    scores = _reranker.predict(pairs)
    reranked = [doc for doc, _ in sorted(zip(fused_docs, scores), key=lambda x: x[1], reverse=True)]
    return reranked[:EVIDENCE_K]


def _format_evidence(docs: list[Document]) -> str:
    lines: list[str] = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        snippet = doc.page_content.strip().replace("\n", " ")
        lines.append(f"- ({source}) {snippet}")
    return "\n".join(lines)


def answer_question(question: str, history: list[dict] = []) -> tuple[str, list[Document]]:
    """
    Answer the given question with RAG; return the answer and the context documents.
    """
    docs = fetch_context(question)
    evidence = _format_evidence(docs)
    system_prompt = SYSTEM_PROMPT.format(evidence=evidence)
    messages = [SystemMessage(content=system_prompt)]
    messages.extend(convert_to_messages(history))
    messages.append(HumanMessage(content=question))
    response = llm.invoke(messages)
    return response.content, docs[:RETRIEVAL_K]
