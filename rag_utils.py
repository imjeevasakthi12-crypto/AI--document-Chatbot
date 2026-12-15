import os
import sys
import subprocess
import warnings

# Suppress noisy deprecation warnings from community wrappers before importing them
warnings.filterwarnings("ignore", category=DeprecationWarning)

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_VENV_PYTHON = os.path.join(_BASE_DIR, "venv", "Scripts", "python.exe")
if not os.path.isfile(_VENV_PYTHON):
    _VENV_PYTHON = os.path.join(_BASE_DIR, "venv", "bin", "python")

try:
    from dotenv import dotenv_values
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
    from langchain_community.vectorstores import FAISS
except ModuleNotFoundError as exc:
    if (
        __name__ == "__main__"
        and os.path.isfile(_VENV_PYTHON)
        and os.path.abspath(sys.executable).lower() != os.path.abspath(_VENV_PYTHON).lower()
    ):
        raise SystemExit(subprocess.call([_VENV_PYTHON, os.path.abspath(__file__), *sys.argv[1:]]))
    raise ModuleNotFoundError(
        f"{exc}. Please activate the virtual environment or run with '{_VENV_PYTHON}'."
    ) from exc

NOT_AVAILABLE_MESSAGE = "The answer is not available in the uploaded PDF."
ENV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")


def clean_api_key(raw_key):
    """Normalize a pasted API key (strip whitespace, quotes, and optional prefix)."""
    key = (raw_key or "").strip().strip('"').strip("'")
    if key.startswith("GOOGLE_API_KEY="):
        key = key.split("=", 1)[1].strip().strip('"').strip("'")
    if not key or key == "your_gemini_api_key_here":
        return None
    return key


def load_api_key():
    """Load and validate the Google Gemini API key from .env or environment."""
    env_vals = dotenv_values(ENV_PATH)
    file_key = clean_api_key(env_vals.get("GOOGLE_API_KEY"))
    if file_key:
        os.environ["GOOGLE_API_KEY"] = file_key
        return file_key

    env_key = clean_api_key(os.getenv("GOOGLE_API_KEY"))
    if env_key:
        os.environ["GOOGLE_API_KEY"] = env_key
        return env_key

    return None


def _resolve_api_key(api_key=None):
    """Return a validated explicit key or fall back to .env / environment."""
    resolved = clean_api_key(api_key) or load_api_key()
    if not resolved:
        raise ValueError(
            "Gemini API key is missing. Add GOOGLE_API_KEY to .env or enter it in the sidebar."
        )
    return resolved


def _format_api_error(exc):
    """Return a clean, beginner-friendly message for Gemini API errors."""
    msg = str(exc)
    if "API_KEY_INVALID" in msg or "API key not valid" in msg:
        return (
            "Your Gemini API key is invalid. Please get a valid API key from "
            "Google AI Studio (https://aistudio.google.com/apikey) — it starts with 'AIza' — "
            "and paste it into .env or the sidebar without extra quotes or spaces."
        )
    if "RESOURCE_EXHAUSTED" in msg or "429" in msg:
        return "Gemini API rate limit or quota exceeded. Please wait a moment and try again."
    if "ConnectError" in msg or "getaddrinfo failed" in msg:
        return "Could not reach the Gemini API. Please check your internet connection and try again."
    return f"Gemini API error: {msg}"


def extract_pdf_text(pdf_file):
    """Extract text from a PDF file path or uploaded file-like object."""
    try:
        pdf_reader = PdfReader(pdf_file)
    except PdfReadError as exc:
        raise ValueError("The uploaded file is not a valid or readable PDF.") from exc
    except Exception as exc:
        raise ValueError(f"Could not open the PDF file: {exc}") from exc

    page_count = len(pdf_reader.pages)
    if page_count == 0:
        raise ValueError("The uploaded PDF has no pages.")

    pages_text = []
    for page in pdf_reader.pages:
        page_text = page.extract_text()
        if page_text and page_text.strip():
            pages_text.append(page_text.strip())

    full_text = "\n\n".join(pages_text)
    if not full_text.strip():
        raise ValueError(
            "No readable text was found in this PDF. It may be scanned or image-only."
        )

    return full_text, page_count


def create_vector_store(text, api_key=None):
    """Split text into chunks, generate Gemini embeddings, and store them in FAISS."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = text_splitter.split_text(text)
    if not chunks:
        raise ValueError("Could not split the PDF text into processable chunks.")

    resolved_key = _resolve_api_key(api_key)
    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        google_api_key=resolved_key,
    )
    try:
        vector_store = FAISS.from_texts(chunks, embeddings)
    except Exception as exc:
        raise ValueError(_format_api_error(exc)) from exc
    return vector_store, len(chunks)


def _extract_response_text(response):
    """Extract clean text from a LangChain AIMessage response."""
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
        return "\n".join(p for p in parts if p).strip()
    return str(content).strip()


def ask_document_question(vector_store, question, k=4, api_key=None, target_language="English"):
    """Retrieve relevant chunks from FAISS and answer strictly using Gemini."""
    relevant_docs = vector_store.similarity_search(question, k=k)
    if not relevant_docs:
        return NOT_AVAILABLE_MESSAGE, []

    sources = [doc.page_content for doc in relevant_docs]
    context = "\n\n---\n\n".join(sources)

    clean_lang = (target_language or "English").strip()
    language_rule = (
        f"3. IMPORTANT: Write the ENTIRE final answer strictly in {clean_lang} "
        f"(use {clean_lang} script/language, NOT English, even if the Context or Question is in English).\n"
        f"4. If the answer cannot be found in the Context, reply strictly in {clean_lang} "
        f"stating that the answer is not available in the uploaded PDF."
        if clean_lang.lower() != "english"
        else f'3. If the answer cannot be found in the Context, reply with exactly:\n"{NOT_AVAILABLE_MESSAGE}"'
    )

    prompt = f"""You are a helpful AI assistant answering questions strictly from the provided PDF context.
Rules:
1. Use ONLY the information in the Context below to answer the Question.
2. Do NOT use outside knowledge or make assumptions beyond what is written in the Context.
{language_rule}

Context:
{context}

Question:
{question}

Answer:"""

    resolved_key = _resolve_api_key(api_key)
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=resolved_key,
    )
    try:
        response = llm.invoke(prompt)
    except Exception as exc:
        raise ValueError(_format_api_error(exc)) from exc
    answer = _extract_response_text(response) or NOT_AVAILABLE_MESSAGE

    if answer == NOT_AVAILABLE_MESSAGE:
        return answer, []
    return answer, sources


def translate_text(text, target_language, api_key=None):
    """Translate extracted PDF text into the requested target language using Gemini."""
    clean_language = (target_language or "").strip()
    if not clean_language:
        raise ValueError("Please specify a target language for translation.")
    if not text or not text.strip():
        raise ValueError("There is no text to translate.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=3500,
        chunk_overlap=0,
    )
    chunks = splitter.split_text(text)

    resolved_key = _resolve_api_key(api_key)
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=resolved_key,
    )

    translated_parts = []
    for chunk in chunks:
        prompt = f"""Translate the following text accurately into {clean_language}.
Preserve the original meaning, formatting, and structure as much as possible.
Return ONLY the translated text without extra commentary.

Text:
{chunk}"""
        try:
            response = llm.invoke(prompt)
        except Exception as exc:
            raise ValueError(_format_api_error(exc)) from exc
        translated_chunk = _extract_response_text(response)
        if translated_chunk:
            translated_parts.append(translated_chunk)

    return "\n\n".join(translated_parts)


if __name__ == "__main__":
    configured_key = load_api_key()
    print("rag_utils loaded successfully.")
    print(f"GOOGLE_API_KEY configured: {'Yes' if configured_key else 'No (add it to .env)'}")
    print("To start the web app, run: python main.py")
    print("To start terminal mode, run: python cli_app.py")
