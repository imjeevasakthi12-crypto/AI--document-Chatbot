import os
import sys
import subprocess
from getpass import getpass

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_VENV_PYTHON = os.path.join(_BASE_DIR, "venv", "Scripts", "python.exe")
if not os.path.isfile(_VENV_PYTHON):
    _VENV_PYTHON = os.path.join(_BASE_DIR, "venv", "bin", "python")

try:
    from rag_utils import (
        clean_api_key,
        load_api_key,
        extract_pdf_text,
        create_vector_store,
        ask_document_question,
        translate_text,
    )
except ModuleNotFoundError as exc:
    if (
        os.path.isfile(_VENV_PYTHON)
        and os.path.abspath(sys.executable).lower() != os.path.abspath(_VENV_PYTHON).lower()
    ):
        raise SystemExit(subprocess.call([_VENV_PYTHON, os.path.abspath(__file__), *sys.argv[1:]]))
    raise SystemExit(f"Missing dependency ({exc}). Please run using '{_VENV_PYTHON}'.")


def main():
    print("==================================================")
    print("  AI-Powered Document Chatbot (Terminal Mode)")
    print("==================================================")

    # Ensure Gemini API key is available from .env or user input
    if not load_api_key():
        print("GOOGLE_API_KEY was not found in the .env file.")
        entered_key = clean_api_key(
            getpass("Enter your Gemini API key for this session (or press Enter to exit): ")
        )
        if not entered_key:
            print("Exiting. Please add GOOGLE_API_KEY to .env and try again.")
            return
        os.environ["GOOGLE_API_KEY"] = entered_key

    vector_store = None
    doc_text = ""
    doc_name = ""
    page_count = 0
    chunk_count = 0

    while True:
        # Step 1: Upload and process a PDF document
        if vector_store is None:
            print("\nStep 1: Upload a PDF Document")
            print("  [1] Upload PDF by entering file path")
            print("  [2] Exit")

            choice = input("Select an option (1 or 2): ").strip()
            if choice == "2" or choice.lower() in ("exit", "quit"):
                print("Goodbye!")
                break
            if choice != "1":
                print("Invalid choice. Please enter 1 or 2.")
                continue

            pdf_path = input("Enter the PDF file path: ").strip().strip('"').strip("'")
            if not os.path.isfile(pdf_path) or not pdf_path.lower().endswith(".pdf"):
                print("Error: File not found or not a valid .pdf file. Please try again.")
                continue

            print("\nProcessing PDF...")
            try:
                print("- Extracting text using PyPDF...")
                doc_text, page_count = extract_pdf_text(pdf_path)

                print("- Splitting text and creating Gemini embeddings in FAISS...")
                vector_store, chunk_count = create_vector_store(doc_text)
                doc_name = os.path.basename(pdf_path)

                print(
                    f"\nSuccess! '{doc_name}' is ready "
                    f"({page_count} pages, {chunk_count} indexed chunks)."
                )
            except Exception as exc:
                print(f"Error processing PDF: {exc}")
                vector_store = None
                continue

        # Step 2: Post-upload options menu
        print("\n--------------------------------------------------")
        print(f"Active Document: {doc_name} ({page_count} pages, {chunk_count} chunks)")
        print("Options:")
        print("  [1] Enter questions about this PDF")
        print("  [2] Translate this PDF to another language")
        print("  [3] Upload a different PDF")
        print("  [4] Exit")
        print("--------------------------------------------------")

        action = input("Select an option (1, 2, 3, or 4): ").strip()

        if action == "1":
            target_lang = input("Answer language (press Enter for English): ").strip() or "English"
            print(f"\nAsk your questions below (Answers in {target_lang}).")
            print("(Type 'back' to return to the menu, or 'exit' to quit.)")
            while True:
                try:
                    question = input("\nQuestion: ").strip()
                except (KeyboardInterrupt, EOFError):
                    print("\nGoodbye!")
                    return

                if not question:
                    continue
                if question.lower() == "back":
                    break
                if question.lower() in ("exit", "quit"):
                    print("Goodbye!")
                    return

                try:
                    print("Searching document and generating answer...")
                    answer, _ = ask_document_question(
                        vector_store,
                        question,
                        target_language=target_lang,
                    )
                    print(f"\nAI Answer:\n{answer}")
                except Exception as exc:
                    print(f"\nError generating answer: {exc}")

        elif action == "2":
            target_lang = input("Enter target language (e.g., Hindi, Telugu, Spanish): ").strip()
            if not target_lang:
                print("Please enter a valid target language.")
                continue
            try:
                print(f"\nTranslating '{doc_name}' to {target_lang}... Please wait.")
                translated = translate_text(doc_text, target_lang)
                print(f"\n--- Translated Document ({target_lang}) ---\n")
                print(translated)
                print("\n-------------------------------------------")
            except Exception as exc:
                print(f"\nTranslation error: {exc}")

        elif action == "3":
            vector_store = None
            doc_text = ""
            doc_name = ""
            page_count = 0
            chunk_count = 0

        elif action == "4" or action.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        else:
            print("Invalid choice. Please enter 1, 2, 3, or 4.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye!")
