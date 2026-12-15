import os
import sys
import socket
import subprocess


def find_available_port(start_port=8501, max_tries=20):
    """Return the first available local port starting at start_port."""
    for port in range(start_port, start_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start_port


def find_python_executable(base_dir):
    """Return the project's venv Python executable if available, else current Python."""
    candidates = [
        os.path.join(base_dir, "venv", "Scripts", "python.exe"),
        os.path.join(base_dir, "venv", "bin", "python"),
    ]
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    return sys.executable


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    app_path = os.path.join(base_dir, "app.py")
    python_exe = find_python_executable(base_dir)
    port = find_available_port(8501)
    url = f"http://localhost:{port}"

    print("==================================================")
    print("  AI-Powered Document Chatbot")
    print("==================================================")
    if port != 8501:
        print(f"Note: Port 8501 is already in use. Using port {port} instead.")
    print(f"Web Interface URL: {url}")
    print("Press Ctrl+C to stop the server.\n")

    cmd = [python_exe, "-m", "streamlit", "run", app_path, "--server.port", str(port)]

    try:
        result = subprocess.run(cmd, cwd=base_dir)
        if result.returncode != 0:
            print(f"\nStreamlit exited with code {result.returncode}.")
    except KeyboardInterrupt:
        print("\nServer stopped.")


if __name__ == "__main__":
    main()
