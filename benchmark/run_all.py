"""
run_all.py

One command to run the benchmark end to end:
  1. starts the embedding, retrieval and generation services in the background
  2. waits until each one answers /health
  3. runs run_benchmark.py
  4. shuts the services down again (even if something fails)

Usage (from the repo root):
    python benchmark/run_all.py

Needs GROQ_API_KEY, either in a .env file at the repo root or set in the shell.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
SERVICES = [("embedding", 8001), ("retrieval", 8002), ("generation", 8003)]
STARTUP_TIMEOUT = 180  # seconds; the embedding model can be slow to load the first time


def wait_for_health(name: str, port: int, proc: subprocess.Popen) -> None:
    deadline = time.time() + STARTUP_TIMEOUT
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"{name} service exited early (code {proc.returncode}). See logs/{name}.log")
        try:
            if requests.get(f"http://localhost:{port}/health", timeout=2).status_code == 200:
                print(f"  {name} ready on :{port}")
                return
        except requests.RequestException:
            pass
        time.sleep(1)
    raise RuntimeError(f"{name} service didn't become healthy within {STARTUP_TIMEOUT}s. See logs/{name}.log")


def main() -> int:
    load_dotenv(ROOT / ".env")
    if not os.environ.get("GROQ_API_KEY"):
        print("GROQ_API_KEY is not set. Add it to .env in the repo root or set it in your shell.")
        return 1

    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    procs = []
    try:
        print("Starting services...")
        for name, port in SERVICES:
            log = open(log_dir / f"{name}.log", "w")
            proc = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "main:app", "--port", str(port)],
                cwd=ROOT / "services" / name,
                env=os.environ.copy(),
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            procs.append((name, proc, log))

        for (name, port), (_, proc, _) in zip(SERVICES, procs):
            wait_for_health(name, port, proc)

        print("\nAll services up. Running benchmark...\n")
        return subprocess.call([sys.executable, str(ROOT / "benchmark" / "run_benchmark.py")], cwd=ROOT)
    except RuntimeError as e:
        print(f"\nERROR: {e}")
        return 1
    finally:
        print("\nStopping services...")
        for _, proc, log in procs:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            log.close()


if __name__ == "__main__":
    sys.exit(main())
