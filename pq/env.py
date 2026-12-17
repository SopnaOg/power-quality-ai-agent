"""Load KEY=value lines from a .env file into os.environ (no extra package needed).

Values already set in the environment win, so a key set in the terminal overrides .env.
Tests set PQ_SKIP_DOTENV=1 so a real key in .env never leaks into them.
"""
import os
from pathlib import Path

DOTENV = Path(__file__).resolve().parent.parent / ".env"


def load_dotenv(path=DOTENV):
    if os.getenv("PQ_SKIP_DOTENV") or not Path(path).is_file():
        return
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value
