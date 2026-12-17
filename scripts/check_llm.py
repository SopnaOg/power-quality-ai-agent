"""Check the LLM setup from .env: which provider, which model, and one real tool call.

Usage:  python scripts/check_llm.py
Prints the provider, model and the tools the agent called. Never prints the key.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pq.agent import answer_question, model_name, provider  # noqa: E402
from pq.env import load_dotenv  # noqa: E402
from pq.model import load_or_train  # noqa: E402
from pq.signals import make_signal  # noqa: E402
from pq.tools import ToolBox  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    load_dotenv()
    which = provider()
    if which is None:
        print("No key found: set GROQ_API_KEY or ANTHROPIC_API_KEY in .env. The app will answer offline.")
        return 1
    print(f"Provider: {which}   Model: {model_name(which)}")
    bundle, _ = load_or_train()
    out = answer_question("What happened to this voltage?", ToolBox(make_signal("Sag", severity=0.5), bundle))
    print(f"Mode: {out['mode']}   {out['notice']}")
    print("Tools called:", ", ".join(t["tool"] for t in out["trace"]) or "none")
    print("Grounding check:", "passed" if out["grounding"]["ok"] else f"warnings {out['grounding']}")
    print("\n" + out["answer"])
    return 0 if out["mode"] == "llm" else 1


if __name__ == "__main__":
    sys.exit(main())
