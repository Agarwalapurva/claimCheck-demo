"""Print the Groq models your API key can use right now.

Usage:  python scripts/list_models.py
Copy one of the printed ids into GROQ_MODEL in .env.
"""
import os
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
resp = httpx.get("https://api.groq.com/openai/v1/models",
                 headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"}, timeout=30)
resp.raise_for_status()
for m in sorted(resp.json()["data"], key=lambda m: m["id"]):
    print(f"{m['id']:45s} owner={m.get('owned_by', '')}")
