"""Sign in to Gmail once and save a token. Run it on your own computer.

uv run python -m scripts.gmail_login

Put credentials.json (the desktop OAuth client from Google Cloud) in the project folder first.
Both credentials.json and token.json are git-ignored. In testing mode the token expires
after about 7 days, and you run this again.
"""

from pathlib import Path

from backend.app.tools.gmail_real import build_service

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    build_service(ROOT / "credentials.json", ROOT / "token.json")
    print("Signed in. Token saved to token.json (git-ignored).")
