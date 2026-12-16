"""The real Gmail draft store, for use on your own computer.

It builds a MIME message and calls `users.drafts.create`. That is the only Gmail call in the
project. Nothing here, or anywhere else in the code, calls a send method, and a test fails if
one is added.

Scope note: Google has no "drafts only" scope. `gmail.compose` is the narrowest one that can
create drafts, and it would also allow sending. The guarantee comes from this code having no
send call, not from the permission. That is why the test exists.
"""

import base64
from email.message import EmailMessage
from pathlib import Path

from backend.app.schemas.application import Draft

SCOPES = ["https://www.googleapis.com/auth/gmail.compose"]


def to_raw_message(draft: Draft) -> str:
    message = EmailMessage()
    message["To"] = draft.to or ""
    message["Subject"] = draft.subject
    message.set_content(draft.body)

    return base64.urlsafe_b64encode(message.as_bytes()).decode("ascii")


class GmailDrafts:
    """Saves drafts to the signed-in user's Gmail. `service` is a Gmail API client."""

    def __init__(self, service) -> None:
        self.service = service

    def create(self, draft: Draft) -> str:
        body = {"message": {"raw": to_raw_message(draft)}}
        created = self.service.users().drafts().create(userId="me", body=body).execute()

        return created["id"]


def build_service(credentials_path: Path, token_path: Path):
    """Sign in once in the browser, keep the token in token_path (git-ignored), return a client."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build

    creds = None

    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(str(credentials_path), SCOPES)
            creds = flow.run_local_server(port=0)

        token_path.write_text(creds.to_json(), encoding="utf-8")

    return build("gmail", "v1", credentials=creds)
