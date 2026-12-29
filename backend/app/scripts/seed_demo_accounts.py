"""Idempotently create or refresh development Supabase Auth demo accounts.

Set ``MIT_DEMO_PASSWORD`` in a local-only environment file. Never commit the
password or point this command at a production environment.

Run from repository root::

    python -m backend.app.scripts.seed_demo_accounts
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

from ..core.config import config
from ..services.auth_service import AuthConfigurationError, AuthServiceError, Role, seed_demo_user

DEMO_ACCOUNTS: tuple[tuple[str, Role], ...] = (
    ("patient.demo@example.test", "patient"),
    ("clinician.demo@example.test", "clinician"),
)


def main() -> int:
    if config.app_environment.strip().casefold() in {"prod", "production"}:
        print("Demo account seeding is disabled in production.", file=sys.stderr)
        return 2
    password = os.environ.get("MIT_DEMO_PASSWORD", "")
    if len(password) < 12 or len(password) > 128:
        print("Set local MIT_DEMO_PASSWORD to a 12–128 character disposable password.", file=sys.stderr)
        return 2

    try:
        for email, role in DEMO_ACCOUNTS:
            profile = seed_demo_user(email, password, role)
            print(f"Seeded {role} demo account: {profile.email} ({profile.user_id})")
    except (AuthConfigurationError, AuthServiceError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
