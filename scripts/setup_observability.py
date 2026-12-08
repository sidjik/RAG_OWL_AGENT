"""Generate local Langfuse credentials in .env without displaying them."""

import secrets
from pathlib import Path

from dotenv import dotenv_values, set_key, unset_key


def project_key(prefix: str) -> str:
    return f"{prefix}-lf-{secrets.token_hex(32)}"


def main():
    path = Path(__file__).resolve().parents[1] / ".env"
    if not path.exists():
        raise SystemExit("Create .env from .env.example and configure the model credentials first.")
    current = dotenv_values(path)
    defaults = {
        "LANGFUSE_PUBLIC_KEY": project_key("pk"),
        "LANGFUSE_SECRET_KEY": project_key("sk"),
        "LANGFUSE_DB_PASSWORD": secrets.token_hex(24),
        "LANGFUSE_REDIS_PASSWORD": secrets.token_hex(24),
        "LANGFUSE_STORAGE_PASSWORD": secrets.token_hex(24),
        "LANGFUSE_AUTH_SECRET": secrets.token_hex(32),
        "LANGFUSE_SALT": secrets.token_hex(32),
        "LANGFUSE_ENCRYPTION_KEY": secrets.token_hex(32),
        "LANGFUSE_ADMIN_EMAIL": "owl@example.org",
        "LANGFUSE_ADMIN_PASSWORD": secrets.token_urlsafe(24),
        "LANGFUSE_CAPTURE_CONTENT": "false",
        "LANGFUSE_BASE_URL": "http://localhost:3001",
    }
    for name, value in defaults.items():
        if not current.get(name):
            set_key(path, name, value)
    set_key(path, "LANGFUSE_TRACING_ENABLED", "true")
    # Migrate the previous two-file setup without changing custom Compose overrides.
    if current.get("COMPOSE_FILE") == "compose.yaml:compose.observability.yaml":
        unset_key(path, "COMPOSE_FILE")
    path.chmod(0o600)
    print("Langfuse configured in local .env; existing credentials were preserved.")
    print("Run docker compose up -d --build, then open http://localhost:3001.")
    print("Login: LANGFUSE_ADMIN_EMAIL / LANGFUSE_ADMIN_PASSWORD from .env.")
    print("Optional: set LANGFUSE_CAPTURE_CONTENT=true to record prompts and answers.")


if __name__ == "__main__":
    main()
