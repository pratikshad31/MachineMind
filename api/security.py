
import secrets

from fastapi import HTTPException, Request, Security
from fastapi.security import APIKeyHeader

_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(
    request: Request,
    key: str | None = Security(_header),
) -> None:
    expected = request.app.state.settings.api_key.get_secret_value()

    if not key or not secrets.compare_digest(
        key.encode(), expected.encode()
    ):
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid API key.",
            headers={"WWW-Authenticate": "ApiKey"},
        )
