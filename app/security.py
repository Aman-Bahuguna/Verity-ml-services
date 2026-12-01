import hmac
import json
from typing import Any, Optional

from fastapi import Header, HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from app.config import Settings

MAX_INGEST_BYTES = 10 * 1024 * 1024   # 10 MB for markdown ingestion/analysis/question-bank
MAX_CONVERT_BYTES = 21 * 1024 * 1024  # 20 MB upload + multipart framing
MAX_JSON_BYTES = 32 * 1024            # Rule #7: 32 KB cap on standard JSON payloads


def _contains_forbidden_operator_key(obj: Any) -> Optional[str]:
    """Rule #9: Reject '$' or '.' operator keys in incoming JSON objects."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and (k.startswith("$") or "." in k):
                return k
            nested = _contains_forbidden_operator_key(v)
            if nested:
                return nested
    elif isinstance(obj, list):
        for item in obj:
            nested = _contains_forbidden_operator_key(item)
            if nested:
                return nested
    return None


def make_internal_auth_dependency(settings: Settings):
    """Rule #5: Require constant-time verified X-Internal-API-Key on all internal routes."""

    async def verify_internal_api_key(
        x_internal_api_key: Optional[str] = Header(default=None, alias="X-Internal-API-Key"),
    ) -> bool:
        if not x_internal_api_key:
            raise HTTPException(status_code=401, detail="Missing X-Internal-API-Key header.")
        expected = settings.ml_service_api_key.encode("utf-8")
        provided = x_internal_api_key.encode("utf-8")
        if not hmac.compare_digest(provided, expected):
            raise HTTPException(status_code=401, detail="Invalid X-Internal-API-Key.")
        return True

    return verify_internal_api_key


class SecurityGuardMiddleware(BaseHTTPMiddleware):
    """Enforces CORS origin lock (#15), payload size caps (#7), operator-key block (#9), and headers (#17)."""

    def __init__(self, app, settings: Settings):
        super().__init__(app)
        self.settings = settings
        self.allowed_origins = set(settings.backend_origins)

    async def dispatch(self, request: Request, call_next):
        origin = request.headers.get("origin")
        if origin and origin not in self.allowed_origins:
            return JSONResponse(
                status_code=403,
                content={"error": "Origin not permitted by ML Service CORS policy."},
            )

        path = request.url.path
        if path in ("/ingest", "/analyze", "/question-bank"):
            max_bytes = MAX_INGEST_BYTES
        elif path in ("/convert", "/transcribe"):
            max_bytes = MAX_CONVERT_BYTES
        else:
            max_bytes = MAX_JSON_BYTES

        content_length = request.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > max_bytes:
                    return JSONResponse(
                        status_code=413,
                        content={"error": f"Request payload exceeds {max_bytes} bytes limit."},
                    )
            except ValueError:
                return JSONResponse(status_code=400, content={"error": "Malformed Content-Length header."})

        content_type = (request.headers.get("content-type") or "").lower()
        if request.method in ("POST", "PUT", "PATCH") and "application/json" in content_type:
            raw_body = await request.body()
            if len(raw_body) > max_bytes:
                return JSONResponse(
                    status_code=413,
                    content={"error": f"Request payload exceeds {max_bytes} bytes limit."},
                )
            if raw_body:
                try:
                    parsed = json.loads(raw_body)
                except json.JSONDecodeError:
                    return JSONResponse(status_code=400, content={"error": "Invalid JSON body."})
                bad_key = _contains_forbidden_operator_key(parsed)
                if bad_key:
                    return JSONResponse(
                        status_code=400,
                        content={"error": f"Forbidden query operator key '{bad_key}' rejected."},
                    )

        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        return response
