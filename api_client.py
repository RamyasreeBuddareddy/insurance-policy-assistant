"""Lightweight HTTP client used by the Streamlit UI to call the FastAPI backend."""
import os

import httpx

DEFAULT_API_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8002").rstrip("/")


class BackendError(RuntimeError):
    """Friendly error raised when the FastAPI backend is unreachable or returns an error."""


def _handle_response(resp: httpx.Response):
    if resp.is_success:
        return resp.json()
    try:
        detail = resp.json().get("detail")
    except Exception:  # noqa: BLE001
        detail = resp.text
    raise BackendError(detail or f"Backend error (HTTP {resp.status_code})")


def _request(method: str, path: str, base_url: str = DEFAULT_API_URL, timeout: float = 120.0, **kwargs):
    url = f"{base_url.rstrip('/')}{path}"
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.request(method, url, **kwargs)
    except httpx.ConnectError as exc:
        raise BackendError(
            f"Cannot connect to the FastAPI backend at {base_url}. "
            "Start it with: uvicorn api:app --reload --host 127.0.0.1 --port 8002"
        ) from exc
    except httpx.HTTPError as exc:
        raise BackendError(f"Request to backend failed: {exc}") from exc
    return _handle_response(resp)


def health(base_url: str = DEFAULT_API_URL) -> dict:
    return _request("GET", "/health", base_url=base_url, timeout=15.0)


def list_policies(base_url: str = DEFAULT_API_URL) -> list[dict]:
    return _request("GET", "/policies", base_url=base_url, timeout=15.0)


def upload_policy(filename: str, data: bytes, policy_name: str = "", base_url: str = DEFAULT_API_URL) -> dict:
    files = {"file": (filename, data, "application/pdf")}
    form = {"policy_name": policy_name} if policy_name.strip() else {}
    return _request("POST", "/policies/upload", base_url=base_url, timeout=300.0, files=files, data=form)


def delete_policy(policy_id: str, base_url: str = DEFAULT_API_URL) -> dict:
    return _request("DELETE", f"/policies/{policy_id}", base_url=base_url, timeout=15.0)


def ask_policy(
    policy_id: str,
    question: str,
    mode: str | None = None,
    history: list[dict] | None = None,
    base_url: str = DEFAULT_API_URL,
) -> dict:
    payload = {
        "policy_id": policy_id,
        "question": question,
        "mode": mode,
        "history": history or [],
    }
    return _request("POST", "/ask", base_url=base_url, timeout=120.0, json=payload)


def compare_policies(
    policy_a_id: str,
    policy_b_id: str,
    topic: str,
    mode: str | None = None,
    base_url: str = DEFAULT_API_URL,
) -> dict:
    payload = {
        "policy_a_id": policy_a_id,
        "policy_b_id": policy_b_id,
        "topic": topic,
        "mode": mode,
    }
    return _request("POST", "/compare", base_url=base_url, timeout=180.0, json=payload)
