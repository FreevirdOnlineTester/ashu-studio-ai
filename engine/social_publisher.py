"""Official YouTube Data API v3 & Instagram Graph API Publisher (100% Local Credentials).

Works cleanly in TWO modes:
  - Day 1 (No API keys needed): Generates platform-optimized copy packs for YouTube Shorts
    and Instagram Reels (removes '#shorts', adds Reel hashtags) for 1-click Copy + Open.
  - Connected (Official APIs):
      * YouTube: Uploads MP4 as a PRIVATE draft via Google OAuth (storage/secrets/youtube_client_secret.json).
      * Instagram: Publishes Reels via Meta Graph API (requires Business/Creator account + public video URL).
All secrets stay strictly inside gitignored `storage/secrets/`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import httpx

SECRETS_DIR = Path(__file__).resolve().parent.parent / "storage" / "secrets"
SECRETS_DIR.mkdir(parents=True, exist_ok=True)

YT_CLIENT_SECRET = SECRETS_DIR / "youtube_client_secret.json"
YT_TOKEN_FILE = SECRETS_DIR / "youtube_token.json"
SOCIAL_CONFIG_FILE = SECRETS_DIR / "social_config.json"

YT_SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_json(path: Path, data: dict[str, Any]) -> None:
    SECRETS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def get_social_status() -> dict[str, Any]:
    cfg = _read_json(SOCIAL_CONFIG_FILE)
    yt_libs_ok = False
    try:
        import googleapiclient  # noqa: F401
        import google_auth_oauthlib  # noqa: F401
        yt_libs_ok = True
    except Exception:
        yt_libs_ok = False

    ig_user_id = str(cfg.get("ig_user_id") or "").strip()
    ig_token = str(cfg.get("ig_access_token") or "").strip()
    ig_public_base = str(cfg.get("ig_public_base_url") or "").strip()
    return {
        "youtube_libs_installed": yt_libs_ok,
        "youtube_secret_present": YT_CLIENT_SECRET.exists(),
        "youtube_connected": YT_TOKEN_FILE.exists(),
        "youtube_secret_path": str(YT_CLIENT_SECRET),
        "instagram_configured": bool(ig_user_id and ig_token),
        "instagram_public_url_set": bool(ig_public_base),
        "ig_user_id": ig_user_id,
        "ig_public_base_url": ig_public_base,
    }


def save_youtube_client_secret(raw_bytes: bytes) -> dict[str, Any]:
    """Validate and save Google OAuth Desktop client_secret JSON uploaded from the UI."""
    try:
        parsed = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError("Invalid JSON file. Download the OAuth Desktop JSON from Google Cloud Console.") from exc
    if not isinstance(parsed, dict) or not (parsed.get("installed") or parsed.get("web")):
        raise ValueError("Not a Google OAuth client_secret JSON (missing 'installed' or 'web' section).")
    entry = parsed.get("installed") or parsed.get("web") or {}
    if not isinstance(entry, dict) or not entry.get("client_id"):
        raise ValueError("OAuth JSON is missing 'client_id'.")
    SECRETS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = YT_CLIENT_SECRET.with_suffix(".tmp")
    tmp.write_text(json.dumps(parsed, indent=2), encoding="utf-8")
    tmp.replace(YT_CLIENT_SECRET)
    return get_social_status()


def save_instagram_config(ig_user_id: str, ig_access_token: str = "", ig_public_base_url: str = "") -> dict[str, Any]:
    cfg = _read_json(SOCIAL_CONFIG_FILE)
    cfg["ig_user_id"] = (ig_user_id or "").strip()
    if ig_access_token and ig_access_token.strip():
        cfg["ig_access_token"] = ig_access_token.strip()
    cfg["ig_public_base_url"] = (ig_public_base_url or "").strip().rstrip("/")
    _write_json(SOCIAL_CONFIG_FILE, cfg)
    return get_social_status()


def disconnect_social(platform: str) -> dict[str, Any]:
    if platform == "youtube":
        YT_TOKEN_FILE.unlink(missing_ok=True)
    elif platform == "instagram":
        cfg = _read_json(SOCIAL_CONFIG_FILE)
        cfg.pop("ig_user_id", None)
        cfg.pop("ig_access_token", None)
        cfg.pop("ig_public_base_url", None)
        _write_json(SOCIAL_CONFIG_FILE, cfg)
    return get_social_status()


def build_instagram_caption(yt_meta: dict[str, Any], song_label: str = "", category: str = "Anime") -> str:
    """Convert Shorts metadata into a crisp native Instagram Reels caption (swaps #shorts -> #reels!)."""
    title = str((yt_meta or {}).get("title") or f"{category} Edit").strip()
    pin = str((yt_meta or {}).get("pinned_comment") or "").strip()
    raw_hash = str((yt_meta or {}).get("hashtags") or "")
    # Remove YouTube-specific #shorts tag and add top Reels discovery hashtags
    tags = [t for t in raw_hash.split() if t.startswith("#") and t.lower() not in ("#shorts", "#youtubeshorts")]
    slug = re.sub(r"[^a-z0-9]", "", (category or "anime").lower())
    for extra in ("#reels", "#instagramreels", f"#{slug}", "#animeedits", "#phonk", "#viralreels", "#explorepage"):
        if extra.lower() not in {t.lower() for t in tags}:
            tags.append(extra)
    lines = [title]
    if pin:
        lines.extend(["", pin])
    if song_label:
        lines.append(f"Music: {song_label}")
    lines.extend(["", " ".join(tags[:12])])
    return "\n".join(lines)


def connect_youtube_oauth() -> dict[str, Any]:
    """Run local Google OAuth flow using storage/secrets/youtube_client_secret.json."""
    if not YT_CLIENT_SECRET.exists():
        raise RuntimeError(
            "Missing storage/secrets/youtube_client_secret.json. Download OAuth Desktop credentials from Google Cloud Console first."
        )
    try:
        from google_auth_oauthlib.flow import InstalledAppFlow
    except ImportError as exc:
        raise RuntimeError("Install Google API libs first: pip install google-api-python-client google-auth-oauthlib") from exc

    flow = InstalledAppFlow.from_client_secrets_file(str(YT_CLIENT_SECRET), YT_SCOPES)
    creds = flow.run_local_server(port=0, open_browser=True)
    YT_TOKEN_FILE.write_text(creds.to_json(), encoding="utf-8")
    return get_social_status()


def upload_youtube_short(
    video_path: Path,
    title: str,
    description: str,
    tags: list[str] | None = None,
    privacy: str = "private",
    is_gaming: bool = False,
) -> dict[str, Any]:
    """Upload a Short directly to YouTube via official Data API v3 (defaults to PRIVATE draft!)."""
    if not YT_TOKEN_FILE.exists():
        raise RuntimeError("YouTube account not connected yet. Connect YouTube in the Project & Tech tab first.")
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from googleapiclient.discovery import build
        from googleapiclient.http import MediaFileUpload
    except ImportError as exc:
        raise RuntimeError("Install Google API libs first: pip install google-api-python-client google-auth-oauthlib") from exc

    creds = Credentials.from_authorized_user_file(str(YT_TOKEN_FILE), YT_SCOPES)
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
        YT_TOKEN_FILE.write_text(creds.to_json(), encoding="utf-8")

    yt = build("youtube", "v3", credentials=creds)
    safe_title = (title or "Viral Short")[:98]
    if "#shorts" not in safe_title.lower() and "#shorts" not in (description or "").lower():
        description = f"{description}\n\n#shorts".strip()

    body = {
        "snippet": {
            "title": safe_title,
            "description": (description or "")[:4900],
            "tags": [t.strip() for t in (tags or []) if t.strip()][:15],
            "categoryId": "20" if is_gaming else "24",  # 20=Gaming, 24=Entertainment
        },
        "status": {
            "privacyStatus": privacy if privacy in ("private", "unlisted", "public") else "private",
            "selfDeclaredMadeForKids": False,
        },
    }
    media = MediaFileUpload(str(video_path), chunksize=-1, resumable=True, mimetype="video/mp4")
    req = yt.videos().insert(part="snippet,status", body=body, media_body=media)
    resp = None
    while resp is None:
        _, resp = req.next_chunk()
    vid_id = str(resp.get("id") or "")
    return {
        "ok": True,
        "video_id": vid_id,
        "url": f"https://studio.youtube.com/video/{vid_id}/edit" if vid_id else "https://studio.youtube.com/",
        "privacy": body["status"]["privacyStatus"],
    }


def publish_instagram_reel(filename: str, caption: str) -> dict[str, Any]:
    """Publish a Reel via official Meta Instagram Graph API (requires public HTTPS video URL)."""
    cfg = _read_json(SOCIAL_CONFIG_FILE)
    ig_user_id = str(cfg.get("ig_user_id") or "").strip()
    ig_token = str(cfg.get("ig_access_token") or "").strip()
    base_url = str(cfg.get("ig_public_base_url") or "").strip().rstrip("/")
    if not (ig_user_id and ig_token):
        raise RuntimeError("Instagram Business Account not configured yet.")
    if not base_url.startswith("https://"):
        raise RuntimeError(
            "Meta Graph API requires a public HTTPS video URL (e.g. Cloudflare Tunnel / S3). Leave blank to use 1-click Copy Caption & Open Instagram."
        )
    video_url = f"{base_url}/media/renders/{filename}"
    with httpx.Client(timeout=45.0) as client:
        # Step 1: Create REELS media container
        r1 = client.post(
            f"https://graph.facebook.com/v20.0/{ig_user_id}/media",
            data={
                "media_type": "REELS",
                "video_url": video_url,
                "caption": (caption or "")[:2100],
                "access_token": ig_token,
            },
        )
        d1 = r1.json()
        if r1.status_code != 200 or not d1.get("id"):
            raise RuntimeError(f"Instagram container creation failed: {(d1.get('error') or {}).get('message', r1.text[:160])}")
        creation_id = d1["id"]

        # Step 2: Publish container
        r2 = client.post(
            f"https://graph.facebook.com/v20.0/{ig_user_id}/media_publish",
            data={"creation_id": creation_id, "access_token": ig_token},
        )
        d2 = r2.json()
        if r2.status_code != 200 or not d2.get("id"):
            raise RuntimeError(f"Instagram publish failed (video may still be processing): {(d2.get('error') or {}).get('message', r2.text[:160])}")
        return {"ok": True, "media_id": str(d2["id"]), "url": "https://www.instagram.com/"}
