"""Lightweight automated smoke test for Ashu Studio AI (syntax, assets, API & endpoints)."""

from __future__ import annotations

import pathlib
import py_compile
import sys

import httpx

BASE_DIR = pathlib.Path(__file__).resolve().parent.parent
API = "http://127.0.0.1:8000"


def check_syntax() -> None:
    for pyf in [BASE_DIR / "app.py", *sorted((BASE_DIR / "engine").glob("*.py"))]:
        py_compile.compile(str(pyf), doraise=True)
    print("OK  syntax: all Python modules compiled cleanly")


def check_assets() -> None:
    models = sorted(f.name for f in (BASE_DIR / "models").glob("*.onnx"))
    music = sorted(f.name for f in (BASE_DIR / "storage/music").glob("*.mp3"))
    sfx = sorted(f.name for f in (BASE_DIR / "storage/sfx").glob("*.wav"))
    fonts = sorted(f.name for f in (BASE_DIR / "storage/fonts").glob("*.ttf"))
    assert len(models) >= 7, f"Expected >=7 ONNX models, got {models}"
    assert len(music) >= 10, f"Expected >=10 viral Phonk tracks, got {len(music)}"
    assert len(sfx) >= 7, f"Expected >=7 SFX WAVs, got {sfx}"
    assert len(fonts) >= 3, f"Expected >=3 display fonts, got {fonts}"
    print(f"OK  assets: {len(models)} ONNX | {len(music)} Phonk | {len(sfx)} SFX | {len(fonts)} fonts")


def check_api() -> None:
    r_home = httpx.get(f"{API}/", timeout=5)
    assert r_home.status_code == 200 and "langSeg" in r_home.text and "btnCancelJob" in r_home.text
    r_ai = httpx.get(f"{API}/api/ai-status", timeout=10)
    assert r_ai.status_code == 200
    ai = r_ai.json()
    assert ai.get("tech_versions", {}).get("fastapi")
    assert ai.get("anime_head_ready") is True and ai.get("vad_ready") is True and ai.get("vocal_iso_ready") is True
    r_ren = httpx.get(f"{API}/api/renders", timeout=5)
    assert r_ren.status_code == 200
    r_cancel = httpx.post(f"{API}/api/render/nonexistent_test/cancel", timeout=5)
    assert r_cancel.status_code == 200
    r_social = httpx.get(f"{API}/api/social/status", timeout=5)
    assert r_social.status_code == 200
    social = r_social.json()
    assert "youtube_connected" in social and "instagram_configured" in social, f"Unexpected social status: {social}"
    print(
        f"OK  api: HOME=200 | ONNX={len(ai['models'])} | vocal_iso={ai['vocal_iso_ready']} | "
        f"auto_editor={ai['auto_editor_ready']} | music={ai['music_tracks']} | "
        f"whisper={ai['whisper_model']} | renders={len(r_ren.json()['renders'])} | "
        f"yt_connected={social['youtube_connected']} | ig_configured={social['instagram_configured']}"
    )


if __name__ == "__main__":
    check_syntax()
    check_assets()
    if "--api" in sys.argv:
        check_api()
    print("ALL CHECKS PASSED")
