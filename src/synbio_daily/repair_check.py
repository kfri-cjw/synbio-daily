"""Decide whether a saved digest still needs Gemini work (standard library only).

The workflow's check step runs this file with the runner's system Python, before
dependencies are installed:

    python3 src/synbio_daily/repair_check.py data/digests/2026-12-16.json

Exit code 0 means a later run should retry Gemini (``--repair``); 1 means the
digest is complete, or Gemini was skipped on purpose.
"""

from __future__ import annotations

import json
import re
import sys

# Placeholder bullet that versions before `overview_fallback` wrote when the overview call failed.
_LEGACY_FALLBACK_BULLET = re.compile(r"^오늘 .+ 모델로 총 \d+건의 합성생물학 논문 및 뉴스를 요약했습니다\.$")


def overview_is_fallback(digest: dict) -> bool:
    """True when executive_summary/top_picks were not written by Gemini."""
    model = str(digest.get("model_used") or "")
    if digest.get("overview_fallback") or model.startswith("fallback ("):
        return True
    bullets = digest.get("executive_summary") or []
    return bool(bullets) and bool(_LEGACY_FALLBACK_BULLET.match(str(bullets[0]).strip()))


def pending_items(digest: dict) -> list[dict]:
    """Items that still show the original title/abstract instead of a Gemini summary."""
    items = [*(digest.get("papers") or []), *(digest.get("news") or [])]
    return [it for it in items if not it.get("summarized_by_llm")]


def needs_repair(digest: dict) -> bool:
    """True when a later run should retry Gemini for this digest."""
    if str(digest.get("model_used") or "").startswith("fallback (no-llm)"):
        return False  # Gemini was skipped on purpose (--no-llm or no API key)
    return bool(pending_items(digest)) or overview_is_fallback(digest)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: repair_check.py DIGEST_JSON", file=sys.stderr)
        return 2
    with open(argv[1], encoding="utf-8") as fh:
        digest = json.load(fh)
    total = len(digest.get("papers") or []) + len(digest.get("news") or [])
    print(
        f"{digest.get('date')}: {len(pending_items(digest))}/{total} items without a Gemini summary; "
        f"overview fallback={overview_is_fallback(digest)}"
    )
    return 0 if needs_repair(digest) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
