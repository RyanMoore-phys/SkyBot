"""One-way adapter for an existing collector's numeric snapshot; no raw logs."""
import argparse
import json
from pathlib import Path
import ssl
import time
import urllib.request

from .contracts import canonical
from .observation import envelope


def snapshot(path):
    path = Path(path)
    if path.stat().st_size > 16384:
        raise ValueError("snapshot too large")
    result = envelope(json.loads(path.read_text()))
    result["metrics"]["heartbeat_age_seconds"] = max(
        result["metrics"].get("heartbeat_age_seconds", 0), max(0, time.time() - path.stat().st_mtime))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot")
    ap.add_argument("--url", required=True)
    ap.add_argument("--token-file", required=True)
    ap.add_argument("--ca-file")
    args = ap.parse_args()
    if not args.url.startswith("https://"):
        raise ValueError("private HTTPS endpoint required")
    token = Path(args.token_file).read_text().strip()
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **kw):
            return None
    opener = urllib.request.build_opener(NoRedirect(), urllib.request.HTTPSHandler(
        context=ssl.create_default_context(cafile=args.ca_file)))
    req = urllib.request.Request(args.url.rstrip("/") + "/telemetry", method="POST",
                                 data=canonical(snapshot(args.snapshot)).encode(),
                                 headers={"Authorization": "Bearer " + token,
                                          "Content-Type": "application/json"})
    with opener.open(req, timeout=5) as result:
        if result.status != 200:
            raise ValueError("telemetry rejected")


if __name__ == "__main__":
    main()
