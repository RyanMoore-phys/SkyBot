"""One bounded observation cycle; intended for a suspended-by-default CronJob."""
import json
import os
from pathlib import Path
import ssl
import urllib.request

from .contracts import canonical


def main():
    token = Path(os.environ["SKYBOT_OBSERVER_TOKEN_FILE"]).read_text().strip()
    context = ssl.create_default_context(cafile=os.environ.get("SKYBOT_CA_FILE"))
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **kw):
            return None
    opener = urllib.request.build_opener(NoRedirect(), urllib.request.HTTPSHandler(context=context))
    def call(url, data=None):
        if not url.startswith("https://"):
            raise ValueError("private TLS endpoint required")
        req = urllib.request.Request(url, data=canonical(data).encode() if data is not None else None,
                                     headers={"Authorization": "Bearer " + token,
                                              "Content-Type": "application/json"})
        with opener.open(req, timeout=45) as result:
            raw = result.read(16385)
            if len(raw) > 16384:
                raise ValueError("response too large")
            return json.loads(raw)
    data = call(os.environ["SKYBOT_CONTROL_URL"].rstrip("/") + "/telemetry")
    if data.get("state") in ("running", "failed"):
        report = call(os.environ["SKYBOT_GATEWAY_URL"].rstrip("/") + "/observe", data)
        print(canonical(report))
    else:
        print('{"skipped":true,"reason":"no_active_training"}')


if __name__ == "__main__":
    main()
