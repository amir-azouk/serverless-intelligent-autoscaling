"""Send each metrics row to the autoscaling controller.

Only runs if CONTROLLER_URL is set, e.g. http://127.0.0.1:8001
Uses a short timeout and never raises, so the backend keeps working
even if the controller is down.
"""

import json
import logging
import os
import urllib.request

logger = logging.getLogger(__name__)

TIMEOUT_SECONDS = 1.0


def controller_metrics_url():
    """Return CONTROLLER_URL/metrics, or None if CONTROLLER_URL is not set."""
    base_url = os.environ.get("CONTROLLER_URL", "").strip()
    if not base_url:
        return None
    return base_url.rstrip("/") + "/metrics"


def forward_metrics(metrics_records):
    """POST each row to the controller. Returns how many were accepted."""
    url = controller_metrics_url()
    if url is None:
        return 0

    sent = 0
    for record in metrics_records:
        request = urllib.request.Request(
            url,
            data=json.dumps(record, default=str).encode(),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS):
                sent += 1
        except Exception as error:
            logger.warning("Could not send metrics to controller: %s", error)
    return sent
