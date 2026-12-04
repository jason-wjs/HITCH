"""Single synthetic observation for the simulator-free MCP image probe."""

import re
import secrets

from PIL import Image


class Probe:
    def __init__(self, record):
        self.color = secrets.choice(("red", "blue", "yellow", "green"))
        self.path = record / "images/probe.png"
        self.path.parent.mkdir(exist_ok=True)
        Image.new("RGB", (320, 200), self.color).save(self.path)
        self.observed = self.verified = self.finished = False

    def dispatch(self, payload):
        if self.finished:
            raise ValueError("This probe episode has already finished.")
        op = payload.get("op")
        if op == "observe":
            self.observed = True
            return {"observation_id": "obs-1", "text": "Probe head view.", "images": [str(self.path)]}
        if op == "finish":
            args = payload["args"]
            self.finished = True
            summary = str(args.get("summary", "")).lower()
            negated = bool(re.search(r"\b(?:not|no|neither|nor|non)\b", summary))
            self.verified = (
                self.observed
                and args.get("success") is True
                and not negated
                and re.findall(r"\b(?:red|blue|yellow|green)\b", summary) == [self.color]
            )
            return {"observation_id": "obs-1", "text": "Finished."}
        raise ValueError("The probe supports observe and finish.")
