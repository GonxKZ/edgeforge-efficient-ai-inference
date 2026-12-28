"""Compress, export, run and measure small AI models on limited hardware."""

import os

# Several engines tell their authors what they run, and they read these switches while they load. This module goes
# before any of them, so everything is quiet unless the person had already said something else.
for _switch in ("ORT_DISABLE_TELEMETRY", "OPENVINO_TELEMETRY_OPTOUT", "HF_HUB_DISABLE_TELEMETRY", "DO_NOT_TRACK"):
    os.environ.setdefault(_switch, "1")
