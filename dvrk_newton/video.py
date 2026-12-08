# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Johns Hopkins University
"""Low-latency GStreamer Unix-FD video output backed by Linux memfd buffers."""

from __future__ import annotations

from typing import Any

from .errors import NewtonBackendError
from dvrk_simulator_base.video import UnixFdVideoSink as _BaseUnixFdVideoSink


class UnixFdVideoSink(_BaseUnixFdVideoSink):
    """Newton specialization of the shared Unix-FD GStreamer video sink."""

    def __init__(self, options: Any) -> None:
        super().__init__(
            options,
            pipeline_name="dvrk-newton-camera",
            memfd_name="dvrk-newton-camera",
            error_cls=NewtonBackendError,
        )
