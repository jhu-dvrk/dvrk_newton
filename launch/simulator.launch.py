# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Johns Hopkins University
"""Start the newton simulator profile."""

from dvrk_simulator_base.launch import simulator_launch


def generate_launch_description():
    return simulator_launch("dvrk_newton")
