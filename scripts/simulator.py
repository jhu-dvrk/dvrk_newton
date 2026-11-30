#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Johns Hopkins University
"""Start the dVRK NVIDIA Newton simulator node."""

import sys
from dvrk_newton.node import main

if __name__ == "__main__":
    sys.exit(main())
