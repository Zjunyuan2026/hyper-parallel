# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Strict host-side NPU occupancy check retained from the A3 controller."""
import re
import sys


def require_idle(info: str) -> None:
    """Reject busy or unrecognized process tables regardless of physical chip count."""
    header = re.search(r"(?im)^.*\bprocess\s+id\b.*$", info)
    if header is None:
        raise RuntimeError("NPU process table unrecognized")
    section = info[header.end():]
    if (not re.search(r"no\s+running\s+process(?:es)?\s+found", section, re.IGNORECASE)
            or re.search(r"(?m)^\|\s*\d", section)):
        raise RuntimeError("NPUs busy or idle state unconfirmed")


if __name__ == "__main__":
    require_idle(sys.stdin.read())
