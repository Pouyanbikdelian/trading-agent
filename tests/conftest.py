"""Shared test settings.

Tests run on the classic desk unless they ask for the other one. The live
default is the conviction desk (DESK_STYLE, 2027-01-01). The tests written
before it describe the classic desk, which stays one word of configuration away
and so has to keep working. Settings are frozen once read, so this has to be in
the environment before anything imports them.
"""

from __future__ import annotations

import os

os.environ["DESK_STYLE"] = "classic"
