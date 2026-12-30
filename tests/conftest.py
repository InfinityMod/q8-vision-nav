"""Without the downloaded XFeat, the tests that need it are skipped."""

import pytest

from localization.room_map import _XFEAT, RoomMap

if not _XFEAT.is_dir():
    RoomMap._describe = lambda *_: pytest.skip("localization/install_room_map.sh has not been run")
