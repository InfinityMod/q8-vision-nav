import threading

import pytest

from hasakee_driver import HasakeeDrone


def test_a_missing_ffmpeg_is_reported_before_anything_is_sent(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    drone = HasakeeDrone()
    monkeypatch.setattr(drone, "_connect_rtsp", lambda: pytest.fail("connected to the drone"))
    with pytest.raises(RuntimeError, match="ffmpeg"):
        drone.start()


def test_an_ffmpeg_that_ends_is_reported_and_not_waited_for(monkeypatch: pytest.MonkeyPatch, tmp_path, capsys) -> None:
    (tmp_path / "ffmpeg").write_text("#!/bin/sh\nexit 3\n")
    (tmp_path / "ffmpeg").chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    drone = HasakeeDrone()
    drone.running = True
    decoder = threading.Thread(target=drone._ffmpeg_decode_loop, daemon=True)
    decoder.start()
    decoder.join(timeout=5)
    drone.running = False
    assert not decoder.is_alive() and "exit code 3" in capsys.readouterr().out
