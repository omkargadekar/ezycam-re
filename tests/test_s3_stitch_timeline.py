"""Tests for lossless stitch timeline mapping and UTC/IST alignment."""

from __future__ import annotations

from pathlib import Path

import av
from PIL import Image

from scripts.s3_hour_recorder import (
    map_wall_time_to_video_offset,
    stitch_mp4_clips_lossless,
)


def _write_test_clip(path: Path, frames: int = 10, fps: int = 10) -> None:
    cont = av.open(str(path), mode="w", format="mp4")
    st = cont.add_stream("libx264", rate=fps)
    st.width = 160
    st.height = 90
    st.pix_fmt = "yuv420p"
    st.options = {"g": str(frames), "preset": "ultrafast", "tune": "zerolatency"}
    for i in range(frames):
        img = Image.new("RGB", (160, 90), (20 * i % 255, 80, 140))
        fr = av.VideoFrame.from_image(img).reformat(width=160, height=90, format="yuv420p")
        fr.pts = i
        for pkt in st.encode(fr):
            cont.mux(pkt)
    for pkt in st.encode(None):
        cont.mux(pkt)
    cont.close()


def test_stitch_records_exact_timeline_skips_and_ist_offsets(tmp_path: Path) -> None:
    c1 = tmp_path / "clip1.mp4"
    c2_bad = tmp_path / "clip2_corrupt.mp4"
    c3 = tmp_path / "clip3.mp4"
    _write_test_clip(c1, frames=10, fps=10)
    c2_bad.write_bytes(b"not-a-valid-mp4")
    _write_test_clip(c3, frames=10, fps=10)

    records = [
        {
            "media_start_utc": "2026-12-21T12:00:00+00:00",
            "media_end_utc": "2026-12-21T12:00:01+00:00",
        },
        {
            "media_start_utc": "2026-12-21T12:00:07+00:00",
            "media_end_utc": "2026-12-21T12:00:08+00:00",
        },
        {
            "media_start_utc": "2026-12-21T12:00:14+00:00",
            "media_end_utc": "2026-12-21T12:00:15+00:00",
        },
    ]

    out = tmp_path / "stitched.mp4"
    info = stitch_mp4_clips_lossless([c1, c2_bad, c3], out, clip_records=records)

    assert info["clips_input"] == 3
    assert info["clips_used"] == 2
    assert info["skipped_count"] == 1
    assert len(info["skipped_clips"]) == 1
    assert info["skipped_clips"][0]["clip_file"] == "clip2_corrupt.mp4"

    tl = info["timeline"]
    assert len(tl) == 3

    assert tl[0]["included"] is True
    assert tl[0]["stitched_start_s"] == 0.0
    assert tl[0]["wall_start_ist"] == "2026-12-21T17:30:00+05:30"

    assert tl[1]["included"] is False
    assert tl[1]["stitched_start_s"] is None
    assert tl[1]["gap_before_s"] == 6.0
    assert "unreadable" in (tl[1]["skip_reason"] or "")

    assert tl[2]["included"] is True
    assert tl[2]["stitched_start_s"] == tl[0]["stitched_end_s"]
    assert tl[2]["gap_before_s"] == 6.0
    assert tl[2]["wall_start_ist"] == "2026-12-21T17:30:14+05:30"

    # Bill timestamp inside skipped clip2 is explicitly flagged as skipped.
    m_skipped = map_wall_time_to_video_offset(tl, "2026-12-21T17:30:07.500+05:30")
    assert m_skipped is not None
    assert m_skipped["exact"] is False
    assert m_skipped["skipped"] is True

    # Bill timestamp inside clip3 (passed in IST) maps accurately past clip1's end.
    m_clip3 = map_wall_time_to_video_offset(tl, "2026-12-21T17:30:14.500+05:30")
    assert m_clip3 is not None
    assert m_clip3["exact"] is True
    assert m_clip3["clip_index"] == 3
    assert tl[2]["stitched_start_s"] < m_clip3["offset_s"] < tl[2]["stitched_end_s"]
