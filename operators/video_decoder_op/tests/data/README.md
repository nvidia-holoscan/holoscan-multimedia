# Test data

## `test_640x480.h264`

A 2-second, 640x480, 30 fps H.264 Annex-B elementary stream used by the `codec`-labelled
backend tests.

**Provenance.** Generated entirely from synthetic input — FFmpeg's built-in `testsrc2` pattern
generator — and encoded with NVIDIA's own NVENC encoder. It contains no third-party media, no
captured footage, and no content from any external source. Regenerate it with:

```bash
ffmpeg -f lavfi -i "testsrc2=size=640x480:rate=30:duration=2" \
       -c:v h264_nvenc -profile:v baseline -pix_fmt yuv420p \
       -g 30 -b:v 120k -maxrate 120k -bufsize 240k \
       -f h264 test_640x480.h264
```

The tests assert only frame geometry, plane layout, device residency and that frames differ from
one another, so an exact byte match after regeneration is not required.

**Why it is tracked rather than fetched.** It is ~50 KB. A decode test that depends on a network
fetch fails for reasons that have nothing to do with the decoder.

## `test_320x240_bframes.h264`

A 1-second, 320x240, 30 fps H.264 Annex-B elementary stream with B-frames (21 B, 8 P, 1 I), so
the decoder holds frames back for reordering and one packet can complete several frames at once.
It guards the output burst bound: a decoder that publishes only one frame per activation fails on
this stream where `test_640x480.h264`, which has no reordering, passes.

**Provenance.** Same as above: FFmpeg's synthetic `testsrc2` pattern encoded with NVIDIA's NVENC
encoder, no third-party media. Regenerate it with:

```bash
ffmpeg -f lavfi -i "testsrc2=size=320x240:rate=30" -frames:v 30 \
       -c:v h264_nvenc -profile:v main -pix_fmt yuv420p -bf 3 -b_ref_mode middle \
       -g 30 -b:v 120k -maxrate 120k -bufsize 240k \
       -f h264 test_320x240_bframes.h264
```

It is ~20 KB. The example application's test decodes it and requires all 30 frames.

## `test_320x240_main10.h265`

A 1-second, 320x240, 30 fps HEVC Main 10 Annex-B elementary stream (30 pictures, no B-frames), so
the decoder produces 10-bit P010 surfaces. It carries no colour description, so frames decoded
from it report an unspecified colour space. It is used by the operator-level `codec` tests.

**Provenance.** Same as above: FFmpeg's synthetic `testsrc2` pattern encoded with NVIDIA's NVENC
encoder, no third-party media. Regenerate it with:

```bash
ffmpeg -f lavfi -i "testsrc2=size=320x240:rate=30" -frames:v 30 \
       -c:v hevc_nvenc -profile:v main10 -pix_fmt p010le \
       -g 30 -bf 0 -b:v 200k -maxrate 200k -bufsize 400k \
       -f hevc test_320x240_main10.h265
```

It is ~30 KB. The tests assert frame geometry, the P010 plane layout and the pixels the backend
decodes from it, so an exact byte match after regeneration is not required.
