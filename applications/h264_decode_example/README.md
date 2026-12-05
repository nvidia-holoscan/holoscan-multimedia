# Multimedia pipeline

Decodes an H.264 or HEVC Annex-B elementary stream on NVDEC and reports the geometry of each
frame. It exists to exercise [`VideoDecoderOp`](../../operators/video_decoder_op/README.md) end
to end — a stream goes in, device-resident frames come out — rather than to be a useful tool.

## Graph

```text
ElementaryStreamSourceOp ──packets──▶ VideoDecoderOp ──frame──▶ FrameReportSinkOp
```

- **`ElementaryStreamSourceOp`** splits a file on Annex-B start codes and emits one access unit per
  packet, then a zero-length packet to flush frames the decoder is still holding for reordering.
- **`VideoDecoderOp`** decodes on NVDEC and emits `holoscan::schema::ImageT` with `plane_layouts`,
  so NV12 and P010 stay multi-planar and nothing is converted to RGB.
- **`FrameReportSinkOp`** prints the first frame's geometry and counts the rest.

Both helper operators live in this application rather than in `operators/`, because they are
demonstration scaffolding and not part of the module's redistributable surface.

## Running it

```bash
./holoscan_multimedia build h264_decode_example --language cpp
./build/applications/h264_decode_example/cpp/h264_decode_example \
    operators/video_decoder_op/tests/data/test_640x480.h264
```

Output looks like this:

```text
first frame: 640x480 NV12 color_space=UNSPECIFIED planes=2
  plane 0: offset=0 row_stride=768 size=368640
  plane 1: offset=491520 row_stride=768 size=184320
decoded 60 frames
```

The first block is printed once, from the first frame to arrive, and reports what the decoder
resolved from the stream's sequence header rather than anything the application configured. Note
`row_stride=768` against a 640-pixel width: the module aligns every row to 256 bytes, which is why
the plane layout has to travel with the frame rather than being recomputed from the dimensions.
The final count is printed at shutdown. The source counts the pictures in the stream and tells the
application how many to expect just before it sends end of stream; the application stops the run
only once the sink has received that many frames, so a slow consumer never loses the tail of the
stream.

Options: `--device N` selects the CUDA device, `--frames N` stops after N frames, and
`--sink-delay-ms N` makes the sink spend N milliseconds per frame, which stands in for a slow
consumer.

## Input format

The input must be an **Annex-B elementary stream**, not a container. Convert one with:

```bash
ffmpeg -i input.mp4 -c:v copy -bsf:v h264_mp4toannexb -f h264 out.h264
```

`ffmpeg` is a convenience for preparing input and is not a dependency of this module — nothing
here links or ships it.
