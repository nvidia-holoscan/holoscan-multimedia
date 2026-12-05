# Multimedia transcode pipeline

Decodes an H.264 Annex-B elementary stream on NVDEC, encodes the frames again on NVENC, and writes
the result to a file you can play. It exists to exercise
[`VideoEncoderOp`](../../operators/video_encoder_op/README.md) end to end — device-resident frames
go in, compressed access units come out — rather than to be a useful tool. It is the encode-side
companion of the [decode example](../h264_decode_example/README.md).

## Graph

```text
ElementaryStreamSourceOp ──packets──▶ VideoDecoderOp ──frame──▶ VideoEncoderOp ──packets──▶ PacketFileSinkOp
```

- **`ElementaryStreamSourceOp`** is the decode example's source: it splits a file on Annex-B start
  codes and emits one access unit per packet. This application compiles that file rather than
  keeping a second copy.
- **`VideoDecoderOp`** decodes on NVDEC and declares NV12 or P010
  `holoscan::schema::ImageT` frames in device memory. For this example's eight-bit input, the
  application narrows its output to NV12 before connecting the encoder.
- **`VideoEncoderOp`** encodes those frames on NVENC. There is no adapter between the two: the
  encoder registers the decoder's device allocation with NVENC instead of copying it.
- **`PacketFileSinkOp`** appends each access unit to the output file. It lives in this application
  rather than in `operators/`, because it is demonstration scaffolding and not part of the
  module's redistributable surface.

## Requirements and running

Complete the module's [SDK setup](../../README.md#sdk-setup) first. This example
requires Holoscan SDK 5.1 with `sensor_io`, CUDA 13, and a GPU exposing both
NVDEC and NVENC. Refer to the [supported platforms](../../README.md#supported-platforms);
a build result alone does not establish codec-engine availability.

Run from the repository root. The wrapper's default build runs in a container:

```bash
./holoscan_multimedia build h264_encode_example --language cpp
./holoscan_multimedia run h264_encode_example --language cpp \
    --run-args="/workspace/holoscan_multimedia/operators/video_decoder_op/tests/data/test_640x480.h264 /workspace/holoscan_multimedia/out.h264"
```

The absolute paths above use the wrapper's default container workspace. They
keep input and output under the mounted repository even though the application
runs from its binary directory. The result is `out.h264` in the host repository.

For a local SDK installation, run from the repository root with its dependencies
available, or run the following inside `./holoscan_multimedia run-container`:

```bash
./holoscan_multimedia build h264_encode_example --language cpp --local
./build/h264_encode_example/applications/h264_encode_example/cpp/h264_encode_example \
    operators/video_decoder_op/tests/data/test_640x480.h264 out.h264
```

Output looks like this:

```text
encoded 60 frames to out.h264
```

Play the result with `ffplay out.h264`, or inspect it with
`ffprobe -count_frames -show_streams out.h264`. These tools are optional inspection
utilities and are not distributed with the module.

Options: `--width N` and `--height N` give the exact encode size. Use the default
`--device 0`: the decoder placement is selectable, but the encoder currently
uses CUDA device 0 and rejects frames on another device.

## Round-trip tests

From a matching SDK development environment, enable both examples so the tests
can transcode the bundled stream and then decode the resulting file:

```bash
cmake -S . -B build/encode-tests \
    -DAPP_h264_encode_example=ON -DAPP_h264_decode_example=ON \
    -DHOLOSCAN_MULTIMEDIA_BUILD_TESTING=ON \
    -DHOLOSCAN_MULTIMEDIA_RUN_CODEC_TESTS=ON
cmake --build build/encode-tests --target h264_encode_example h264_decode_example -j
ctest --test-dir build/encode-tests -R '^h264_encode_example_' --output-on-failure
```

`h264_encode_example_transcodes_a_stream` expects 60 encoded frames and creates
the fixture consumed by `h264_encode_example_output_decodes`, which expects 60
decoded frames. CTest orders the two tests and skips the decode step if the
transcode fixture fails. The second test is registered only when the decode
example is enabled. Both tests require working codec engines; they do not
establish coverage on hardware where they have not run.

## Input format

The input must be an **Annex-B elementary stream**, not a container, and **8-bit H.264**. Convert a
file that already holds H.264 with:

```bash
ffmpeg -i input.mp4 -c:v copy -bsf:v h264_mp4toannexb -f h264 in.h264
```

`--width` and `--height` must equal the input stream's size, which defaults to 640x480 to match the
bundled test stream. The encoder takes exact dimensions and refuses a frame of any other size
instead of rescaling it.

The decoder can also produce P010, while the encoder accepts only NV12. The application
explicitly narrows the decoder output before adding the decoder-to-encoder connection:

```cpp
graph.configure(decoder->frame()).produces_field(
    holoscan::schema::ImageFields::encoding,
    {holoscan::schema::ImageEncoding_NV12});
```

This is a checked promise about the input, not a pixel conversion. A P010 frame violates
that promise and fails the run. See the
[port-contract guide](../../operators/video_decoder_op/README.md#port-contracts).

## What it does not do

- The output is a bare elementary stream, not a container. Wrap it with
  `ffmpeg -i out.h264 -c:v copy out.mp4` if a player needs one.
- The encoder writes no colour information into the stream, so a player assumes defaults.
- The run is done when the sink has written one access unit for each picture the source counted in
  the input, which holds for the bundled stream because the encoder uses no B-frames and no
  lookahead.
- Rate control and GOP length are left at the encoder's defaults.
