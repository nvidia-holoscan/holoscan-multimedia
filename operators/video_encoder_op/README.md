# VideoEncoderOp

Hardware-accelerated H.264/HEVC encode. Consumes device-resident frames and emits compressed
bitstream packets.

Also see the companion [`VideoDecoderOp`](../video_decoder_op/README.md) for decode operations.
For a known eight-bit stream, narrow the decoder output to NV12 before connecting it
to the encoder. The [H.264 transcode example](../../applications/h264_encode_example/README.md)
shows the complete graph, Annex-B output, and round-trip tests. The decoder's full NV12/P010
promise requires narrowing or conversion to satisfy the encoder's NV12-only input.

## Ports

| Port | Direction | Type | Description |
| --- | --- | --- | --- |
| `frame` | input | `holoscan::schema::ImageT` | One frame in device memory, NV12, carrying `plane_layouts`. |
| `packets` | output | `holoscan::Tensor` | One compressed access unit: rank-1 `uint8` host bytes. |

## Accepted input

8-bit NV12 in device memory — exactly what `VideoDecoderOp` emits for 8-bit streams and what a
camera capture path produces. P010 is rejected: the encode session is always an 8-bit one, so a
10-bit frame would be encoded with the wrong configuration. RGB is **rejected rather than converted**: a colour conversion is a full pass over
the pixels and a choice the pipeline should make explicitly, in an operator that does only that.

To encode RGB, convert it to NV12 before this operator. Two routes:

1. Take NV12 from the source where it already has one — a decoder, or a camera and its ISP.
2. Put `PixelFormatConverterOp` from the Vision module ahead of the encoder. It converts the
   subsampled YUV family (NV12, P010, I420, YUYV, UYVY) to and from the RGB family, so it
   produces exactly the NV12 this operator registers. It converts the reverse direction too.

Against an SDK whose Vision module predates those converters, NPP does the same job:
`nppiRGBToNV12_8u_ColorTwist32f_C3P2R_Ctx` writes the two planes this operator registers.
Address the chroma plane from `plane_layouts[1].offset_bytes` rather than from the luma plane's
size — alignment padding makes those differ — and keep the colour-twist matrix you chose
alongside the stream, since this encoder writes no colour information into it.

The caller's device allocation is registered with NVENC rather than copied into an
encoder-owned surface, so a frame that came from the decoder is encoded where it already lives.
That is only possible for one layout: the chroma plane directly after the luma plane and with the
same row stride, the luma plane starting at any offset. A frame described any other way (a gap
between the planes, or a different chroma stride) is refused with an error rather than encoded as
different pixels.

Before NVENC reads a frame the operator waits for the frame's producer to finish writing it, so
an upstream operator that publishes on a CUDA stream is safe to connect, at the cost of blocking
the encoding thread for that wait.

## Sizing

`width` and `height` are the exact encode dimensions, not maxima. NVENC resolves them into a
hardware configuration when the session opens, so unlike the decoder's declared maxima these are
fixed — a frame of a different size is an error rather than a reconfiguration.

## Configuration

| Setting | Default | Notes |
| --- | --- | --- |
| Rate control | constant quality | `set_rate_control(RateControl::kConstantBitrate, bps)` targets a bitrate instead. |
| GOP length | 30 | `set_gop_length(n)`. Smaller costs bitrate and buys seekability. |
| B-frames | none | IPPP, so output order matches input order and no reordering delay is introduced. |

SPS/PPS are repeated at every IDR so a receiver joining mid-stream can start decoding, and are
also available up front through the backend's sequence header for a container writer that wants
them in its own header.

## Known limitations for this release

These are settings the encode API exposes that this operator does not, so a pipeline cannot
change them today. They are listed here so a port from an earlier encoder knows what moved.

| Setting | Value here | Notes |
| --- | --- | --- |
| Preset | P4, high-quality tuning | The balanced point of the P1-P7 scale. Faster and slower presets are not selectable. |
| Frame rate | 30 fps | Written into the stream's timing, and used by the encoder to turn a constant-bitrate target into a per-frame bit budget. A source running at another rate is encoded at its real speed but allocated bits as though it were 30 fps, so the achieved bitrate is scaled by the ratio. A container writer reading the timing will also see 30. |
| Multi-pass | whatever the preset selects | Not separately selectable. |
| CUDA device | device 0 | The session always runs on device 0. A frame whose memory is on another device is refused with `kInvalidArgument` naming both devices, so a multi-GPU pipeline fails clearly instead of encoding from the wrong context. Memory from a different CUDA context on the same device is fine. |
| Colour information | not written | Primaries, matrix, transfer characteristics and range are left out of the bitstream, so a decoder applies its own defaults. |

Rate control and GOP length are configurable; see the table above.

## Backend

[NVENC](https://developer.nvidia.com/video-codec-sdk), via the Video Codec SDK encode API. Entry
points are resolved from the driver's `libnvidia-encode` at run time through ffnvcodec's MIT
headers, so there is no link-time driver dependency and nothing driver-owned is redistributed —
the same arrangement the decoder uses, and the reason this module ships under Apache-2.0 alone.
See [README.md](../../README.md#dependency-isolation) for the licensing rationale.

This module does not support Jetson Orin, whatever the Holoscan SDK itself runs on. Orin's hardware
codec is not reached through the Video Codec SDK API this backend uses, so supporting it would take
a separate L4T backend, which is not part of this module. Thor reaches NVENC through the Video
Codec SDK, the same API as x86 and SBSA, so one implementation covers every platform the module
supports.

## Tests

| Test | Label | Needs |
| --- | --- | --- |
| `test_video_encoder_op` | `unit` | nothing — declared shape only |
| `test_nvenc_backend` | `codec` | an encode engine; skips itself without one |

The hardware tests encode a synthetic NV12 sequence and assert that access units are produced,
that an IDR appears, and that a frame not matching the session geometry is refused. Output has
been verified to decode independently: 30 frames in, 30 out through `ffmpeg`, and the same
bitstream decodes through this module's own NVDEC backend.

## Input contract

The `frame` input requires CUDA device `dtype::kUInt8` backing and `ImageEncoding_NV12`.
Plane descriptors locate the pixels, so the contract does not impose a Tensor rank or
contiguity requirement that would exclude valid pitched storage. Plane geometry, configured
width/height equality, and readiness remain runtime checks.

A decoder declares both NV12 and P010. Narrow its output to NV12 for a known eight-bit
stream, or insert an explicit conversion before the encoder. See the
[decoder contract example](../video_decoder_op/README.md#port-contracts).
