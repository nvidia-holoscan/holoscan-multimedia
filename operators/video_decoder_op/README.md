# VideoDecoderOp

Hardware-accelerated H.264/HEVC decode. Consumes compressed bitstream packets and emits decoded
frames as device-resident `holoscan::schema::ImageT`.

## Ports

| Port | Direction | Payload | Description |
| --- | --- | --- | --- |
| `packets` | input | `holoscan::Tensor` | One compressed packet: rank-1 `uint8`, host-resident, contiguous. |
| `frame` | output | `holoscan::schema::ImageT` | One decoded frame, CUDA device memory. |

## Construction

```cpp
auto decoder = graph.op<holoscan::multimedia::VideoDecoderOp>(
    "decoder", holoscan::multimedia::VideoCodec::kH264, 1920U, 1080U);
```

| Argument | Description |
| --- | --- |
| `codec` | `VideoCodec::kH264` or `VideoCodec::kHEVC`. |
| `max_width`, `max_height` | Declared maxima. The output pool is sized to them once at `setup()`; every decoded frame may be any size within them. A stream that resolves larger is a terminal error rather than a silent reallocation. |

The `packets` input declares a contiguous layout (`TensorStridePolicy::kContiguousOnly`), because the
parser reads the packet as one packed byte range. A producer connected to it declares the same policy
on its output; a strided view is refused at compile time rather than decoded as a corrupted stream.

The output port's tensor placement must be bound explicitly, as for any device-resident output:

```cpp
options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
    .operator_path = "decoder", .output_port = "frame", .device = holoscan::DeviceId{0}});
```

That placement is also where the decoder runs. The decode session opens on the first packet, on
the CUDA device of the operator's activation stream, so there is no device argument to keep in
step with the placement. A missing decode engine on that device is therefore reported from the
first `compute()` rather than at startup. If the output pool ends up on a different device from
the decoder, the operator returns an error instead of copying across devices.

## Graph integration

Connect a packet source and an image consumer through the typed ports:

```cpp
graph.add_flow(source->packets, decoder->packets());
graph.add_flow(decoder->frame(), sink->frame);
```

The names match the [H.264 application example](../../applications/h264_decode_example/README.md).
Its source and sink expose port members; the decoder exposes `packets()` and
`frame()` accessors, which is why the spellings differ.

Image ports carry `holoscan::schema::ImageT`, including `encoding`,
`color_space` and `plane_layouts` for multi-planar formats. Consumers use that
metadata to interpret device-resident frames without an implicit conversion.

## Emitted frames

Frames carry the decoder's native format — `NV12`, or `P010` for 10-bit streams — with
`encoding`, `color_space`, `significant_bits`, and `plane_layouts` stamped from what the
bitstream declared. They are **not** converted to RGB.

That is a decision, not a gap. Hardware decoders produce 4:2:0 chroma-subsampled surfaces;
converting every frame to RGBA would triple the bytes, cost a full pass over the pixels, and
discard the color space — for a consumer that may want YUV anyway. `HolovizOp` accepts NV12
image layers directly and converts on the GPU as part of sampling, so the common display path
needs no conversion at all.

`NV12` and `P010` are multi-planar, so `plane_layouts` carries one entry per plane. A single
`Tensor` has one base address and one stride set and cannot locate two planes on its own; the
plane offsets are what make the chroma plane addressable, and the extents are what let a
consumer bound its reads instead of trusting the producer's arithmetic.

Rows are aligned to 256 bytes, and the module chooses that stride rather than inheriting the
decoder's own pitch, which has no documented upper bound. That is what lets the output pool be sized
once from `max_width` and `max_height` and still fit every frame at or below them. The stride and
plane offsets are carried in `plane_layouts`, so a consumer reads them from the frame.

A decoder holds frames back for reordering, so one packet can complete several frames, and the
end-of-stream flush releases everything still held. The `frame` output is provisioned for up to 16
frames per packet, the decoded picture buffer limit for both H.264 and HEVC. The output pool grows
with that bound, which matters for large `max_width` and `max_height`.

## Triggering

The operator triggers on each arriving packet. Decoders reorder, so a packet may complete zero
frames or several; every frame a packet completes is emitted, in presentation order. A
zero-length packet is the end-of-stream signal and flushes frames still held for reordering.

## Scope

The operator decodes; it does not demux. A packet source — an elementary-stream reader, a
container demuxer, a network receiver — supplies the input. Keeping those separate means a
pipeline pays for a demuxer only when it has a container to open, and the same decoder serves a
file, a capture card, and a network stream. See
[`applications/h264_decode_example`](../../applications/h264_decode_example) for a worked
example. For decode-to-encode wiring with NV12 narrowing, see the
[H.264 transcode example](../../applications/h264_encode_example/README.md).

## Backend

[NVDEC](https://developer.nvidia.com/video-codec-sdk), via the cuvid parser and decoder. Entry points are resolved from the driver's
`libnvcuvid` at run time, so there is no link-time driver dependency. See
[DEVELOPER.md](../../DEVELOPER.md) for the backend interface and
[README.md](../../README.md#dependency-isolation) for the dependency and licensing rationale.

## Tests

| Target | Label | Needs |
| --- | --- | --- |
| `test_video_decoder_op` | `unit` | Nothing — construction and port declarations only. |
| `test_nvdec_backend` | `codec` | A decode engine. Skips itself where none exists. |

## Port contracts

The packet input requires host-resident, contiguous, rank-one `dtype::kUInt8` storage.
A zero-length packet remains the end-of-stream signal. The decoded Image is backed by a
rank-one CUDA `uint8` Tensor for both NV12 and P010. P010 stores ten significant bits in
16-bit plane samples; the byte carrier is not relabeled as a typed pixel array.

The output promises the complete encoding family `{NV12, P010}` and all color spaces the
backend mapping can produce: `UNSPECIFIED`, `REC601`, `REC709`, `REC2020`, `REC2020_PQ`,
and `REC2020_HLG`. `color_range` and `chroma_location` remain `UNSPECIFIED`. The codec
parameter does not identify bit depth or colorimetry. A sequence change may change these
observed fields as long as it remains within the configured dimensions and promised family.

An NV12-only consumer, including `VideoEncoderOp`, cannot accept the broad family even when
missing-evidence policy is Warn. For an application that guarantees an eight-bit stream,
narrow the output before compilation (assuming an existing `graph`, `decoder`, and `encoder`):

```cpp
graph.configure(decoder->frame()).produces_field(
    holoscan::schema::ImageFields::encoding, {holoscan::schema::ImageEncoding_NV12});
graph.add_flow(decoder->frame(), encoder->frame());
```

The SDK checks the narrowed promise on every emit. If the graph claims NV12 but a ten-bit
stream produces P010, the SDK rejects that frame at emit and the run fails, even on the
first decoded frame. Narrowing does not convert pixels. For mixed streams, insert an explicit
converter, such as the SDK Vision `PixelFormatConverterOp`, to NV12 or RGBA8 before a compatible
consumer. Display and Holoviz inputs must be checked for both encoding and carrier support;
they do not all accept P010. No display dependency is required by this module.

Enum promises do not prove that precision, dimensions, planes, and backing storage agree.
The operator validates its backend's aligned NV12/P010 layout and the dimensions of every
surface in a completed batch before copying or publishing any frame in that batch.
The existing two-byte worst-case pool envelope, 256-byte row alignment, explicit device
placement, and 16-frame output burst budget are retained. Automatic stream renegotiation,
a fixed-format decoder parameter, and preflight demux/probing are outside this change.
