# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import pytest
import numpy as np
import numpy.typing as npt
import enum
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import slangpy as spy
from slangpy import TextureLoader, Bitmap, Format, DataStruct, FormatSupport
from slangpy.testing import helpers


PixelFormat = Bitmap.PixelFormat
ComponentType = DataStruct.Type


class Flags(enum.Flag):
    none = 0
    load_as_normalized = 1
    srgb = 2
    extend_alpha = 4


@dataclass
class FormatEntry:
    pixel_format: PixelFormat
    component_type: ComponentType
    format: Format
    flags: Flags


# fmt: off
FORMATS = [
    # PixelFormat.r
    FormatEntry(PixelFormat.r, ComponentType.int8, Format.r8_sint, Flags.none),
    FormatEntry(PixelFormat.r, ComponentType.int8, Format.r8_snorm, Flags.load_as_normalized),
    FormatEntry(PixelFormat.r, ComponentType.int16, Format.r16_sint, Flags.none),
    FormatEntry(PixelFormat.r, ComponentType.int16, Format.r16_snorm, Flags.load_as_normalized),
    FormatEntry(PixelFormat.r, ComponentType.int32, Format.r32_sint, Flags.none),
    FormatEntry(PixelFormat.r, ComponentType.uint8, Format.r8_uint, Flags.none),
    FormatEntry(PixelFormat.r, ComponentType.uint8, Format.r8_unorm, Flags.load_as_normalized),
    FormatEntry(PixelFormat.r, ComponentType.uint16, Format.r16_uint, Flags.none),
    FormatEntry(PixelFormat.r, ComponentType.uint16, Format.r16_unorm, Flags.load_as_normalized),
    FormatEntry(PixelFormat.r, ComponentType.uint32, Format.r32_uint, Flags.none),
    FormatEntry(PixelFormat.r, ComponentType.float16, Format.r16_float, Flags.none),
    FormatEntry(PixelFormat.r, ComponentType.float32, Format.r32_float, Flags.none),
    # PixelFormat.rg
    FormatEntry(PixelFormat.rg, ComponentType.int8, Format.rg8_sint, Flags.none),
    FormatEntry(PixelFormat.rg, ComponentType.int8, Format.rg8_snorm, Flags.load_as_normalized),
    FormatEntry(PixelFormat.rg, ComponentType.int16, Format.rg16_sint, Flags.none),
    FormatEntry(PixelFormat.rg, ComponentType.int16, Format.rg16_snorm, Flags.load_as_normalized),
    FormatEntry(PixelFormat.rg, ComponentType.int32, Format.rg32_sint, Flags.none),
    FormatEntry(PixelFormat.rg, ComponentType.uint8, Format.rg8_uint, Flags.none),
    FormatEntry(PixelFormat.rg, ComponentType.uint8, Format.rg8_unorm, Flags.load_as_normalized),
    FormatEntry(PixelFormat.rg, ComponentType.uint16, Format.rg16_uint, Flags.none),
    FormatEntry(PixelFormat.rg, ComponentType.uint16, Format.rg16_unorm, Flags.load_as_normalized),
    FormatEntry(PixelFormat.rg, ComponentType.uint32, Format.rg32_uint, Flags.none),
    FormatEntry(PixelFormat.rg, ComponentType.float16, Format.rg16_float, Flags.none),
    FormatEntry(PixelFormat.rg, ComponentType.float32, Format.rg32_float, Flags.none),
    # PixelFormat.rgb
    # TODO(slang-rhi) fails on vulkan
    # FormatEntry(PixelFormat.rgb, ComponentType.int32, Format.rgb32_sint, Flags.none),
    # FormatEntry(PixelFormat.rgb, ComponentType.uint32, Format.rgb32_uint, Flags.none),
    # FormatEntry(PixelFormat.rgb, ComponentType.float32, Format.rgb32_float, Flags.none),
    # PixelFormat.rgba
    FormatEntry(PixelFormat.rgba, ComponentType.int8, Format.rgba8_sint, Flags.none),
    FormatEntry(PixelFormat.rgba, ComponentType.int8, Format.rgba8_snorm, Flags.load_as_normalized),
    FormatEntry(PixelFormat.rgba, ComponentType.int16, Format.rgba16_sint, Flags.none),
    FormatEntry(PixelFormat.rgba, ComponentType.int16, Format.rgba16_snorm, Flags.load_as_normalized),
    FormatEntry(PixelFormat.rgba, ComponentType.int32, Format.rgba32_sint, Flags.none),
    FormatEntry(PixelFormat.rgba, ComponentType.uint8, Format.rgba8_uint, Flags.none),
    FormatEntry(PixelFormat.rgba, ComponentType.uint8, Format.rgba8_unorm, Flags.load_as_normalized),
    FormatEntry(PixelFormat.rgba, ComponentType.uint16, Format.rgba16_uint, Flags.none),
    FormatEntry(PixelFormat.rgba, ComponentType.uint16, Format.rgba16_unorm, Flags.load_as_normalized),
    FormatEntry(PixelFormat.rgba, ComponentType.uint32, Format.rgba32_uint, Flags.none),
    FormatEntry(PixelFormat.rgba, ComponentType.float16, Format.rgba16_float, Flags.none),
    FormatEntry(PixelFormat.rgba, ComponentType.float32, Format.rgba32_float, Flags.none),
    # sRGB handling
    FormatEntry(PixelFormat.rgba, ComponentType.uint8, Format.rgba8_unorm_srgb, Flags.srgb),
    # alpha extension
    FormatEntry(PixelFormat.rgb, ComponentType.uint8, Format.rgba8_uint, Flags.extend_alpha),
    FormatEntry(PixelFormat.rgb, ComponentType.uint8, Format.rgba8_unorm, Flags.load_as_normalized | Flags.extend_alpha),
    FormatEntry(PixelFormat.rgb, ComponentType.uint8, Format.rgba8_unorm_srgb, Flags.srgb | Flags.extend_alpha),
    # ya handling
    FormatEntry(PixelFormat.ya, ComponentType.int8, Format.rgba8_sint, Flags.none),
]
# fmt: on

PIXEL_FORMAT_TO_CHANNELS = {
    PixelFormat.y: 1,
    PixelFormat.ya: 2,
    PixelFormat.r: 1,
    PixelFormat.rg: 2,
    PixelFormat.rgb: 3,
    PixelFormat.rgba: 4,
}

COMPONENT_TYPE_TO_DTYPE = {
    ComponentType.uint8: np.uint8,
    ComponentType.uint16: np.uint16,
    ComponentType.uint32: np.uint32,
    ComponentType.uint64: np.uint64,
    ComponentType.int8: np.int8,
    ComponentType.int16: np.int16,
    ComponentType.int32: np.int32,
    ComponentType.int64: np.int64,
    ComponentType.float16: np.float16,
    ComponentType.float32: np.float32,
    ComponentType.float64: np.float64,
}

TEST_IMAGE_DIR = spy.platform.project_directory() / "data" / "test_images"
TEST_DDS_DIR = TEST_IMAGE_DIR / "dds"

TEST_BITMAP_FILES = [
    "albert.jpg",
    "monalisa.jpg",
]

TEST_DDS_FILES = [
    "bc1-unorm.dds",
    # "bc1-unorm-srgb.dds",
    # "bc2-unorm.dds",
    # "bc2-unorm-srgb.dds",
    # "bc2-unorm-srgb-tiny.dds",
    # "bc3-unorm.dds",
    # "bc3-unorm-alpha.dds",
    # "bc3-unorm-alpha-tiny.dds",
    # "bc3-unorm-srgb.dds",
    # "bc3-unorm-srgb-odd.dds",
    # "bc3-unorm-srgb-tiny.dds",
    # "bc4-unorm.dds",
    # "bc5-unorm.dds",
    # "bc5-unorm-tiny.dds",
    # "bc6h-uf16.dds",
    # "bc7-unorm.dds",
    # "bc7-unorm-odd.dds",
    # "bc7-unorm-srgb.dds",
    # "bc7-unorm-tiny.dds",
]


def create_test_array(
    width: int,
    height: int,
    channels: int,
    dtype: npt.DTypeLike,  # type: ignore
    type_range: tuple[float, float],
):
    img = np.zeros((height, width, channels), dtype)
    for i in range(height):
        for j in range(width):
            for k in range(channels):
                value = (i + j + k) / (width + height + channels)
                value = type_range[0] + value * (type_range[1] - type_range[0])
                img[i, j, k] = value
    if channels == 1:
        img = img.reshape((height, width))
    return img


@pytest.mark.parametrize("format", FORMATS)
@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_load_texture_from_bitmap(device_type: spy.DeviceType, format: FormatEntry):
    device = helpers.get_device(type=device_type)

    # Check if format is supported
    format_support = device.get_format_support(format.format)
    if not FormatSupport.shader_load in format_support:
        pytest.skip("Format not supported as shader resource")

    if device_type == spy.DeviceType.metal and format.pixel_format == PixelFormat.rgb:
        pytest.skip(
            "Metal does not support rgb format: https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf"
        )

    # Create empty bitmap
    bitmap = Bitmap(
        pixel_format=format.pixel_format,
        component_type=format.component_type,
        width=100,
        height=50,
    )

    # Create test image
    channels = PIXEL_FORMAT_TO_CHANNELS[format.pixel_format]
    dtype = COMPONENT_TYPE_TO_DTYPE[format.component_type]
    if DataStruct.is_float(format.component_type):
        type_range = (0.0, 1.0)
    else:
        type_range = DataStruct.type_range(format.component_type)
    image = create_test_array(bitmap.width, bitmap.height, channels, dtype, type_range)

    # Fill bitmap with test image
    a = np.array(bitmap, copy=False)
    a[:] = image

    # Extend alpha channel if necessary
    if format.flags & Flags.extend_alpha:
        image = np.concatenate(
            (
                image,
                np.full((bitmap.height, bitmap.width, 1), 255, dtype=dtype),
            ),
            axis=2,
        )

    if format.pixel_format == PixelFormat.ya:
        image = np.concatenate(
            (
                image[:, :, :1],  # y
                image[:, :, :1],  # y
                image[:, :, :1],  # y
                image[:, :, 1:],  # a
            ),
            axis=2,
        )

    # Load the bitmap as a texture
    loader = TextureLoader(device)
    texture = loader.load_texture(
        bitmap=bitmap,
        options={
            "load_as_normalized": bool(format.flags & Flags.load_as_normalized),
            "srgb_mode": (spy.SRGBMode.srgb if format.flags & Flags.srgb else spy.SRGBMode.linear),
        },
    )

    assert texture.format == format.format
    assert texture.width == bitmap.width
    assert texture.height == bitmap.height
    assert texture.mip_count == 1

    data = texture.to_numpy()
    assert data.shape == image.shape
    assert np.allclose(data, image, atol=1e-6)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
@pytest.mark.parametrize("filename", TEST_BITMAP_FILES)
def test_load_texture_from_bitmap_file(device_type: spy.DeviceType, filename: str):
    device = helpers.get_device(type=device_type)

    path = TEST_IMAGE_DIR / filename

    loader = TextureLoader(device)
    texture = loader.load_texture(path)

    bitmap = texture.to_bitmap()
    bitmap_ref = Bitmap(path).convert(pixel_format=Bitmap.PixelFormat.rgba)

    assert np.all(np.array(bitmap, copy=False) == np.array(bitmap_ref, copy=False))


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
@pytest.mark.parametrize("one_bit", [False, True])
def test_expand_luminance_to_rgba(
    tmp_path: Path, device_type: spy.DeviceType, one_bit: bool
) -> None:
    device = helpers.get_device(type=device_type)
    path = tmp_path / "luminance.png"
    if one_bit:
        # A 2x1, one-bit grayscale PNG containing black and white pixels.
        path.write_bytes(
            bytes.fromhex(
                "89504e470d0a1a0a0000000d4948445200000002000000010100000000dc594227"
                "0000000a49444154789c63700000004200412937f4ef0000000049454e44ae426082"
            )
        )
        values = np.array([[0, 255]], dtype=np.uint8)
    else:
        values = np.array([[64, 192]], dtype=np.uint8)
        Bitmap(values, pixel_format=PixelFormat.y, srgb_gamma=True).write(path)

    loader = TextureLoader(device)
    options = TextureLoader.Options(
        {"srgb_mode": spy.SRGBMode.linear, "y_handling": spy.YHandling.expand_to_rgba}
    )
    assert options.y_handling == spy.YHandling.expand_to_rgba
    assert TextureLoader.Options().y_handling == spy.YHandling.preserve_as_r
    expected = np.concatenate(
        [np.repeat(values[:, :, None], 3, axis=2), np.full((1, 2, 1), 255, dtype=np.uint8)],
        axis=2,
    )
    for source in (path, Bitmap(path)):
        texture = loader.load_texture(source, options=options)
        assert texture.format == Format.rgba8_unorm
        assert texture.mip_count == 1
        np.testing.assert_array_equal(texture.to_numpy(), expected)
        scalar = loader.load_texture(source, options={"srgb_mode": spy.SRGBMode.linear})
        assert scalar.format == Format.r8_unorm
        np.testing.assert_array_equal(scalar.to_numpy(), values)


DECODE_TO_RGBA_CASES = [
    ("png", PixelFormat.y, np.uint8),
    ("png", PixelFormat.ya, np.uint8),
    ("png", PixelFormat.rgb, np.uint8),
    ("png", PixelFormat.y, np.uint16),
    ("png", PixelFormat.ya, np.uint16),
    ("png", PixelFormat.rgb, np.uint16),
    ("jpg", PixelFormat.y, np.uint8),
    ("jpg", PixelFormat.rgb, np.uint8),
    ("exr", PixelFormat.rgb, np.float16),
    ("exr", PixelFormat.rgb, np.float32),
    ("exr", PixelFormat.rgb, np.uint32),
]


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
@pytest.mark.parametrize("extension,pixel_format,dtype", DECODE_TO_RGBA_CASES)
def test_decode_to_rgba_matches_conversion(
    tmp_path: Path,
    device_type: spy.DeviceType,
    extension: str,
    pixel_format: PixelFormat,
    dtype: Any,
) -> None:
    # Files that need RGBA textures are decoded directly to RGBA where the decoder supports it. The result must
    # equal the plain decode expanded the way Bitmap.convert does: luminance replicated, missing alpha set to one.
    device = helpers.get_device(type=device_type)
    channels = {PixelFormat.y: 1, PixelFormat.ya: 2, PixelFormat.rgb: 3}[pixel_format]
    rng = np.random.default_rng(4)
    if np.issubdtype(dtype, np.integer):
        one = np.iinfo(dtype).max
        data = rng.integers(0, int(one) + 1, (17, 23, channels), dtype=dtype)
    else:
        one = dtype(1)
        data = rng.random((17, 23, channels)).astype(dtype)
    path = tmp_path / f"image.{extension}"
    Bitmap(data if channels > 1 else data[:, :, 0], pixel_format=pixel_format).write(path)

    decoded = np.asarray(Bitmap(path)).reshape(17, 23, channels)
    luminance = decoded[:, :, :1]
    rgb = np.repeat(luminance, 3, axis=2) if channels < 3 else decoded
    alpha = decoded[:, :, 1:2] if channels == 2 else np.full((17, 23, 1), one, dtype=decoded.dtype)
    expected = np.concatenate([rgb, alpha], axis=2)

    loader = TextureLoader(device)
    options = TextureLoader.Options(
        {
            "srgb_mode": spy.SRGBMode.linear,
            "y_handling": spy.YHandling.expand_to_rgba,
            # 32-bit integer formats have no normalized variant.
            "load_as_normalized": dtype != np.uint32,
        }
    )
    for texture in (loader.load_texture(path, options), loader.load_textures([path], options)[0]):
        if texture.format in (Format.rgb32_float, Format.rgb32_uint):
            # The device samples RGB 32-bit textures directly; no expansion happens.
            np.testing.assert_array_equal(texture.to_numpy(), decoded)
        else:
            np.testing.assert_array_equal(texture.to_numpy(), expected)


def write_untagged_png(path: Path, data: npt.NDArray[np.uint8], color_type: int) -> None:
    # Bitmap.write adds color metadata, so build a PNG without sRGB, gAMA or iCCP chunks by hand.
    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    height, width = data.shape[:2]
    rows = b"".join(b"\x00" + data[y].tobytes() for y in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
@pytest.mark.parametrize("color_type,channels", [(0, 1), (4, 2), (2, 3)])
def test_decode_to_rgba_untagged_png_srgb_mode(
    tmp_path: Path, device_type: spy.DeviceType, color_type: int, channels: int
) -> None:
    # Untagged 8-bit RGB is treated as sRGB, luminance is not. Decoding luminance directly to RGBA must not change
    # that, otherwise automatic sRGB mode would pick an sRGB texture format for it.
    device = helpers.get_device(type=device_type)
    data = np.random.default_rng(5).integers(0, 256, (9, 11, channels), dtype=np.uint8)
    path = tmp_path / "untagged.png"
    write_untagged_png(path, data, color_type)

    expect_srgb = channels == 3
    assert Bitmap(path).srgb_gamma == expect_srgb

    options = TextureLoader.Options(
        {
            "srgb_mode": spy.SRGBMode.automatic,
            "y_handling": spy.YHandling.expand_to_rgba,
            "ya_handling": spy.YAHandling.expand_to_rgba,
        }
    )
    texture = TextureLoader(device).load_texture(path, options)
    assert texture.format == (Format.rgba8_unorm_srgb if expect_srgb else Format.rgba8_unorm)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_load_rgb_float_texture_with_generated_mips_extends_to_rgba(device_type: spy.DeviceType):
    device = helpers.get_device(type=device_type)

    format_support = device.get_format_support(Format.rgba32_float)
    if (
        FormatSupport.texture not in format_support
        or FormatSupport.shader_load not in format_support
    ):
        pytest.skip("RGBA32 float format not supported")
    if spy.Feature.rasterization in device.features:
        if FormatSupport.render_target not in format_support:
            pytest.skip("RGBA32 float render target format not supported")
    elif FormatSupport.shader_uav_store not in format_support:
        pytest.skip("RGBA32 float UAV format not supported")

    bitmap = Bitmap(
        pixel_format=PixelFormat.rgb,
        component_type=ComponentType.float32,
        width=16,
        height=8,
    )
    image = create_test_array(bitmap.width, bitmap.height, 3, np.float32, (0.0, 1.0))
    np.array(bitmap, copy=False)[:] = image

    loader = TextureLoader(device)
    options = TextureLoader.Options()
    options.generate_mips = True
    texture = loader.load_texture(bitmap=bitmap, options=options)

    assert texture.format == Format.rgba32_float
    assert texture.width == bitmap.width
    assert texture.height == bitmap.height
    assert texture.mip_count > 1

    data = texture.to_numpy()
    assert data.shape == (bitmap.height, bitmap.width, 4)
    assert np.allclose(data[:, :, :3], image, atol=1e-6)
    assert np.allclose(data[:, :, 3], 1.0, atol=1e-6)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
@pytest.mark.parametrize("filename", TEST_DDS_FILES)
def test_load_texture_from_dds_file(device_type: spy.DeviceType, filename: str):
    device: spy.Device = helpers.get_device(type=device_type)

    path = TEST_DDS_DIR / filename

    loader = TextureLoader(device)
    texture = loader.load_texture(path)

    data = {}
    for subresource in range(texture.subresource_count):
        layer = subresource // texture.mip_count
        mip = subresource % texture.mip_count
        subresource_data = texture.to_numpy(layer, mip)
        data[f"subresource_{subresource}"] = subresource_data

    # Uncomment this to dump reference data.
    # np.savez_compressed(path.with_name(path.stem + "-ref.npz"), **data)

    ref_data = np.load(path.with_name(path.stem + "-ref.npz"))
    for subresource in range(texture.subresource_count):
        key = f"subresource_{subresource}"
        sr_data = data[key]
        sr_ref_data = ref_data[key]
        assert sr_data.shape == sr_ref_data.shape
        assert np.all(sr_data == sr_ref_data)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
@pytest.mark.parametrize("from_bitmap", [False, True])
def test_load_textures(device_type: spy.DeviceType, from_bitmap: bool):
    device = helpers.get_device(type=device_type)

    loader = TextureLoader(device)
    paths = [TEST_IMAGE_DIR / f for f in TEST_BITMAP_FILES]
    sources = [Bitmap(path) for path in paths] if from_bitmap else paths
    textures = loader.load_textures(sources)
    assert len(textures) == 2
    textures = loader.load_textures(sources, [TextureLoader.Options()] * len(sources))
    assert len(textures) == 2


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
@pytest.mark.parametrize("from_bitmap", [False, True])
def test_load_texture_array(device_type: spy.DeviceType, from_bitmap: bool):
    device = helpers.get_device(type=device_type)

    loader = TextureLoader(device)
    paths = [TEST_IMAGE_DIR / f for f in TEST_BITMAP_FILES]
    sources = [Bitmap(path) for path in paths] if from_bitmap else paths
    texture = loader.load_texture_array(sources)
    assert texture.array_length == 2


def make_random_rgba_images(sizes: list[int], seed: int) -> list[npt.NDArray[np.uint8]]:
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, (size, size, 4), dtype=np.uint8) for size in sizes]


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
@pytest.mark.parametrize("from_bitmap", [False, True])
def test_load_textures_matches_sources(
    device_type: spy.DeviceType, from_bitmap: bool, tmp_path: Path
):
    # Decode finishes out of order (the large images come first), and the uploads (about 180 MB) exceed both one
    # submission chunk and the staging pool capacity, so decode workers wait for recycled staging memory. Every
    # texture must still hold the data of its own source.
    device = helpers.get_device(type=device_type)
    sizes = [2048, 1024] + [64, 1024, 128, 2048, 32] * 8
    images = make_random_rgba_images(sizes, seed=1)
    bitmaps = [Bitmap(image) for image in images]
    if from_bitmap:
        sources: list[Any] = bitmaps
    else:
        sources = []
        for i, bitmap in enumerate(bitmaps):
            path = tmp_path / f"image_{i}.png"
            # Fast compression keeps writing the incompressible test images quick.
            bitmap.write(path, Bitmap.FileFormat.png, 1)
            sources.append(path)

    loader = TextureLoader(device)
    textures = loader.load_textures(sources)
    assert len(textures) == len(images)
    for texture, image in zip(textures, images):
        assert texture.width == image.shape[1]
        assert np.array_equal(texture.to_numpy(), image)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_load_texture_array_matches_sources(device_type: spy.DeviceType, tmp_path: Path):
    device = helpers.get_device(type=device_type)
    images = make_random_rgba_images([256] * 12, seed=2)
    # Mix incompressible noise with constant layers so PNG decoding times differ between layers.
    for i in range(0, len(images), 3):
        images[i][:] = i
    paths = []
    for i, image in enumerate(images):
        path = tmp_path / f"layer_{i}.png"
        Bitmap(image).write(path)
        paths.append(path)

    loader = TextureLoader(device)
    texture = loader.load_texture_array(paths)
    assert texture.array_length == len(images)
    for layer, image in enumerate(images):
        assert np.array_equal(texture.to_numpy(layer=layer), image)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_load_textures_propagates_decode_failure(device_type: spy.DeviceType, tmp_path: Path):
    device = helpers.get_device(type=device_type)
    images = make_random_rgba_images([256] * 8, seed=3)
    paths = []
    for i, image in enumerate(images):
        path = tmp_path / f"image_{i}.png"
        Bitmap(image).write(path)
        paths.append(path)
    # A PNG signature followed by garbage passes format detection but fails decoding.
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 16)
    paths.insert(4, corrupt)

    loader = TextureLoader(device)
    with pytest.raises(Exception):
        loader.load_textures(paths)

    # The loader remains usable after a failed batch.
    paths.remove(corrupt)
    textures = loader.load_textures(paths)
    for texture, image in zip(textures, images):
        assert np.array_equal(texture.to_numpy(), image)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_ya_handling_default_expands_to_rgba(device_type: spy.DeviceType):
    """Test that default YA handling expands to RGBA (Y to RGB, A to A)."""
    device = helpers.get_device(type=device_type)

    bitmap = Bitmap(
        pixel_format=PixelFormat.ya,
        component_type=ComponentType.uint8,
        width=32,
        height=16,
    )
    a = np.array(bitmap, copy=False)
    a[:, :, 0] = 100  # Y (luminance)
    a[:, :, 1] = 200  # A (alpha)

    loader = TextureLoader(device)
    options = TextureLoader.Options()
    options.load_as_normalized = True
    options.srgb_mode = spy.SRGBMode.linear
    texture = loader.load_texture(bitmap=bitmap, options=options)

    assert texture.format == Format.rgba8_unorm

    data = texture.to_numpy()
    assert data.shape == (16, 32, 4)
    assert np.allclose(data[:, :, 0], 100, atol=1)  # R = Y
    assert np.allclose(data[:, :, 1], 100, atol=1)  # G = Y
    assert np.allclose(data[:, :, 2], 100, atol=1)  # B = Y
    assert np.allclose(data[:, :, 3], 200, atol=1)  # A = A


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_ya_handling_preserve_as_rg(device_type: spy.DeviceType):
    """Test that preserve_as_rg keeps YA as 2-channel RG (Y to R, A to G)."""
    device = helpers.get_device(type=device_type)

    format_support = device.get_format_support(Format.rg8_unorm)
    if not FormatSupport.shader_load in format_support:
        pytest.skip("RG format not supported")

    bitmap = Bitmap(
        pixel_format=PixelFormat.ya,
        component_type=ComponentType.uint8,
        width=48,
        height=24,
    )
    a = np.array(bitmap, copy=False)
    a[:, :, 0] = 100  # Y (luminance)
    a[:, :, 1] = 200  # A (alpha)

    loader = TextureLoader(device)
    options = TextureLoader.Options()
    options.load_as_normalized = True
    options.srgb_mode = spy.SRGBMode.linear
    options.ya_handling = spy.YAHandling.preserve_as_rg
    texture = loader.load_texture(bitmap=bitmap, options=options)

    assert texture.format == Format.rg8_unorm

    data = texture.to_numpy()
    assert data.shape == (24, 48, 2)
    assert np.allclose(data[:, :, 0], 100, atol=1)  # R = Y
    assert np.allclose(data[:, :, 1], 200, atol=1)  # G = A


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_ya_handling_preserve_as_rg_float32(device_type: spy.DeviceType):
    """Test that preserve_as_rg works with float32 component type."""
    device = helpers.get_device(type=device_type)

    format_support = device.get_format_support(Format.rg32_float)
    if not FormatSupport.shader_load in format_support:
        pytest.skip("RG32 float format not supported")

    bitmap = Bitmap(
        pixel_format=PixelFormat.ya,
        component_type=ComponentType.float32,
        width=64,
        height=32,
    )
    a = np.array(bitmap, copy=False)
    a[:, :, 0] = 0.5  # Y (luminance)
    a[:, :, 1] = 0.8  # A (alpha)

    loader = TextureLoader(device)
    options = TextureLoader.Options()
    options.ya_handling = spy.YAHandling.preserve_as_rg
    texture = loader.load_texture(bitmap=bitmap, options=options)

    assert texture.format == Format.rg32_float

    data = texture.to_numpy()
    assert data.shape == (32, 64, 2)
    assert np.allclose(data[:, :, 0], 0.5, atol=0.01)  # R = Y
    assert np.allclose(data[:, :, 1], 0.8, atol=0.01)  # G = A


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
@pytest.mark.parametrize(
    "pixel_format", [PixelFormat.y, PixelFormat.ya, PixelFormat.rgb, PixelFormat.rgba]
)
@pytest.mark.parametrize("source_srgb", [False, True])
@pytest.mark.parametrize("srgb_mode", list(spy.SRGBMode))
def test_srgb_mode(
    device_type: spy.DeviceType,
    dtype: npt.DTypeLike,
    pixel_format: PixelFormat,
    source_srgb: bool,
    srgb_mode: spy.SRGBMode,
) -> None:
    device = helpers.get_device(type=device_type)
    channels = {PixelFormat.y: 1, PixelFormat.ya: 2, PixelFormat.rgb: 3, PixelFormat.rgba: 4}[
        pixel_format
    ]
    scale = 257 if dtype == np.uint16 else 1 / 255 if dtype == np.float32 else 1
    data = np.full((2, 2, channels), 128 * scale, dtype=dtype)
    if channels in (2, 4):
        data[..., -1] = 64 * scale
    bitmap = Bitmap(
        data.squeeze(-1) if channels == 1 else data,
        pixel_format=pixel_format,
        srgb_gamma=source_srgb,
    )
    options = TextureLoader.Options(
        {
            "srgb_mode": srgb_mode,
            "y_handling": spy.YHandling.expand_to_rgba,
            "generate_mips": True,
        }
    )
    assert options.srgb_mode == srgb_mode
    texture = TextureLoader(device).load_texture(bitmap, options)
    assert bitmap.srgb_gamma is source_srgb
    np.testing.assert_array_equal(np.asarray(bitmap).reshape(data.shape), data)
    expected = np.empty((2, 2, 4), dtype=dtype)
    expected[..., :3] = data[..., :1] if channels <= 2 else data[..., :3]
    expected[..., 3] = data[..., -1] if channels in (2, 4) else 255 * scale
    np.testing.assert_array_equal(texture.to_numpy(), expected)
    srgb = srgb_mode == spy.SRGBMode.srgb or (srgb_mode == spy.SRGBMode.automatic and source_srgb)
    assert texture.format == (
        Format.rgba32_float
        if dtype == np.float32
        else (
            Format.rgba16_unorm
            if dtype == np.uint16
            else Format.rgba8_unorm_srgb if srgb else Format.rgba8_unorm
        )
    )


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
@pytest.mark.parametrize(
    "pixel_format", [PixelFormat.y, PixelFormat.ya, PixelFormat.r, PixelFormat.rg]
)
@pytest.mark.parametrize("srgb_mode", list(spy.SRGBMode))
def test_srgb_mode_preserves_compact_layout(
    device_type: spy.DeviceType,
    pixel_format: PixelFormat,
    srgb_mode: spy.SRGBMode,
) -> None:
    channels = 1 if pixel_format in (PixelFormat.y, PixelFormat.r) else 2
    data = np.full((2, 2, channels), 128, dtype=np.uint8)
    if channels == 2:
        data[..., 1] = 64
    bitmap = Bitmap(
        data.squeeze(-1) if channels == 1 else data,
        pixel_format=pixel_format,
        srgb_gamma=True,
    )
    texture = TextureLoader(helpers.get_device(type=device_type)).load_texture(
        bitmap,
        options={
            "srgb_mode": srgb_mode,
            "y_handling": spy.YHandling.preserve_as_r,
            "ya_handling": spy.YAHandling.preserve_as_rg,
        },
    )
    assert texture.format == (Format.r8_unorm if channels == 1 else Format.rg8_unorm)
    np.testing.assert_array_equal(texture.to_numpy().reshape(data.shape), data)
    assert bitmap.srgb_gamma is True


def test_srgb_mode_options() -> None:
    options = TextureLoader.Options()
    assert options.srgb_mode == spy.SRGBMode.automatic
    options.srgb_mode = spy.SRGBMode.srgb
    assert options.srgb_mode == spy.SRGBMode.srgb
    assert (
        TextureLoader.Options({"srgb_mode": spy.SRGBMode.linear}).srgb_mode == spy.SRGBMode.linear
    )
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        TextureLoader.Options({"load_as_srgb": True})


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
@pytest.mark.parametrize("srgb", [False, True])
def test_max_mip_count_bitmap(device_type: spy.DeviceType, srgb: bool, tmp_path: Path) -> None:
    loader = TextureLoader(helpers.get_device(type=device_type))
    data = np.zeros((8, 20, 4), dtype=np.uint8)
    data[1::2, :, :3] = 255
    data[..., 3] = 64
    bitmap = Bitmap(data, srgb_gamma=True)
    path = tmp_path / "texture.png"
    bitmap.write(path)
    options = TextureLoader.Options(
        {
            "max_mip_count": 3,
            "srgb_mode": spy.SRGBMode.automatic if srgb else spy.SRGBMode.linear,
            "generate_mips": True,
        }
    )
    expected = np.full((2, 5, 4), 188 if srgb else 128, dtype=np.uint8)
    expected[..., 3] = 64
    for source in (path, bitmap):
        texture = loader.load_texture(source, options)
        # Select a fitting mip size; average colors in linear light and alpha linearly.
        assert (texture.width, texture.height, texture.mip_count) == (5, 2, 3)
        np.testing.assert_allclose(texture.to_numpy(), expected, atol=1, rtol=0)
    np.testing.assert_array_equal(np.asarray(bitmap), data)
    assert bitmap.srgb_gamma


def reference_reduce(
    bitmap: Bitmap,
    srgb: bool,
    max_mip_count: int,
    component_type: ComponentType = ComponentType.uint8,
) -> npt.NDArray[Any]:
    """Reduce like the generic loader path: decode to float, 2x box resample, re-quantize per halving."""
    while max(bitmap.width, bitmap.height).bit_length() > max_mip_count:
        bitmap.srgb_gamma = srgb
        source = bitmap.convert(component_type=ComponentType.float32, srgb_gamma=False)
        target = Bitmap(
            source.pixel_format,
            ComponentType.float32,
            max(1, source.width // 2),
            max(1, source.height // 2),
        )
        source.resample(target)
        bitmap = target.convert(component_type=component_type, srgb_gamma=srgb)
    return np.asarray(bitmap)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
@pytest.mark.parametrize("srgb", [False, True])
@pytest.mark.parametrize("channels", [3, 4])
def test_max_mip_count_uint8_matches_reference(
    device_type: spy.DeviceType, srgb: bool, channels: int
) -> None:
    # 48x40 halves exactly to 24x20 and 12x10, then 6x5 has an odd height and reaches 3x2 via the generic path.
    loader = TextureLoader(helpers.get_device(type=device_type))
    data = np.random.default_rng(7).integers(0, 256, size=(40, 48, channels), dtype=np.uint8)
    options = TextureLoader.Options(
        {
            "max_mip_count": 2,
            "srgb_mode": spy.SRGBMode.srgb if srgb else spy.SRGBMode.linear,
            "generate_mips": False,
        }
    )
    texture = loader.load_texture(Bitmap(data, srgb_gamma=srgb), options)
    expected = reference_reduce(Bitmap(data, srgb_gamma=srgb), srgb, 2)
    assert (texture.width, texture.height) == (3, 2)
    # The 8-bit fast path filters with 16-bit linear intermediates, so allow one unit of rounding difference.
    # RGB sources are reduced before being expanded to RGBA, which must not change the result.
    actual = texture.to_numpy()
    diff = np.abs(actual[..., :channels].astype(np.int32) - expected.astype(np.int32))
    assert diff.max() <= 1
    if channels == 3:
        assert np.all(actual[..., 3] == 255)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_max_mip_count_uint16_matches_reference(device_type: spy.DeviceType) -> None:
    # Same reduction chain as the uint8 test; 16-bit textures always reduce in linear space. Kernel accuracy for all
    # channel counts is covered by the C++ tests, RGB also checks the expansion to RGBA after reducing.
    channels = 3
    loader = TextureLoader(helpers.get_device(type=device_type))
    data = np.random.default_rng(8).integers(0, 65536, size=(40, 48, channels), dtype=np.uint16)
    options = TextureLoader.Options({"max_mip_count": 2, "generate_mips": False})
    texture = loader.load_texture(Bitmap(data, srgb_gamma=False), options)
    expected = reference_reduce(Bitmap(data, srgb_gamma=False), False, 2, ComponentType.uint16)
    assert (texture.width, texture.height) == (3, 2)
    actual = texture.to_numpy()
    # Integer averaging may differ from the float reference by one unit at rounding ties.
    diff = np.abs(actual[..., :channels].astype(np.int32) - expected.astype(np.int32))
    assert diff.max() <= 1
    assert np.all(actual[..., 3] == 65535)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_max_mip_count_dds(device_type: spy.DeviceType) -> None:
    loader = TextureLoader(helpers.get_device(type=device_type))
    path = TEST_DDS_DIR / "bc1-unorm.dds"
    original = loader.load_texture(path)
    reduced = loader.load_texture(path, options={"max_mip_count": original.width.bit_length() - 1})
    assert reduced.format == original.format
    assert (reduced.width, reduced.height, reduced.mip_count) == (
        original.width // 2,
        original.height // 2,
        original.mip_count - 1,
    )
    for mip in range(reduced.mip_count):
        np.testing.assert_array_equal(reduced.to_numpy(0, mip), original.to_numpy(0, mip + 1))


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
