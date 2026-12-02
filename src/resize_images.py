import argparse
import json
import math
import sys
from collections import ChainMap
from contextlib import ExitStack
from pathlib import Path
from typing import Optional
from xml.etree import ElementTree

from PIL import ExifTags, Image, ImageOps


IMAGE_FORMATS = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG",
    ".bmp": "BMP",
    ".webp": "WEBP",
}


def positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        number = 0
    if number <= 0:
        raise argparse.ArgumentTypeError("宽度和高度必须为正整数")
    return number


def resize_image(source: Path, destination: Path, size: tuple[int, int]) -> None:
    image_format = IMAGE_FORMATS[source.suffix.lower()]
    with Image.open(source, formats=[image_format]) as original:
        # DJI MPO files open at the primary JPEG, with the preview on a later frame.
        if original.format != "MPO" and getattr(original, "is_animated", False):
            raise ValueError("仅支持静态图片")

        image = ImageOps.exif_transpose(original)
        exif = original.getexif()
        metadata = intrinsics_metadata(exif, image.size, size)
        metadata["image"] = destination.name
        metadata["pose"] = pose_metadata(original, exif)
        if "transparency" in image.info:
            image = image.convert("RGBA")
        elif image.mode == "P":
            image = image.convert("RGB")
        elif image.mode == "1":
            image = image.convert("L")
        resized = image.resize(size, resample=resample)

        options = {"quality": 95} if image_format == "JPEG" else {}
        if icc_profile := image.info.get("icc_profile"):
            options["icc_profile"] = icc_profile

        output = destination.open("xb")
        try:
            with output:
                resized.save(output, format=image_format, **options)
        except BaseException:
            destination.unlink(missing_ok=True)
            raise


def main() -> int:
    parser = argparse.ArgumentParser(
        description="将 JPEG、PNG、BMP 和 WebP 静态图片缩放到指定的像素宽度和高度。"
    )
    parser.add_argument("input", type=Path, help="图片文件或目录（只扫描当前层）")
    parser.add_argument("width", type=positive_int, help="目标宽度（像素）")
    parser.add_argument("height", type=positive_int, help="目标高度（像素）")
    parser.add_argument(
        "-o", "--output-dir", type=Path, help="图片输出目录（默认为图片所在目录下的 output 子目录）"
    )
    parser.add_argument(
        "--resample", type=str.lower, choices=RESAMPLING_FILTERS, default="lanczos",
        help="缩放算法（默认：%(default)s）",
    )
    parser.add_argument(
        "--json-output-dir", type=Path, help="JSON 输出目录（默认为图片输出目录）"
    )
    args = parser.parse_args()

    try:
        if args.input.is_file():
            if args.input.suffix.lower() not in IMAGE_FORMATS:
                parser.error("支持的图片格式为 JPEG、PNG、BMP 和 WebP")
            sources = [args.input]
            input_dir = args.input.parent
        elif args.input.is_dir():
            input_dir = args.input
            sources = sorted(
                entry for entry in input_dir.iterdir()
                if entry.suffix.lower() in IMAGE_FORMATS and entry.is_file()
            )
            if not sources:
                parser.error(f"目录中没有支持的图片：{input_dir}")
        else:
            parser.error(f"找不到输入文件或目录：{args.input}")

        output_dir = args.output_dir or input_dir / "output"
        json_output_dir = args.json_output_dir or output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        json_output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        parser.exit(1, f"无法访问输入或输出目录：{error}\n")

    size = (args.width, args.height)
    resample = RESAMPLING_FILTERS[args.resample]
    failed = False
    for source in sources:
        destination = output_dir / source.name
        try:
            resize_image(source, destination, size)
        except FileExistsError:
            print(f"输出文件已存在：{destination}", file=sys.stderr)
            failed = True
        except (OSError, ValueError, OverflowError, Image.DecompressionBombError) as error:
            print(f"处理失败 {source}：{error}", file=sys.stderr)
            failed = True
        else:
            print(f"{source} -> {destination} ({args.width} × {args.height})")
            if not has_intrinsics:
                print(f"{source} 的 EXIF 缺少可用焦距数据，JSON 内参已标记为空。", file=sys.stderr)

    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
