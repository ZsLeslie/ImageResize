import argparse
import json
import math
import subprocess
from functools import lru_cache
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory

import cv2
import numpy as np


DEWARP_FLAG_TAG = "XMP-drone-dji:DewarpFlag"
CALIBRATION_TAGS = (
    ("XMP-drone-dji:DewarpDataK6", 12),
    ("XMP-drone-dji:DewarpData", 9),
)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def read_dji_xmp(exiftool, image_paths):
    args = ["-j", "-G1", "-n", f"-{DEWARP_FLAG_TAG}"]
    args.extend(f"-{tag}" for tag, _ in CALIBRATION_TAGS)
    args.extend(path.as_posix() for path in image_paths)
    result = subprocess.run(
        [exiftool, "-charset", "filename=UTF8", "-@", "-"],
        input="\n".join(args) + "\n",
        encoding="utf-8",
        capture_output=True,
    )
    # ExifTool can report an error for one file and still return the other files' tags.
    try:
        records = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise SystemExit(f"Failed to read DJI XMP ({result.stderr.strip() or error})") from error
    return {Path(record["SourceFile"]).name: record for record in records}


def read_calibration(metadata):
    for tag, field_count in CALIBRATION_TAGS:
        raw_value = metadata.get(tag)
        if not isinstance(raw_value, str):
            continue
        # The calibration date, when present, precedes the semicolon.
        _, _, raw_numbers = raw_value.rpartition(";")
        try:
            values = tuple(float(value) for value in raw_numbers.split(","))
        except ValueError:
            continue
        if len(values) == field_count and min(values[:2]) > 0 and all(map(math.isfinite, values)):
            return values
    return None


@lru_cache(maxsize=1)
def undistort_maps(image_size, calibration):
    width, height = image_size
    fx, fy, cx_offset, cy_offset = calibration[:4]
    K = np.array([
        [fx, 0.0, width / 2.0 + cx_offset],
        [0.0, fy, height / 2.0 + cy_offset],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    # DJI and OpenCV use k1, k2, p1, p2, k3, followed by k4, k5, k6 when present.
    D = np.array(calibration[4:], dtype=np.float64)
    new_K = K.copy()

    print("Original K:")
    print(K)
    print("\nDistortion D:")
    print(D)
    print("\nUndistorted image K:")
    print(new_K)

    return cv2.initUndistortRectifyMap(K, D, None, new_K, image_size, cv2.CV_16SC2)


def undistort_image(exiftool, image_path, metadata, output_path):
    if metadata.get(DEWARP_FLAG_TAG) in (1, "1"):
        print(f"[WARNING] Skip {image_path.name} (DJI XMP indicates the image is already dewarped)")
        return False
    calibration = read_calibration(metadata)
    if calibration is None:
        reason = metadata.get("ExifTool:Error") or "missing or invalid DJI XMP calibration"
        print(f"[WARNING] Skip {image_path.name} ({reason})")
        return False

    # 按相机标定使用的像素方向处理，显示方向由输出 EXIF 保留。
    # 通过 Path 读写文件，使 OpenCV 能处理 Windows 下的中文路径。
    try:
        image_bytes = image_path.read_bytes()
    except OSError:
        image_bytes = b""
    image = None
    if image_bytes:
        image = cv2.imdecode(
            np.frombuffer(image_bytes, dtype=np.uint8),
            cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
        )

    if image is None:
        print(f"[WARNING] Failed to read: {image_path}")
        return False

    h, w = image.shape[:2]
    map1, map2 = undistort_maps((w, h), calibration)
    undistorted = cv2.remap(
        image,
        map1,
        map2,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT
    )

    extension = image_path.suffix.lower()
    write_params = []
    if extension in {".jpg", ".jpeg"}:
        write_params = [cv2.IMWRITE_JPEG_QUALITY, 98]

    # 先保存到临时文件，写入元数据成功后再替换正式输出。
    with TemporaryDirectory(dir=output_path.parent) as temp_dir:
        temp_path = Path(temp_dir) / f"image{extension}"
        success, encoded = cv2.imencode(extension, undistorted, write_params)
        if not success:
            raise OSError(f"Failed to write image: {output_path}")
        temp_path.write_bytes(encoded.tobytes())

        # 按块复制 EXIF 和 XMP，保留 DJI 自定义字段。标定标签记录原始拍摄参数。
        exif_args = (
            "-q",
            "-overwrite_original",
            "-TagsFromFile",
            image_path.as_posix(),
            "-EXIF",
            "-XMP",
            temp_path.as_posix(),
        )
        subprocess.run(
            [exiftool, "-charset", "filename=UTF8", "-@", "-"],
            input="\n".join(exif_args) + "\n",
            encoding="utf-8",
            check=True,
        )
        temp_path.replace(output_path)
    return True


def main():
    parser = argparse.ArgumentParser(description="根据 DJI XMP 标定参数对图像去畸变。")
    parser.add_argument(
        "-i", "--input", type=Path, default=Path("images"),
        help="原始图像文件或目录（目录只扫描当前层，默认 %(default)s）",
    )
    parser.add_argument(
        "-o", "--output-dir", type=Path, default=Path("images_undistorted"),
        help="去畸变图像的输出目录（默认 %(default)s）",
    )
    args = parser.parse_args()

    input_path = args.input.absolute()
    output_dir = args.output_dir.resolve()
    if input_path.is_file():
        if input_path.suffix.lower() not in IMAGE_EXTENSIONS:
            parser.error("仅支持 JPEG 和 PNG 图像")
        input_dir = input_path.parent
        image_paths = [input_path]
    elif input_path.is_dir():
        input_dir = input_path
        image_paths = sorted(
            path for path in input_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    else:
        parser.error(f"找不到原始图像文件或目录：{input_path}")

    output_paths = [output_dir / path.name for path in image_paths]
    if output_dir == input_dir.resolve() or not set(output_paths).isdisjoint(
        path.resolve() for path in image_paths
    ):
        parser.error("输出目录必须与原始图像所在目录不同，以免覆盖原图")

    exiftool = which("exiftool")
    if exiftool is None:
        raise SystemExit("ExifTool was not found. Add exiftool to PATH and try again.")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nFound {len(image_paths)} images")
    xmp_by_image = read_dji_xmp(exiftool, image_paths) if image_paths else {}
    for index, (image_path, output_path) in enumerate(zip(image_paths, output_paths), start=1):
        metadata = xmp_by_image.get(image_path.name, {})
        if undistort_image(exiftool, image_path, metadata, output_path):
            print(f"[{index:4d}/{len(image_paths):4d}] {image_path.name} -> {output_path}")

    print("\nFinished.")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
