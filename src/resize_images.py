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
RESAMPLING_FILTERS = {
    "bilinear": Image.Resampling.BILINEAR,
    "lanczos": Image.Resampling.LANCZOS,
}
MILLIMETRES_PER_EXIF_UNIT = {2: 25.4, 3: 10.0}
WGS84_SEMI_MAJOR_AXIS_M = 6378137.0
WGS84_FLATTENING = 1 / 298.257223563
DJI_XMP_NAMESPACE = "{http://www.dji.com/drone-dji/1.0/}"
JPEG_XMP_PREFIX = b"http://ns.adobe.com/xap/1.0/\x00"
EXIF_CAMERA_ROTATION_DEG = {3: 180, 4: 180, 5: -90, 6: -90, 7: 90, 8: 90}
PinholeCalibration = tuple[int, int, float, float, float, float]


def positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        number = 0
    if number <= 0:
        raise argparse.ArgumentTypeError("宽度和高度必须为正整数")
    return number


def finite_number(value) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError, ZeroDivisionError):
        return None
    return number if math.isfinite(number) else None


def positive_exif_number(value) -> Optional[float]:
    number = finite_number(value)
    return number if number is not None and number > 0 else None


def pixel_focal_lengths(
    exif: Image.Exif, oriented_size: tuple[int, int]
) -> Optional[tuple[float, float, str]]:
    tags = ExifTags.Base
    try:
        exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
    except (OSError, ValueError, OverflowError):
        exif_ifd = {}
    fields = ChainMap(exif_ifd, exif)

    focal_mm = positive_exif_number(fields.get(tags.FocalLength))
    resolution_x = positive_exif_number(fields.get(tags.FocalPlaneXResolution))
    resolution_y = positive_exif_number(fields.get(tags.FocalPlaneYResolution))
    unit = positive_exif_number(fields.get(tags.FocalPlaneResolutionUnit, 2))
    mm_per_unit = MILLIMETRES_PER_EXIF_UNIT.get(unit)
    if focal_mm and resolution_x and resolution_y and mm_per_unit:
        fx = focal_mm * resolution_x / mm_per_unit
        fy = focal_mm * resolution_y / mm_per_unit
        if math.isfinite(fx) and math.isfinite(fy):
            if exif.get(tags.Orientation) in (5, 6, 7, 8):
                fx, fy = fy, fx
            return fx, fy, "exif_focal_plane_resolution"

    if equivalent_mm := positive_exif_number(fields.get(tags.FocalLengthIn35mmFilm)):
        # Match the diagonal field of view of a 36 × 24 mm frame, assuming square pixels.
        focal_pixels = equivalent_mm * (math.hypot(*oriented_size) / math.hypot(36, 24))
        if math.isfinite(focal_pixels):
            return focal_pixels, focal_pixels, "exif_35mm_equivalent_estimate"
    return None


def dji_pinhole_calibration(
    dji: dict, oriented_size: tuple[int, int], orientation: int
) -> Optional[PinholeCalibration]:
    for tag, field_count in (("dewarpdatak6", 12), ("dewarpdata", 9)):
        raw_data = dji.get(tag)
        if not raw_data:
            continue
        try:
            values = tuple(float(value) for value in raw_data.rpartition(";")[2].split(","))
        except ValueError:
            continue
        if len(values) == field_count and min(values[:2]) > 0 and all(map(math.isfinite, values)):
            break
    else:
        return None

    fx, fy, cx_offset, cy_offset = values[:4]
    swap_axes = orientation in (5, 6, 7, 8)
    width, height = oriented_size[::-1] if swap_axes else oriented_size
    # The dewarping script uses OpenCV pixel centers. Export COLMAP corner coordinates.
    cx, cy = width / 2.0 + cx_offset + 0.5, height / 2.0 + cy_offset + 0.5
    if orientation in (2, 3, 7, 8):
        cx = width - cx
    if orientation in (3, 4, 6, 7):
        cy = height - cy
    if swap_axes:
        fx, fy, cx, cy = fy, fx, cy, cx
    return (*oriented_size, fx, fy, cx, cy)


def intrinsics_metadata(
    exif: Image.Exif,
    oriented_size: tuple[int, int],
    output_size: tuple[int, int],
    calibrated_intrinsics: Optional[PinholeCalibration] = None,
    *,
    dji: Optional[dict] = None,
) -> dict:
    source_width, source_height = oriented_size
    width, height = output_size
    scale_x = width / source_width
    scale_y = height / source_height
    calibration_source = "user_calibration"
    if calibrated_intrinsics is None and dji:
        orientation = exif.get(ExifTags.Base.Orientation, 1)
        calibrated_intrinsics = dji_pinhole_calibration(dji, oriented_size, orientation)
        calibration_source = "dji_xmp_dewarp_data"

    if calibrated_intrinsics is not None:
        ref_width, ref_height, ref_fx, ref_fy, ref_cx, ref_cy = calibrated_intrinsics
        ref_scale_x, ref_scale_y = width / ref_width, height / ref_height
        values = (ref_fx * ref_scale_x, ref_fy * ref_scale_y,
                  ref_cx * ref_scale_x, ref_cy * ref_scale_y)
        focal_length_source = principal_point_source = calibration_source
    elif focal_lengths := pixel_focal_lengths(exif, oriented_size):
        source_fx, source_fy, focal_length_source = focal_lengths
        # The origin is the image corner, so the first pixel is centered at (0.5, 0.5).
        values = (source_fx * scale_x, source_fy * scale_y, width / 2.0, height / 2.0)
        principal_point_source = "image_center"
    else:
        values = None

    intrinsics = None
    if values is not None:
        fx, fy, cx, cy = values
        intrinsics = {
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
            "K": [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            "focal_length_source": focal_length_source,
            "principal_point_source": principal_point_source,
            "coordinate_origin": "top_left_image_corner",
        }

    return {
        "oriented_source_size": {"width": source_width, "height": source_height},
        "output_size": {"width": width, "height": height},
        "scale": {"x": scale_x, "y": scale_y},
        "intrinsics": intrinsics,
    }


def read_dji_xmp(image: Image.Image) -> dict:
    packet = image.info.get("xmp") or image.info.get("XML:com.adobe.xmp")
    if not packet:
        # Older Pillow releases expose JPEG XMP through the APP1 segments.
        packet = next(
            (data[len(JPEG_XMP_PREFIX):] for marker, data in getattr(image, "applist", ())
             if marker == "APP1" and data.startswith(JPEG_XMP_PREFIX)),
            None,
        )
    if not packet:
        return {}

    try:
        root = ElementTree.fromstring(packet)
    except (ElementTree.ParseError, LookupError, ValueError):
        return {}

    fields = {}
    for element in root.iter():
        for name, value in element.attrib.items():
            if name.startswith(DJI_XMP_NAMESPACE):
                fields[name[len(DJI_XMP_NAMESPACE):].lower()] = value
        if element.tag.startswith(DJI_XMP_NAMESPACE) and element.text:
            fields[element.tag[len(DJI_XMP_NAMESPACE):].lower()] = element.text
    return fields


def exif_gps_coordinate(parts, reference, directions: tuple[str, str]) -> Optional[float]:
    if isinstance(reference, str):
        reference = reference.strip("\x00 ").upper()
    if not isinstance(parts, (list, tuple)) or len(parts) != 3 or reference not in directions:
        return None
    degrees, minutes, seconds = map(finite_number, parts)
    if any(part is None or part < 0 for part in (degrees, minutes, seconds)):
        return None
    if minutes >= 60 or seconds >= 60:
        return None
    decimal = degrees + minutes / 60 + seconds / 3600
    return -decimal if reference == directions[1] else decimal


def geodetic_position(dji: dict, exif: Image.Exif) -> Optional[tuple[float, float, float, str]]:
    height = finite_number(dji.get("absolutealtitude"))
    if height is None:
        return None

    try:
        gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
    except (OSError, ValueError, OverflowError):
        gps = {}
    tags = ExifTags.GPS
    datum = gps.get(tags.GPSMapDatum) or ""
    datum = str(datum).strip("\x00 ").upper().replace("-", "").replace(" ", "")
    if datum and datum != "WGS84":
        return None

    latitude = finite_number(dji.get("gpslatitude"))
    longitude = finite_number(dji.get("gpslongitude") or dji.get("gpslongtitude"))
    if latitude is not None and longitude is not None and abs(latitude) <= 90 and abs(longitude) <= 180:
        return latitude, longitude, height, "dji_xmp"

    if datum == "WGS84":
        latitude = exif_gps_coordinate(gps.get(tags.GPSLatitude), gps.get(tags.GPSLatitudeRef), ("N", "S"))
        longitude = exif_gps_coordinate(gps.get(tags.GPSLongitude), gps.get(tags.GPSLongitudeRef), ("E", "W"))
        if latitude is not None and longitude is not None and abs(latitude) <= 90 and abs(longitude) <= 180:
            return latitude, longitude, height, "exif_gps_and_dji_xmp_height"
    return None


def camera_to_ecef(
    position: tuple[float, float, float], angles: tuple[float, float, float], orientation: int
) -> list[list[float]]:
    latitude, longitude = map(math.radians, position[:2])
    height = position[2]
    sin_lat, cos_lat = math.sin(latitude), math.cos(latitude)
    sin_lon, cos_lon = math.sin(longitude), math.cos(longitude)
    eccentricity_squared = WGS84_FLATTENING * (2 - WGS84_FLATTENING)
    radius = WGS84_SEMI_MAJOR_AXIS_M / math.sqrt(1 - eccentricity_squared * sin_lat**2)
    ecef_position = (
        (radius + height) * cos_lat * cos_lon,
        (radius + height) * cos_lat * sin_lon,
        (radius * (1 - eccentricity_squared) + height) * sin_lat,
    )
    ned_to_ecef = (
        (-sin_lat * cos_lon, -sin_lon, -cos_lat * cos_lon),
        (-sin_lat * sin_lon, cos_lon, -cos_lat * sin_lon),
        (cos_lat, 0.0, -sin_lat),
    )

    yaw, pitch, roll = map(math.radians, angles)
    sin_yaw, cos_yaw = math.sin(yaw), math.cos(yaw)
    sin_pitch, cos_pitch = math.sin(pitch), math.cos(pitch)
    sin_roll, cos_roll = math.sin(roll), math.cos(roll)
    # Rz(yaw) Ry(pitch) Rx(roll), with columns reordered to OpenCV right/down/forward.
    camera_to_ned = (
        (cos_yaw * sin_pitch * sin_roll - sin_yaw * cos_roll,
         cos_yaw * sin_pitch * cos_roll + sin_yaw * sin_roll, cos_yaw * cos_pitch),
        (sin_yaw * sin_pitch * sin_roll + cos_yaw * cos_roll,
         sin_yaw * sin_pitch * cos_roll - cos_yaw * sin_roll, sin_yaw * cos_pitch),
        (cos_pitch * sin_roll, cos_pitch * cos_roll, -sin_pitch),
    )
    camera_axes_ned = tuple(zip(*camera_to_ned))
    image_rotation = math.radians(EXIF_CAMERA_ROTATION_DEG.get(orientation, 0))
    sin_image, cos_image = math.sin(image_rotation), math.cos(image_rotation)

    transform = []
    for ned_row, translation in zip(ned_to_ecef, ecef_position):
        right, down, forward = (sum(a * b for a, b in zip(ned_row, axis)) for axis in camera_axes_ned)
        # Apply the proper rotation of the output pixel axes. Mirroring is reported separately.
        transform.append([
            right * cos_image + down * sin_image,
            down * cos_image - right * sin_image,
            forward,
            translation,
        ])
    transform.append([0.0, 0.0, 0.0, 1.0])
    return transform


def pose_metadata(image: Image.Image, exif: Image.Exif, *, dji: Optional[dict] = None) -> Optional[dict]:
    if dji is None:
        dji = read_dji_xmp(image)
    yaw = finite_number(dji.get("gimbalyawdegree"))
    pitch = finite_number(dji.get("gimbalpitchdegree"))
    roll = finite_number(dji.get("gimbalrolldegree"))
    if yaw is None or pitch is None or roll is None:
        return None
    position = geodetic_position(dji, exif)
    if position is None:
        return None

    latitude, longitude, height, position_source = position
    orientation = exif.get(ExifTags.Base.Orientation, 1)
    transform = camera_to_ecef((latitude, longitude, height), (yaw, pitch, roll), orientation)
    return {
        "geodetic_crs": "EPSG:4979",
        "ecef_crs": "EPSG:4978",
        "geodetic": {"latitude_deg": latitude, "longitude_deg": longitude, "ellipsoid_height_m": height},
        "ecef_position_m": [row[3] for row in transform[:3]],
        "position_source": position_source,
        "gimbal_angles_ned_zyx_deg": {"yaw": yaw, "pitch": pitch, "roll": roll},
        "camera_axes": "opencv_x_right_y_down_z_forward",
        "image_mirrored_x_relative_to_pose": orientation in (2, 4, 5, 7),
        "camera_to_ecef": transform,
    }


def resize_image(
    source: Path,
    destination: Path,
    size: tuple[int, int],
    *,
    resample: Image.Resampling = Image.Resampling.LANCZOS,
    json_output_dir: Optional[Path] = None,
    calibrated_intrinsics: Optional[PinholeCalibration] = None,
) -> bool:
    image_format = IMAGE_FORMATS[source.suffix.lower()]
    with Image.open(source, formats=[image_format]) as original:
        # DJI MPO files open at the primary JPEG, with the preview on a later frame.
        if original.format != "MPO" and getattr(original, "is_animated", False):
            raise ValueError("仅支持静态图片")

        image = ImageOps.exif_transpose(original)
        exif = original.getexif()
        dji = read_dji_xmp(original)
        metadata = intrinsics_metadata(exif, image.size, size, calibrated_intrinsics, dji=dji)
        metadata["image"] = destination.name
        metadata["pose"] = pose_metadata(original, exif, dji=dji)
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

        json_path = (json_output_dir or destination.parent) / f"{destination.stem}.json"
        with ExitStack() as rollback:
            with destination.open("xb") as output:
                rollback.callback(destination.unlink, missing_ok=True)
                with json_path.open("x", encoding="utf-8") as metadata_file:
                    rollback.callback(json_path.unlink, missing_ok=True)
                    resized.save(output, format=image_format, **options)
                    json.dump(metadata, metadata_file, ensure_ascii=False, allow_nan=False, indent=2)
                    metadata_file.write("\n")
            rollback.pop_all()

    return metadata["intrinsics"] is not None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="缩放 JPEG、PNG、BMP 和 WebP 图片，并将相机内参和 WGS84 位姿保存到 JSON 文件。",
        epilog="输出图片保留原始文件名（含扩展名），对应的 JSON 文件使用图片主文件名加 .json。",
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
    parser.add_argument(
        "--calibrated-intrinsics", nargs=6, type=float,
        metavar=("REF_WIDTH", "REF_HEIGHT", "FX", "FY", "CX", "CY"),
        help="已有 PINHOLE 内参的参考尺寸和参数（COLMAP 像素坐标），用于与标定几何一致的图像",
    )
    args = parser.parse_args()

    calibrated_intrinsics = None
    if args.calibrated_intrinsics is not None:
        ref_width, ref_height, fx, fy, cx, cy = args.calibrated_intrinsics
        if not (
            all(map(math.isfinite, args.calibrated_intrinsics))
            and ref_width.is_integer() and ref_height.is_integer()
            and min(ref_width, ref_height, fx, fy) > 0
        ):
            parser.error("--calibrated-intrinsics 要求参考尺寸为正整数，焦距为有限正数，主点为有限数值")
        calibrated_intrinsics = (int(ref_width), int(ref_height), fx, fy, cx, cy)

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
            has_intrinsics = resize_image(
                source, destination, size, resample=resample, json_output_dir=json_output_dir,
                calibrated_intrinsics=calibrated_intrinsics,
            )
        except FileExistsError as error:
            print(f"输出文件已存在（{error.filename}）", file=sys.stderr)
            failed = True
        except (OSError, ValueError, OverflowError, Image.DecompressionBombError) as error:
            print(f"处理失败 {source}：{error}", file=sys.stderr)
            failed = True
        else:
            print(f"{source} -> {destination} ({args.width} × {args.height})")
            if not has_intrinsics:
                print(f"{source} 缺少可用的 DJI 标定和 EXIF 焦距数据，JSON 内参已标记为空。", file=sys.stderr)

    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
