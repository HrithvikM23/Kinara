"""Build or verify the installable Blender add-on without importing bpy."""

import argparse
import io
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the archive matches its sources")
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    addon = base / "kinara_stream"
    destination = base / "kinara_stream.zip"
    sources = {f"{addon.name}/{p.name}": p.read_bytes() for p in sorted(addon.glob("*.py"))}

    if args.check:
        with ZipFile(destination) as archive:
            if sorted(archive.namelist()) != list(sources) or any(
                archive.read(name) != data for name, data in sources.items()
            ):
                parser.exit(1, "Blender add-on archive does not match source; run without --check.\n")
        return

    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, data in sources.items():
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    destination.write_bytes(buffer.getvalue())


if __name__ == "__main__":
    main()
