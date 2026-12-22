"""Fetch only the small original UCI pen-trajectory archives, with provenance."""

import urllib.request
import zipfile

from common import ROOT, save_json, sha

SOURCES = {
    "pendigits": "https://archive.ics.uci.edu/static/public/81/pen+based+recognition+of+handwritten+digits.zip",
    "uji": "https://archive.ics.uci.edu/static/public/177/uji+pen+characters+version+2.zip",
}


def main():
    folder = ROOT / "sources"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, url in SOURCES.items():
        archive = folder / (name + ".zip")
        if not archive.exists():
            with (
                urllib.request.urlopen(url, timeout=60) as response,
                archive.open("wb") as target,
            ):
                while chunk := response.read(1024 * 1024):
                    target.write(chunk)
        output = folder / name
        output.mkdir(exist_ok=True)
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                path = output / member.filename
                if not path.resolve().is_relative_to(output.resolve()):
                    raise ValueError("unsafe archive path")
            z.extractall(output)
        manifest[name] = {
            "url": url,
            "sha256": sha(archive),
            "license": "CC BY 4.0, per UCI dataset page",
        }
        print(
            name,
            [str(p.relative_to(output)) for p in output.rglob("*") if p.is_file()],
            flush=True,
        )
    save_json(folder / "provenance.json", manifest)


if __name__ == "__main__":
    main()
