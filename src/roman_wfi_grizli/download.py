"""Stage public inputs from HTTPS or anonymous S3, independently of extraction."""

from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.parse import quote, urlsplit
from urllib.request import urlopen

from .roman_trace import ABSFLUX_NAMES, REFERENCE_NAMES

CRDS_REFERENCES = "https://roman-crds.stsci.edu/unchecked_get/references/roman"


def download(url, destination, *, overwrite=False):
    """Stream a public object to a local path. Reuse an existing file by default."""
    parts = urlsplit(url)
    if parts.scheme == "s3" and parts.hostname and parts.path.strip("/"):
        url = f"https://{parts.netloc}.s3.amazonaws.com{quote(parts.path, safe='/%')}"
    elif parts.scheme != "https" or not parts.hostname:
        raise ValueError("Use an HTTPS URL or a public s3://bucket/key URI.")

    destination = Path(destination)
    if destination.is_file() and destination.stat().st_size and not overwrite:
        return destination
    destination.parent.mkdir(exist_ok=True, parents=True)
    temporary = None
    try:
        with urlopen(url, timeout=60) as response:
            if response.status != 200:
                raise OSError(f"Expected a complete download for {destination.name}, got HTTP {response.status}.")
            expected = response.headers.get("Content-Length")
            with NamedTemporaryFile(dir=destination.parent, prefix=".download-", delete=False) as out:
                temporary = Path(out.name)
                copyfileobj(response, out, length=1024 * 1024)
                size = out.tell()
            if size == 0 or (expected is not None and int(expected) != size):
                raise OSError(f"Incomplete download for {destination.name}.")
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination


def download_references(element, directory, *, calibrate_flux=False):
    """Get the named commissioning reference files for one Roman disperser."""
    directory = Path(directory)
    names = [REFERENCE_NAMES[element]]
    if calibrate_flux:
        names.append(ABSFLUX_NAMES[element])
    return tuple(download(f"{CRDS_REFERENCES}/{name}", directory / name) for name in names)
