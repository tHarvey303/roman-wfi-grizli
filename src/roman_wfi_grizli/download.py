"""Stage public inputs from HTTPS or anonymous S3, independently of extraction."""

from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.parse import quote, urlsplit
from urllib.request import urlopen

from . import gdps
from .roman_trace import _reference_names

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


def download_references(element, directory, *, calibrate_flux=False, optmodel=None):
    """Stage the default reference pair or select 'gdps' or 'ctx0001'.

    G150 defaults to local copies of the GDPS model and CRDS science response.
    The ctx0001 commissioning files, including P127, are retrieved from CRDS.
    """
    directory = Path(directory)
    model, response = _reference_names(element, optmodel)
    names = (model, response) if calibrate_flux else (model,)
    if model == gdps.OPTMODEL:
        directory.mkdir(parents=True, exist_ok=True)
        paths = tuple(directory / name for name in names)
        for path in paths:
            data = (Path(__file__).with_name("references") / path.name).read_bytes()
            if path.exists():
                if path.read_bytes() != data:
                    raise FileExistsError(f"{path} differs from the bundled reference file.")
            else:
                with path.open("xb") as out:
                    out.write(data)
        return paths
    return tuple(download(f"{CRDS_REFERENCES}/{name}", directory / name) for name in names)
