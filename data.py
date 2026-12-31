"""Construct the reference inputs from the GDC files listed in SPOT-CNA-inputs.zip."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import csv
import hashlib
import io
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import threading
import time
from urllib.request import urlopen
from uuid import UUID
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FIT = ROOT / "fit"
WEIGHTS = ROOT / "weights"
FOLDS = tuple(range(5))
SEEDS = (8803, 8881)
CANCERS = "ACC BLCA BRCA CESC CHOL COAD DLBC ESCA GBM HNSC KICH KIRC KIRP LGG LIHC LUAD LUSC MESO OV PAAD PCPG PRAD READ SARC SKCM STAD TGCT THCA THYM UCEC UCS UVM".split()
PANEL_HASH = "4d1b4380aab24208c839ac3bba05b6d99ddc9bb56ba45bd180422b784f3d882d"
HASH = {
    "gdc_files.tsv": "2c6358a2e0807052c2f73b5e6c120e032f7dc11e4723a879a6e6529a6fe36a82",
    "rna.npy": "9cbfa95a04d4794f4fb69d4b1d966ad854e9ec1a0f450e410c0baa5e4ff7817f",
    "dna.npy": "4660ab62b6e4c23094db13d55d9856c4d73e4899f7526d89b9457fcc251cf8a2",
    "layout.npz": "f455c908f68449a2ad0c65b22137863b8be38db6587240aca133dafd0d7241c5",
}
STAR = "RNA"
HEADER = b"GDC_Aliquot\tChromosome\tStart\tEnd\tNum_Probes\tSegment_Mean"
THREAD = threading.local()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_bytes(name, blob):
    require(hashlib.sha256(blob).hexdigest() == HASH[name], f"Checksum mismatch for {name}")
    return blob


@lru_cache(maxsize=1)
def panel():
    blob = (ROOT / "panel.tsv").read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(blob).hexdigest() == PANEL_HASH, "Wrong gene panel.")
    genes = list(csv.DictReader(io.StringIO(blob.decode("utf-8")), delimiter="\t"))
    real = np.zeros((1514, 20), dtype=bool)
    chrom = np.zeros(1514, dtype=np.int16)
    bounds = []
    ids = []
    for r in genes:
        i, j = int(r["segment"]) - 1, int(r["slot"]) - 1
        k = 23 if r["chrom"] == "X" else int(r["chrom"])
        require(not real[i, j] and chrom[i] in (0, k), "Invalid gene slot.")
        real[i, j], chrom[i] = True, k
        bounds.append((k, int(r["lo"]), int(r["hi"])))
        ids.append(r["ensg"])
    require(len(set(ids)) == len(genes) == 30096 and np.all(chrom), "Incomplete panel.")
    return real, chrom, tuple(ids), np.asarray(bounds, dtype=np.int64)


def layout(folder=FIT):
    blob = check_bytes("layout.npz", (folder / "layout.npz").read_bytes())
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        fold = z["fold"]
        cancer = np.asarray([CANCERS.index(label) for label in z["cancer"]], dtype=np.int64)
        order = [z[f"train_{f}"] for f in FOLDS]
    require(cancer.shape == fold.shape == (2532,) and set(fold) == set(FOLDS), "Wrong layout.")
    for f in FOLDS:
        require(np.array_equal(np.sort(order[f]), np.flatnonzero(fold != f)), "Fold overlap.")
    return cancer, fold, order


def array(name, folder=FIT):
    """Validate the training data and its order before opening a read-only memory map."""
    if name not in ("rna.npy", "dna.npy"):
        raise ValueError("Unknown array.")
    digest = hashlib.sha256()
    with (folder / name).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    require(digest.hexdigest() == HASH[name], f"Checksum failed for {name}")
    return np.load(folder / name, allow_pickle=False, mmap_mode="r")


def sources(archive):
    with ZipFile(archive) as z:
        index = check_bytes("gdc_files.tsv", z.read("gdc_files.tsv"))
        splits = check_bytes("layout.npz", z.read("layout.npz"))
    table = list(csv.DictReader(io.StringIO(index.decode("utf-8")), delimiter="\t"))
    require(len({r["file_id"] for r in table}) == len(table), "Repeated GDC file.")
    require(Counter(r["assay"] for r in table) == {"RNA": 2532, "DNA": 2532, "DNA_extra": 14},
            "Unexpected source counts.")
    groups = defaultdict(list)
    for record in table:
        require(str(UUID(record["file_id"])) == record["file_id"], "Invalid GDC file ID.")
        groups[int(record["row"])].append(record)
    require(set(groups) == set(range(2532)), "Unexpected row numbers.")
    for i in range(2532):
        tags = [r["assay"] for r in groups[i]]
        require(tags[:2] == ["RNA", "DNA"] and all(v == "DNA_extra" for v in tags[2:]),
                "Wrong pairing or order.")
    return [groups[i] for i in range(2532)], splits


def verify_bytes(blob, record):
    require(len(blob) == int(record["bytes"]), "Unexpected file length.")
    require(hashlib.sha256(blob).hexdigest() == record["sha256"], "Source SHA-256 mismatch.")
    require(hashlib.md5(blob).hexdigest() == record["md5"], "Source MD5 mismatch.")
    return blob


def get_file(record, cache, download):
    """Never replace a file or silently switch to a different GDC release."""
    uid = record["file_id"]
    suffix = ".tsv" if record["assay"] == STAR else ".txt"
    p = cache / (uid + suffix)
    if p.is_file():
        return verify_bytes(p.read_bytes(), record)
    if not download:
        raise FileNotFoundError(f"Missing {p}. Use --download to request public GDC files.")
    cache.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            with urlopen("https://api.gdc.cancer.gov/data/" + uid, timeout=120) as f:
                data = verify_bytes(f.read(int(record["bytes"]) + 1), record)
            break
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** (attempt + 1))
    temporary = p.with_suffix(p.suffix + ".part")
    temporary.write_bytes(data)
    temporary.replace(p)
    return data


def expression(blob, ensg, real):
    tab = pd.read_csv(io.BytesIO(blob), sep="\t", comment="#", usecols=["gene_id", "tpm_unstranded"],
                      float_precision="round_trip")
    names = tab["gene_id"].to_numpy()
    if (not hasattr(THREAD, "names") or THREAD.ensg != ensg
            or not np.array_equal(THREAD.names, names)):
        pairs = [(v.split(".")[0], i) for i, v in enumerate(names)
                 if v.startswith("ENSG") and "_PAR_Y" not in v]
        lookup = dict(pairs)
        require(len(lookup) == len(pairs), "Ambiguous stable gene ID.")
        require(not set(ensg).difference(lookup), "Required panel genes absent.")
        THREAD.take = np.asarray([lookup[k] for k in ensg])
        THREAD.names, THREAD.ensg = names, ensg
    tpm = tab["tpm_unstranded"].to_numpy(dtype=np.float64)[THREAD.take]
    require(np.isfinite(tpm).all() and np.all(tpm >= 0), "Invalid STAR value.")
    out = np.zeros(real.shape, dtype=np.float32)
    out[real] = np.log2(tpm + 1.0)
    return out


def cbs(blob):
    lines = blob.splitlines()
    require(len(lines) > 1 and lines[0] == HEADER, "Unexpected SNP6 file header.")
    who = lines[1].split(b"\t", 1)[0]
    records = []
    for row in lines[1:]:
        owner, chrom, left, right, probes, value = row.split(b"\t")
        require(owner == who and re.fullmatch(rb"-?\d+(?:\.\d{1,4})?", value),
                "Mixed source or unexpected precision.")
        code = chrom.removeprefix(b"chr")
        number = {b"X": 23, b"Y": 24}.get(code)
        number = int(code) if number is None else number
        start, end = int(left), int(right)
        require(1 <= number <= 24 and 0 < start <= end and int(probes) >= 0, "Invalid segment.")
        whole, _, frac = value.lstrip(b"-").partition(b".")
        scale = (int(whole) * 10000 + int(frac.ljust(4, b"0"))) * (-1 if value.startswith(b"-") else 1)
        records.append((number, start, end, scale))
    z = np.array(records, dtype=np.int64)
    require(np.array_equal(np.lexsort((z[:, 2], z[:, 1], z[:, 0])), np.arange(len(z))),
            "Unsorted SNP6 segments.")
    require(((z[:-1, 0] != z[1:, 0]) | (z[:-1, 2] <= z[1:, 1])).all(), "Conflicting segments.")
    return z


def assign(z, bounds):
    """One-based closed intervals. Assign only one fully containing segment."""
    support = np.zeros(len(bounds), dtype=bool)
    value = np.zeros(len(bounds), dtype=np.int64)
    for chrom in range(1, 24):
        indices = np.flatnonzero(bounds[:, 0] == chrom)
        segments = z[z[:, 0] == chrom]
        if not len(segments):
            continue
        left = np.searchsorted(segments[:, 2], bounds[indices, 2], side="left")
        stop = np.searchsorted(segments[:, 1], bounds[indices, 1], side="right")
        unique = (stop - left) == 1
        support[indices[unique]] = True
        value[indices[unique]] = segments[left[unique], 3]
    return value, support


def aggregate(files, bounds, real):
    # The indexed source files have at most four decimal digits. Integer sixths
    # preserve the gene mean before the final equal-gene mean in each bin.
    sums = np.zeros(len(bounds), dtype=np.int64)
    num = np.zeros(len(bounds), dtype=np.int64)
    for data in files:
        values, valid = assign(cbs(data), bounds)
        sums += values
        num += valid
    keep = num > 0
    require(np.all(6 % num[keep] == 0), "Unexpected aliquot count.")
    slots = np.zeros(real.shape, dtype=np.int64)
    slots[real] = sums * (6 // np.maximum(num, 1))
    mask = np.zeros(real.shape, dtype=bool)
    mask[real] = keep
    n = mask.sum(axis=1)
    return np.divide(slots.sum(axis=1), 60000. * n, out=np.full(len(real), np.nan), where=n > 0)


def rebuild(archive, output, read, workers):
    groups, splits = sources(archive)
    real, _, ensg, bounds = panel()
    require(not output.exists(), "Use a new output directory. Existing inputs are never overwritten.")
    x = np.zeros((len(groups), *real.shape), dtype=np.float32)
    y = np.full((len(groups), len(real)), np.nan, dtype=np.float64)

    def one(i):
        files = groups[i]
        x[i] = expression(read(files[0]), ensg, real)
        y[i] = aggregate((read(q) for q in files[1:]), bounds, real)
        return i

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index in pool.map(one, range(len(groups))):
            if (index + 1) % 250 == 0 or index + 1 == len(groups):
                print(f"Verified and reconstructed {index + 1}/{len(groups)} rows", flush=True)
    # Publish the directory only once all three files have passed validation.
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        ready = Path(tmp) / "fit"
        ready.mkdir()
        for filename, tensor in (("rna.npy", x), ("dna.npy", y)):
            with (ready / filename).open("xb") as f:
                np.save(f, tensor, allow_pickle=False)
        (ready / "layout.npz").write_bytes(splits)
        layout(ready)
        array("rna.npy", ready)
        array("dna.npy", ready)
        ready.rename(output)
    print("Reference RNA, DNA and row order verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "SPOT-CNA-inputs.zip")
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument("--download", action="store_true", help="Download missing GDC files (10.85 GB).")
    args = parser.parse_args()
    rebuild(args.archive, FIT, lambda row: get_file(row, args.cache, args.download), args.workers)
