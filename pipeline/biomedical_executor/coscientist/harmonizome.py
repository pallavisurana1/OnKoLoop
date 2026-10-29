"""Versioned, local Harmonizome gene--attribute context for OnKoLoop.

Harmonizome is a *prior/context* layer.  Its processed associations can improve concept
coverage, gene prioritisation, and requirements planning, but they are not automatically
independent statistical validation.  Runtime access is offline and read-only; downloads happen
only through the explicit ``build`` or ``mirror`` CLI.

One explicit exception: when ``BIOEXEC_HARMONIZOME_ONLINE=1`` is set, a run may fall back to
the public Harmonizome REST API for genes the local index cannot answer (index missing, or
zero associations even without the concept filter).  Online rows are bounded, clearly labeled
``origin=harmonizome_api`` / ``evidence_role=online_context``, and recorded with the accessed
URL and UTC timestamp so provenance stays intact.  The flag defaults to off to preserve the
local-first, sovereign execution model.
"""
from __future__ import annotations

import argparse
import csv
import concurrent.futures
import gzip
import hashlib
import html.parser
import json
import os
import re
import shutil
import sqlite3
import tempfile
import time
import urllib.request
import urllib.parse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional


@dataclass(frozen=True)
class DatasetSpec:
    id: str
    name: str
    path: str
    category: str
    attribute_type: str
    evidence_role: str
    independence_group: str
    page_href: str = ""
    edge_href: str = ""

    @property
    def page_url(self) -> str:
        if self.page_href:
            return self.page_href
        slug = self.name.replace(" ", "+")
        return f"https://maayanlab.cloud/Harmonizome/dataset/{slug}"

    @property
    def source_url(self) -> str:
        if self.edge_href:
            return self.edge_href
        return ("https://maayanlab.cloud/static/hdfs/harmonizome/data/"
                f"{self.path}/gene_attribute_edges.txt.gz")


DATASETS: dict[str, DatasetSpec] = {
    "reactome24": DatasetSpec(
        "reactome24", "Reactome Pathways 2024", "reactome24",
        "structural or functional annotations", "pathway",
        "gene_prioritization", "reactome"),
    "gobp25": DatasetSpec(
        "gobp25", "GO Biological Process Annotations 2025", "gobp25",
        "structural or functional annotations", "biological process",
        "biological_context", "gene_ontology"),
    "cheappi": DatasetSpec(
        "cheappi", "ChEA Transcription Factor Targets", "cheappi",
        "regulatory associations", "transcription factor",
        "mechanistic_context", "chea"),
    "hpatissuesmrna": DatasetSpec(
        "hpatissuesmrna", "HPA Tissue Gene Expression Profiles", "hpatissuesmrna",
        "transcriptomics", "tissue",
        "tissue_context", "human_protein_atlas"),
    "gwascatalog25": DatasetSpec(
        "gwascatalog25", "GWAS Catalog SNP-Phenotype Associations 2025", "gwascatalog25",
        "disease or phenotype associations", "phenotype",
        "association_context", "gwas_catalog"),
    "gtexeqtl25": DatasetSpec(
        "gtexeqtl25", "GTEx eQTL 2025", "gtexeqtl25",
        "genomics", "SNP",
        "summary_qtl_context", "gtex"),
}
DEFAULT_DATASETS = tuple(DATASETS)
CANCER_PROFILE_TERMS = (
    "cancer", "tumor", "tumour", "cosmic", "ccle", "achilles",
    "gwas catalog", "reactome pathways", "go biological process",
    "ctd gene-disease", "diseases curated gene-disease",
)
SCHEMA_VERSION = 1
DOWNLOAD_PAGE = "https://maayanlab.cloud/Harmonizome/download"
_CONCEPT_STOP = {"that", "this", "with", "from", "into", "through", "lower", "higher",
                 "associated", "association", "gene", "genes", "expression", "levels",
                 "hypothesis", "paper", "risk", "effect", "affects", "influences"}


@dataclass(frozen=True)
class CatalogDataset:
    resource: str
    name: str
    page_path: str
    description: str
    category: str
    attribute_type: str
    archived: bool = False

    @property
    def page_url(self) -> str:
        return urllib.parse.urljoin("https://maayanlab.cloud/Harmonizome/", self.page_path)


class _DownloadPageParser(html.parser.HTMLParser):
    """Parse the official dataset table without adding BeautifulSoup as a dependency."""

    def __init__(self):
        super().__init__()
        self.rows: list[CatalogDataset] = []
        self._in_row = False
        self._in_cell = False
        self._cells: list[str] = []
        self._cell: list[str] = []
        self._dataset_path = ""

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "tr":
            self._in_row, self._cells, self._dataset_path = True, [], ""
        elif self._in_row and tag == "td":
            self._in_cell, self._cell = True, []
        elif self._in_row and tag == "a" and str(attrs.get("href", "")).startswith("dataset/"):
            self._dataset_path = str(attrs["href"])

    def handle_data(self, data):
        if self._in_cell:
            self._cell.append(data)

    def handle_endtag(self, tag):
        if tag == "td" and self._in_cell:
            self._cells.append(" ".join("".join(self._cell).split()))
            self._in_cell = False
        elif tag == "tr" and self._in_row:
            if self._dataset_path and len(self._cells) >= 7:
                self.rows.append(CatalogDataset(
                    resource=self._cells[0], name=self._cells[1], page_path=self._dataset_path,
                    description=self._cells[2], category=self._cells[3],
                    attribute_type=self._cells[4], archived=self._cells[6].lower() == "true"))
            self._in_row = False


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _connect(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(str(path))
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript("""
        CREATE TABLE IF NOT EXISTS metadata (
          key TEXT PRIMARY KEY, value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS datasets (
          id TEXT PRIMARY KEY, name TEXT NOT NULL, category TEXT NOT NULL,
          attribute_type TEXT NOT NULL, evidence_role TEXT NOT NULL,
          independence_group TEXT NOT NULL, page_url TEXT NOT NULL,
          source_url TEXT NOT NULL, accessed_utc TEXT NOT NULL,
          sha256 TEXT NOT NULL, bytes INTEGER NOT NULL, edge_count INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS associations (
          dataset_id TEXT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
          gene TEXT NOT NULL, gene_id TEXT, attribute TEXT NOT NULL,
          attribute_id TEXT, weight REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_harmonizome_gene
          ON associations(gene);
        CREATE INDEX IF NOT EXISTS idx_harmonizome_attribute
          ON associations(attribute);
    """)
    con.execute("INSERT OR REPLACE INTO metadata(key,value) VALUES('schema_version',?)",
                (str(SCHEMA_VERSION),))
    return con


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    try:
        try:
            # requests normally carries certifi in scientific Python environments and avoids
            # the common macOS python.org CA-path failure. TLS verification remains enabled.
            import requests
            with requests.get(url, stream=True, timeout=180,
                              headers={"User-Agent": "OnKoLoop/1 Harmonizome mirror"}) as response:
                response.raise_for_status()
                with partial.open("wb") as out:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            out.write(chunk)
        except ImportError:
            request = urllib.request.Request(
                url, headers={"User-Agent": "OnKoLoop/1 Harmonizome mirror"})
            with urllib.request.urlopen(request, timeout=180) as response, partial.open("wb") as out:
                shutil.copyfileobj(response, out, length=1024 * 1024)
        partial.replace(destination)
    finally:
        if partial.exists():
            partial.unlink()


def _get_text(url: str) -> str:
    try:
        import requests
        response = requests.get(url, timeout=180,
                                headers={"User-Agent": "OnKoLoop/1 Harmonizome mirror"})
        response.raise_for_status()
        return response.text
    except ImportError:
        request = urllib.request.Request(
            url, headers={"User-Agent": "OnKoLoop/1 Harmonizome mirror"})
        with urllib.request.urlopen(request, timeout=180) as response:
            return response.read().decode("utf-8", errors="replace")


def discover_datasets(*, include_archived: bool = False) -> list[CatalogDataset]:
    parser = _DownloadPageParser()
    parser.feed(_get_text(DOWNLOAD_PAGE))
    rows = [row for row in parser.rows if include_archived or not row.archived]
    if not rows:
        raise RuntimeError("Harmonizome download catalog returned no datasets")
    # Stable order and exact-page de-duplication make resumed manifests deterministic.
    return list({row.page_path: row for row in rows}.values())


def select_profile_datasets(datasets: Iterable[CatalogDataset], profile: str) -> list[CatalogDataset]:
    """Select a bounded, cancer-relevant subset from the current official catalog."""
    if profile != "cancer":
        raise ValueError(f"unknown Harmonizome profile: {profile}")
    selected = [
        dataset for dataset in datasets
        if any(term in f"{dataset.name} {dataset.resource}".casefold()
               for term in CANCER_PROFILE_TERMS)
    ]
    if not selected:
        raise RuntimeError("Harmonizome cancer profile matched no datasets in the current catalog")
    return selected


_DISTRIBUTION_URL_RE = re.compile(
    r'https://maayanlab\.cloud/static/hdfs/harmonizome/data/[A-Za-z0-9._-]+/[A-Za-z0-9._-]+')


def _distribution_urls(dataset: CatalogDataset) -> list[str]:
    """All official downloads advertised by one dataset page's JSON-LD distribution."""
    return sorted(set(_DISTRIBUTION_URL_RE.findall(_get_text(dataset.page_url))))


def _safe_distribution_path(root: Path, url: str) -> Path:
    parsed = urllib.parse.urlparse(url)
    parts = Path(parsed.path).parts
    try:
        data_i = parts.index("data")
        dataset_dir, filename = parts[data_i + 1], parts[data_i + 2]
    except (ValueError, IndexError):
        raise ValueError(f"unexpected Harmonizome distribution URL: {url}")
    safe = re.compile(r"^[A-Za-z0-9._-]+$")
    if not safe.fullmatch(dataset_dir) or not safe.fullmatch(filename):
        raise ValueError(f"unsafe Harmonizome distribution path: {url}")
    return root / "raw" / dataset_dir / filename


def _evidence_role(category: str, attribute_type: str) -> str:
    text = f"{category} {attribute_type}".lower()
    if "pathway" in text or "functional annotation" in text:
        return "gene_prioritization"
    if "transcription factor" in text or "regulatory" in text:
        return "mechanistic_context"
    if "disease" in text or "phenotype" in text:
        return "association_context"
    if "tissue" in text or "transcript" in text or "proteom" in text:
        return "tissue_context"
    return "biological_context"


def mirror_all(root: str | Path, *, include_archived: bool = False,
               all_files: bool = True, workers: int = 4, build_index: bool = True,
               profile: Optional[str] = None) -> dict:
    """Mirror every current dataset and optionally every published artifact.

    Completed files are reused, ``.part`` files never count as complete, and every local file is
    checksummed. Dataset-page failures and download failures are retained in the manifest.
    """
    root = Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    print("[HARMONIZOME] discovering official dataset catalog", flush=True)
    datasets = discover_datasets(include_archived=include_archived)
    catalog_dataset_count = len(datasets)
    if profile:
        datasets = select_profile_datasets(datasets, profile)
        # A profile mirror is for local search, not full source-data archival.
        all_files = False
        print(f"[HARMONIZOME] profile={profile}; selected {len(datasets)} of "
              f"{catalog_dataset_count} datasets", flush=True)
    catalog_rows: list[dict] = []

    def inspect(dataset: CatalogDataset) -> dict:
        try:
            urls = _distribution_urls(dataset)
            if not all_files:
                urls = [url for url in urls if url.endswith("/gene_attribute_edges.txt.gz")]
            return {"dataset": dataset, "urls": urls, "error": ""}
        except Exception as exc:
            return {"dataset": dataset, "urls": [],
                    "error": f"{type(exc).__name__}: {exc}"}

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(int(workers), 12))) as pool:
        catalog_rows = list(pool.map(inspect, datasets))

    tasks: list[tuple[CatalogDataset, str, Path]] = []
    for row in catalog_rows:
        for url in row["urls"]:
            tasks.append((row["dataset"], url, _safe_distribution_path(root, url)))
    print(f"[HARMONIZOME] {len(datasets)} dataset(s), {len(tasks)} file(s) advertised", flush=True)

    def fetch(task: tuple[CatalogDataset, str, Path]) -> dict:
        dataset, url, path = task
        try:
            cached = path.is_file() and path.stat().st_size > 0
            if not cached:
                _download(url, path)
            return {"dataset": dataset.name, "url": url,
                    "path": str(path.relative_to(root)), "bytes": path.stat().st_size,
                    "sha256": _sha256(path), "status": "cached" if cached else "downloaded"}
        except Exception as exc:
            return {"dataset": dataset.name, "url": url,
                    "path": str(path.relative_to(root)), "bytes": 0, "sha256": "",
                    "status": "failed", "error": f"{type(exc).__name__}: {exc}"}

    files: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(int(workers), 8))) as pool:
        for i, result in enumerate(pool.map(fetch, tasks), 1):
            files.append(result)
            if i % 50 == 0 or i == len(tasks):
                print(f"[HARMONIZOME] mirrored {i}/{len(tasks)} files", flush=True)

    index_results: list[dict] = []
    if build_index:
        db = root / "harmonizome.sqlite"
        con = _connect(db)
        indexable = [row for row in catalog_rows
                    if any(u.endswith("/gene_attribute_edges.txt.gz") for u in row["urls"])]
        print(f"[HARMONIZOME] indexing {len(indexable)} dataset(s) with an edge file "
              f"(this step has no per-row progress bar; large sources like GTEx/ARCHS4 can "
              f"take minutes each — the .sqlite file size and mtime are the liveness signal)",
              flush=True)
        started_all = time.monotonic()
        try:
            indexed_so_far = 0
            for row in catalog_rows:
                dataset = row["dataset"]
                edge_urls = [url for url in row["urls"]
                             if url.endswith("/gene_attribute_edges.txt.gz")]
                if not edge_urls:
                    index_results.append({"dataset": dataset.name, "status": "not_available"})
                    continue
                indexed_so_far += 1
                edge_url = edge_urls[0]
                edge_path = _safe_distribution_path(root, edge_url)
                if not edge_path.is_file():
                    index_results.append({"dataset": dataset.name, "status": "download_failed"})
                    continue
                dataset_id = Path(urllib.parse.urlparse(edge_url).path).parts[-2]
                size_mb = edge_path.stat().st_size / 1e6
                print(f"[HARMONIZOME] indexing {indexed_so_far}/{len(indexable)}: "
                      f"{dataset.name} ({size_mb:.1f} MB compressed)", flush=True)
                spec = DatasetSpec(
                    id=dataset_id, name=dataset.name, path=dataset_id,
                    category=dataset.category, attribute_type=dataset.attribute_type,
                    evidence_role=_evidence_role(dataset.category, dataset.attribute_type),
                    independence_group=re.sub(r"[^a-z0-9]+", "_", dataset.resource.lower()).strip("_"),
                    page_href=dataset.page_url, edge_href=edge_url)
                started = time.monotonic()
                try:
                    with con:
                        con.execute("DELETE FROM associations WHERE dataset_id=?", (dataset_id,))
                        con.execute("DELETE FROM datasets WHERE id=?", (dataset_id,))
                        count = _ingest(con, spec, edge_path, source_url=edge_url)
                    elapsed = time.monotonic() - started
                    print(f"[HARMONIZOME]   -> {count:,} edges in {elapsed:.1f}s", flush=True)
                    index_results.append({"dataset": dataset.name, "id": dataset_id,
                                          "status": "indexed", "edges": count})
                except Exception as exc:
                    print(f"[HARMONIZOME]   -> FAILED: {type(exc).__name__}: {exc}", flush=True)
                    index_results.append({"dataset": dataset.name, "id": dataset_id,
                                          "status": "index_failed",
                                          "error": f"{type(exc).__name__}: {exc}"})
        finally:
            _finalize_index(con)
            con.close()
        print(f"[HARMONIZOME] indexing finished in {time.monotonic() - started_all:.1f}s total",
              flush=True)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "mirror_type": (
            f"{profile}_profile_edge_files" if profile
            else "all_current_datasets_all_files" if all_files
            else "all_current_edge_files"
        ),
        "profile": profile,
        "catalog_datasets_available": catalog_dataset_count,
        "include_archived": include_archived,
        "datasets_selected": [row.name for row in datasets],
        "catalog_url": DOWNLOAD_PAGE,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "datasets_discovered": len(datasets),
        "files_advertised": len(tasks),
        "files_ok": sum(row["status"] in {"cached", "downloaded"} for row in files),
        "files_failed": sum(row["status"] == "failed" for row in files),
        "bytes": sum(int(row.get("bytes") or 0) for row in files),
        "catalog_errors": [{"dataset": row["dataset"].name, "error": row["error"]}
                           for row in catalog_rows if row["error"]],
        "index": index_results,
        "files": files,
        "evidence_policy": ("Harmonizome associations are local biological context and "
                            "hypothesis-generation priors, not automatic statistical validation."),
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def _ingest(con: sqlite3.Connection, spec: DatasetSpec, edge_file: Path,
            *, source_url: Optional[str] = None) -> int:
    """Import one official edge file. The first two Harmonizome rows are schema metadata."""
    count = 0
    rows: list[tuple] = []
    digest = _sha256(edge_file)
    con.execute("""INSERT INTO datasets VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""", (
        spec.id, spec.name, spec.category, spec.attribute_type, spec.evidence_role,
        spec.independence_group, spec.page_url, source_url or spec.source_url,
        datetime.now(timezone.utc).isoformat(), digest, edge_file.stat().st_size, 0))
    with gzip.open(edge_file, "rt", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader, [])
        if header[:7] == ["source", "source_desc", "source_id", "target",
                          "target_desc", "target_id", "weight"]:
            # Legacy Harmonizome edge serialization includes a second descriptor row.
            descriptor = next(reader, [])
            if descriptor and descriptor[0] != "GeneSym":
                raise ValueError(f"{spec.id} is not a gene-source edge file")
            gene_i, gene_id_i, attr_i, attr_id_i, weight_i = 0, 2, 3, 5, 6
        elif len(header) >= 5 and header[1] in {"Gene", "Gene Symbol"} and \
                header[2] == "Gene ID":
            # Harmonizome 3.0 versioned files: index, Gene, Gene ID, <attribute>,
            # <attribute ID>, and optionally Threshold/Weight. Crisp sets omit the last field.
            gene_i, gene_id_i, attr_i, attr_id_i = 1, 2, 3, 4
            weight_i = len(header) - 1 if header[-1] in {"Threshold", "Weight"} else None
        else:
            raise ValueError(f"unexpected Harmonizome edge header for {spec.id}: {header[:7]}")
        for row in reader:
            required_i = max(gene_i, gene_id_i, attr_i, attr_id_i,
                             weight_i if weight_i is not None else 0)
            if len(row) <= required_i or not row[gene_i].strip() or not row[attr_i].strip():
                continue
            try:
                weight = float(row[weight_i]) if weight_i is not None else 1.0
            except ValueError:
                continue
            rows.append((spec.id, row[gene_i].strip().upper(), row[gene_id_i].strip(),
                         row[attr_i].strip(), row[attr_id_i].strip(), weight))
            if len(rows) >= 50_000:
                con.executemany("INSERT INTO associations VALUES(?,?,?,?,?,?)", rows)
                count += len(rows)
                rows.clear()
        if rows:
            con.executemany("INSERT INTO associations VALUES(?,?,?,?,?,?)", rows)
            count += len(rows)
    con.execute("UPDATE datasets SET edge_count=? WHERE id=?", (count, spec.id))
    return count


def build_store(root: str | Path, selected: Iterable[str] = DEFAULT_DATASETS,
                *, keep_downloads: bool = True) -> dict:
    root = Path(root).expanduser().resolve()
    raw = root / "raw"
    root.mkdir(parents=True, exist_ok=True)
    db = root / "harmonizome.sqlite"
    selected = list(dict.fromkeys(selected))
    unknown = sorted(set(selected) - set(DATASETS))
    if unknown:
        raise ValueError(f"unknown Harmonizome dataset id(s): {', '.join(unknown)}")
    con = _connect(db)
    built = []
    try:
        for dataset_id in selected:
            spec = DATASETS[dataset_id]
            edge_file = raw / dataset_id / "gene_attribute_edges.txt.gz"
            if not edge_file.exists() or edge_file.stat().st_size == 0:
                print(f"[HARMONIZOME] downloading {spec.name}", flush=True)
                _download(spec.source_url, edge_file)
            print(f"[HARMONIZOME] indexing {spec.name}", flush=True)
            with con:
                con.execute("DELETE FROM associations WHERE dataset_id=?", (dataset_id,))
                con.execute("DELETE FROM datasets WHERE id=?", (dataset_id,))
                count = _ingest(con, spec, edge_file)
            built.append({"id": dataset_id, "edges": count, "bytes": edge_file.stat().st_size,
                          "sha256": _sha256(edge_file), "source_url": spec.source_url})
            if not keep_downloads:
                edge_file.unlink()
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "built_utc": datetime.now(timezone.utc).isoformat(),
            "database": str(db),
            "datasets": built,
            "evidence_policy": ("Harmonizome associations are local biological context and "
                                "hypothesis-generation priors, not automatic statistical validation."),
        }
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return manifest
    finally:
        _finalize_index(con)
        con.close()


def _finalize_index(con: sqlite3.Connection) -> None:
    """Leave the index in rollback-journal mode with no -wal/-shm sidecars.

    WAL databases opened read-only on shared/network storage intermittently fail with
    'attempt to write a readonly database' when the WAL was not checkpointed. Since the
    store is written once and then only read, DELETE journal mode is strictly safer.
    """
    try:
        con.commit()  # journal_mode cannot change inside an open transaction
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        con.execute("PRAGMA journal_mode=DELETE")
    except sqlite3.Error:
        pass


HARMONIZOME_API = "https://maayanlab.cloud/Harmonizome/api/1.0"


def online_fallback_enabled() -> bool:
    """Opt-in flag for the public Harmonizome API fallback (off by default)."""
    return os.environ.get("BIOEXEC_HARMONIZOME_ONLINE", "").strip().lower() in {
        "1", "true", "yes", "on"}


class HarmonizomeStore:
    """Read-only query interface over the explicitly built local SQLite index."""

    def __init__(self, root: Optional[str | Path] = None):
        raw = root or os.environ.get("BIOEXEC_HARMONIZOME")
        self.root = Path(raw).expanduser() if raw else None
        self.db = self.root / "harmonizome.sqlite" if self.root else None
        # Populated by context_block()/query paths so callers can persist which route
        # produced the context (local index, online fallback, nothing, or an error).
        self.last_status: dict = {"path": "unqueried"}

    def available(self) -> bool:
        return bool(self.db and self.db.is_file() and self.db.stat().st_size > 0)

    def _open(self) -> sqlite3.Connection:
        """Open read-only; fall back to a normal open when a stale WAL blocks ro mode."""
        try:
            con = sqlite3.connect(f"file:{self.db}?mode=ro", uri=True)
            # Force a read so a WAL-recovery failure surfaces here, not mid-query.
            con.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
            return con
        except sqlite3.OperationalError:
            # A read-write open can recover the WAL; queries below remain read-only.
            return sqlite3.connect(str(self.db))

    def summary(self) -> dict:
        if not self.available():
            return {"available": False, "root": str(self.root or "")}
        con = self._open()
        try:
            datasets = con.execute("SELECT COUNT(*) FROM datasets").fetchone()[0]
            edges = con.execute("SELECT COUNT(*) FROM associations").fetchone()[0]
        finally:
            con.close()
        return {"available": True, "root": str(self.root), "datasets": datasets,
                "associations": edges, "database_bytes": self.db.stat().st_size}

    @staticmethod
    def _roundrobin_rows(con: sqlite3.Connection, gene: str, allowed: list,
                         limit_per_gene: int) -> list[dict]:
        # Round-robin across datasets (rn=1 from each before rn=2) so one very large
        # source such as GTEx cannot crowd pathways, regulation, and disease context out
        # of the bounded prompt.
        sql = """SELECT gene,gene_id,attribute,attribute_id,weight,dataset_id,dataset,
                        category,attribute_type,evidence_role,independence_group,
                        page_url,source_url,sha256,accessed_utc
                 FROM (
                   SELECT a.gene,a.gene_id,a.attribute,a.attribute_id,a.weight,
                          d.id AS dataset_id,d.name AS dataset,d.category,
                          d.attribute_type,d.evidence_role,d.independence_group,
                          d.page_url,d.source_url,d.sha256,d.accessed_utc,
                          ROW_NUMBER() OVER (
                            PARTITION BY d.id ORDER BY ABS(a.weight) DESC,a.attribute
                          ) AS rn
                   FROM associations a JOIN datasets d ON d.id=a.dataset_id
                   WHERE a.gene=?"""
        params: list[object] = [gene]
        if allowed:
            sql += " AND d.id IN (" + ",".join("?" for _ in allowed) + ")"
            params.extend(allowed)
        sql += ") WHERE rn<=3 ORDER BY rn,dataset_id LIMIT ?"
        params.append(max(1, int(limit_per_gene)))
        return [dict(row) for row in con.execute(sql, params)]

    def query_genes(self, genes: Iterable[str], *, limit_per_gene: int = 12,
                    dataset_ids: Optional[Iterable[str]] = None,
                    concepts: str = "",
                    strict_concepts: bool = False) -> list[dict]:
        """Query local gene-attribute priors.

        When ``concepts`` is given, rows sharing lexical tokens with the concept text are
        preferred. If no row overlaps (common for GWAS/phenotype prose vs. pathway/TF
        attribute names), the query FALLS BACK to the unfiltered round-robin selection
        instead of silently returning nothing; each row carries ``concept_filter`` set to
        ``matched`` / ``no_overlap_fallback`` / ``not_applied`` so callers and reports can
        state which path produced the context. Pass ``strict_concepts=True`` to restore
        the old return-empty behaviour.
        """
        if not self.available():
            return []
        wanted = [str(g).strip().upper() for g in genes
                  if g is not None and str(g).strip() and str(g).strip().lower() != "none"]
        allowed = list(dataset_ids or [])
        concept_tokens = {t for t in re.findall(r"[a-z0-9]+", concepts.lower())
                          if len(t) >= 4 and t not in _CONCEPT_STOP}
        out: list[dict] = []
        con = self._open()
        try:
            con.row_factory = sqlite3.Row
            for gene in dict.fromkeys(wanted):
                if concept_tokens:
                    sql = """SELECT a.gene,a.gene_id,a.attribute,a.attribute_id,a.weight,
                                    d.id AS dataset_id,d.name AS dataset,d.category,
                                    d.attribute_type,d.evidence_role,d.independence_group,
                                    d.page_url,d.source_url,d.sha256,d.accessed_utc
                             FROM associations a JOIN datasets d ON d.id=a.dataset_id
                             WHERE a.gene=?"""
                    params: list[object] = [gene]
                    if allowed:
                        sql += " AND d.id IN (" + ",".join("?" for _ in allowed) + ")"
                        params.extend(allowed)
                    sql += " LIMIT 5000"
                    candidates = [dict(row) for row in con.execute(sql, params)]
                    relevant = []
                    for row in candidates:
                        text = f"{row['attribute']} {row['attribute_id']}".lower()
                        attr_tokens = set(re.findall(r"[a-z0-9]+", text))
                        overlap = concept_tokens & attr_tokens
                        if overlap:
                            row["concept_overlap"] = sorted(overlap)
                            row["concept_score"] = len(overlap)
                            row["concept_filter"] = "matched"
                            relevant.append(row)
                    if not relevant:
                        if strict_concepts:
                            continue
                        # The lexical concept filter matched nothing for this gene. Real
                        # associations still exist, so fall back to the unfiltered
                        # round-robin picks and label them for provenance.
                        for row in self._roundrobin_rows(con, gene, allowed, limit_per_gene):
                            row["concept_filter"] = "no_overlap_fallback"
                            out.append(row)
                        continue
                    # Prefer stronger concept overlap, but round-robin ties across sources so
                    # repeated facts from one upstream dataset do not masquerade as breadth.
                    relevant.sort(key=lambda row: (-row["concept_score"], row["dataset_id"],
                                                   row["attribute"]))
                    picked, used = [], set()
                    while relevant and len(picked) < max(1, int(limit_per_gene)):
                        candidate = next((row for row in relevant
                                          if row["dataset_id"] not in used), relevant[0])
                        relevant.remove(candidate)
                        picked.append(candidate)
                        used.add(candidate["dataset_id"])
                        if len(used) == len({r["dataset_id"] for r in relevant} | used):
                            used.clear()
                    out.extend(picked)
                    continue
                for row in self._roundrobin_rows(con, gene, allowed, limit_per_gene):
                    row["concept_filter"] = "not_applied"
                    out.append(row)
        finally:
            con.close()
        return out

    def context_block(self, genes: Iterable[str], *, concepts: str = "",
                      limit_per_gene: int = 6) -> str:
        try:
            rows = self.query_genes(genes, limit_per_gene=limit_per_gene, concepts=concepts)
        except Exception as exc:
            self.last_status = {"path": "error", "error": f"{type(exc).__name__}: {exc}",
                                "available": self.available()}
            rows = []
        if not rows and online_fallback_enabled():
            online = self.query_genes_online(genes, limit_per_gene=limit_per_gene)
            if online:
                self.last_status = {"path": "online_fallback", "rows": len(online),
                                    "available": self.available(),
                                    "api": HARMONIZOME_API,
                                    "accessed_utc": online[0].get("accessed_utc", "")}
                lines = ["HARMONIZOME PUBLIC API CONTEXT (online fallback; processed "
                         "gene-attribute priors; NOT statistical validation):"]
                for row in online:
                    lines.append(f"  {row['gene']} — {row['attribute']} [{row['dataset']}; "
                                 f"role={row['evidence_role']}; origin={row['origin']}]")
                lines.append("These rows came from the public Harmonizome API because the "
                             "local index had no answer; treat them as context only.")
                return "\n".join(lines)
        if not rows:
            if self.last_status.get("path") != "error":
                self.last_status = {"path": "none", "rows": 0, "available": self.available(),
                                    "online_fallback_enabled": online_fallback_enabled()}
            return ""
        self.last_status = {"path": "local", "rows": len(rows), "available": True,
                            "concept_filter_fallback": any(
                                row.get("concept_filter") == "no_overlap_fallback"
                                for row in rows)}
        lines = ["HARMONIZOME LOCAL CONTEXT (processed gene-attribute priors; NOT statistical validation):"]
        for row in rows:
            lines.append(f"  {row['gene']} — {row['attribute']} [{row['dataset_id']}; "
                         f"role={row['evidence_role']}; weight={row['weight']:.4g}]")
        if self.last_status["concept_filter_fallback"]:
            lines.append("Note: some rows are general priors (concept filter matched nothing), "
                         "not concept-matched evidence.")
        lines.append("Do not count datasets with the same independence_group as independent evidence.")
        return "\n".join(lines)

    def query_genes_online(self, genes: Iterable[str], *, limit_per_gene: int = 6,
                           timeout: int = 30) -> list[dict]:
        """Bounded fallback against the public Harmonizome REST API.

        Only used when ``BIOEXEC_HARMONIZOME_ONLINE=1`` and the local index cannot answer.
        Rows mirror the local schema where possible and are explicitly labeled with
        ``origin=harmonizome_api`` and ``evidence_role=online_context``.
        """
        wanted = [str(g).strip().upper() for g in genes
                  if g is not None and str(g).strip() and str(g).strip().lower() != "none"]
        out: list[dict] = []
        accessed = datetime.now(timezone.utc).isoformat()
        for gene in list(dict.fromkeys(wanted))[:10]:
            url = f"{HARMONIZOME_API}/gene/{urllib.parse.quote(gene)}"
            try:
                payload = _http_get_json(url, timeout=timeout)
            except Exception:
                continue
            associations = payload.get("associations") or []
            for item in associations[: max(1, int(limit_per_gene))]:
                gene_set = item.get("geneSet") or {}
                name = str(gene_set.get("name") or "").strip()
                href = str(gene_set.get("href") or "")
                dataset = urllib.parse.unquote_plus(href.rstrip("/").rsplit("/", 1)[-1]) \
                    if "/" in href else "harmonizome"
                if not name:
                    continue
                out.append({
                    "gene": gene, "gene_id": "", "attribute": name, "attribute_id": "",
                    "weight": float(item.get("standardizedValue")
                                    or item.get("thresholdValue") or 0.0),
                    "dataset": dataset, "dataset_id": dataset,
                    "category": "online", "attribute_type": "gene set",
                    "evidence_role": "online_context",
                    "independence_group": "harmonizome_api",
                    "origin": "harmonizome_api", "source_url": url,
                    "accessed_utc": accessed, "concept_filter": "not_applied",
                })
        return out


def _http_get_json(url: str, *, timeout: int = 30) -> dict:
    try:
        import requests
        response = requests.get(url, timeout=timeout,
                                headers={"User-Agent": "OnKoLoop/1 Harmonizome fallback"})
        response.raise_for_status()
        return response.json()
    except ImportError:
        request = urllib.request.Request(
            url, headers={"User-Agent": "OnKoLoop/1 Harmonizome fallback"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8", errors="replace"))


def _cli() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="download selected versioned datasets and build index")
    build.add_argument("--root", required=True)
    build.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS),
                       choices=sorted(DATASETS))
    build.add_argument("--discard-downloads", action="store_true")
    mirror = sub.add_parser(
        "mirror", help="discover and resumably mirror all current Harmonizome datasets")
    mirror.add_argument("--root", required=True)
    mirror.add_argument("--include-archived", action="store_true")
    mirror.add_argument("--edges-only", action="store_true",
                        help="mirror only gene-attribute edge files, not every artifact")
    mirror.add_argument("--workers", type=int, default=4)
    mirror.add_argument("--no-index", action="store_true")
    mirror.add_argument("--profile", choices=["cancer"],
                        help="mirror only a bounded cancer-relevant subset of current datasets")
    mirror.add_argument("--allow-partial", action="store_true",
                        help="return success despite catalog/download failures")
    query = sub.add_parser("query", help="query an existing local index")
    query.add_argument("--root", required=True)
    query.add_argument("--genes", nargs="+", required=True)
    query.add_argument("--limit", type=int, default=8)
    query.add_argument("--concepts", default="")
    status = sub.add_parser("status", help="summarize an existing local index")
    status.add_argument("--root", required=True)
    args = parser.parse_args()
    exit_code = 0
    if args.command == "build":
        print(json.dumps(build_store(args.root, args.datasets,
                                     keep_downloads=not args.discard_downloads), indent=2))
    elif args.command == "mirror":
        result = mirror_all(args.root, include_archived=args.include_archived,
                            all_files=not args.edges_only, workers=args.workers,
                            build_index=not args.no_index, profile=args.profile)
        summary = {key: value for key, value in result.items()
                   if key not in {"files", "index"}}
        summary["datasets_indexed"] = sum(
            row.get("status") == "indexed" for row in result.get("index", []))
        summary["datasets_index_failed"] = sum(
            row.get("status") == "index_failed" for row in result.get("index", []))
        summary["manifest"] = str(Path(args.root).expanduser().resolve() / "manifest.json")
        print(json.dumps(summary, indent=2))
        index_incomplete = any(
            row.get("status") != "indexed" for row in result.get("index", []))
        if not args.allow_partial and (result.get("files_failed") or
                                       result.get("catalog_errors") or
                                       (not args.no_index and index_incomplete)):
            exit_code = 2
    elif args.command == "query":
        print(json.dumps(HarmonizomeStore(args.root).query_genes(
            args.genes, limit_per_gene=args.limit, concepts=args.concepts), indent=2))
    else:
        print(json.dumps(HarmonizomeStore(args.root).summary(), indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(_cli())
