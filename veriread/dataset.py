"""Dataset loader with leakage-safe group_id train/val/test splits and precomputed image_complexity."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .difficulty import ImageComplexityBreakdown, score_image_complexity
from .schema import OCRAnnotation


@dataclass
class OCRSample:
    sample_id: str
    code: str
    image_path: Path
    annotation: OCRAnnotation
    meta: dict[str, Any]
    complexity: ImageComplexityBreakdown
    split: str = "train"


def assign_group_split(group_id: str, split_hint: str | None = None, val_frac: float = 0.08, test_frac: float = 0.08) -> str:
    """Deterministic leakage-safe split assignment by group_id (honors split_hint='eval_only')."""
    if split_hint == "eval_only":
        return "test"
    h = int(hashlib.sha256(group_id.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    if h < test_frac:
        return "test"
    if h < test_frac + val_frac:
        return "val"
    return "train"


_COARSE_SOURCE_GROUP_PREFIXES = (
    "evarest:",
    "panoramax:",
    "cord_v2:",
    "tarlabasi_ll:",
    "hf:",
    "gnhk:",
    "cadmv_samples:",
    "github:",
    "gh:",
    "humynlabs:",
    "pd12m:",
    "unis_core:",
    "flickr:",
    "loc:",
    "delpher:",
    "openprices:",
    "commons:",
)
_COARSE_SOURCE_GROUP_EXACT = frozenset({
    "windyverse_hwlatex",
    "humynlabs_hwmath",
    "im2latex100k",
    "wikiformula319k",
    "gothenburg_pricetag",
    "kahua_nameplate1",
    "turkish_lp250",
})


def _is_coarse_source_group(gid: str) -> bool:
    """True when group_id names a whole source dataset/photographer rather than one document or object."""
    return gid in _COARSE_SOURCE_GROUP_EXACT or gid.startswith(_COARSE_SOURCE_GROUP_PREFIXES)


class OCRDataset:
    """
    Loads (image, OCRAnnotation, metadata) records from either:
      1. A local mirror of `visheratin/ocr-rl-data` (`repo_dir/data/<CODE>/metadata.jsonl` + `repo_dir/gt/<CODE>/*.json`)
      2. A flat custom manifest JSONL (`[{"id", "code", "image_path", "gt_path" | "gt", ...}]`)
    """

    def __init__(self, samples: list[OCRSample]):
        self.samples = samples
        self._by_id = {s.sample_id: s for s in samples}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> OCRSample:
        return self.samples[idx]

    def get(self, sample_id: str) -> OCRSample | None:
        return self._by_id.get(sample_id)

    def filter_split(self, split: str) -> "OCRDataset":
        return OCRDataset([s for s in self.samples if s.split == split])

    def filter_codes(self, codes: set[str] | list[str]) -> "OCRDataset":
        cset = set(codes)
        return OCRDataset([s for s in self.samples if s.code in cset])

    def filter_max_lines(self, max_lines: int) -> "OCRDataset":
        return OCRDataset([
            s for s in self.samples
            if len(s.annotation.all_lines(include_illegible_empty=False)) <= max_lines
        ])

    @classmethod
    def from_hf_local_mirror(
        cls,
        repo_dir: str | Path,
        codes: list[str] | None = None,
        split: str | None = None,
        gold_only: bool = False,
        max_samples: int | None = None,
        quality_flags_path: str | Path | None = None,
        exclude_sample_ids: set[str] | None = None,
    ) -> "OCRDataset":
        if max_samples is not None and max_samples <= 0:
            return cls([])
        root = Path(repo_dir)
        data_root = root / "data"
        target_codes = codes or sorted(p.name for p in data_root.iterdir() if p.is_dir() and not p.name.startswith("C"))
        test_excluded: set[str] = set(exclude_sample_ids or ())
        excluded: set[str] = set(test_excluded)
        if quality_flags_path:
            qfp = Path(quality_flags_path)
            if qfp.exists():
                with open(qfp, encoding="utf-8") as qf:
                    for ql in qf:
                        if not ql.strip():
                            continue
                        qr = json.loads(ql)
                        if qr.get("exclude_train"):
                            excluded.add(str(qr["sample_id"]))
        # Group-safe test exclusion: collect document/object-level group_ids of excluded
        # test sample_ids (skipping coarse whole-dataset/photographer source tags and
        # per-sample quality flags so clean independent images are never dropped).
        excluded_groups: set[str] = set()
        if test_excluded:
            for code in target_codes:
                meta_p = data_root / code / "metadata.jsonl"
                if not meta_p.exists():
                    continue
                with open(meta_p, encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        r = json.loads(line)
                        sid = f"{code}__{r['id']}"
                        if sid in test_excluded:
                            gid = r.get("group_id")
                            if gid and not _is_coarse_source_group(str(gid)):
                                excluded_groups.add(str(gid))

        samples: list[OCRSample] = []

        for code in target_codes:
            meta_p = data_root / code / "metadata.jsonl"
            if not meta_p.exists():
                continue
            with open(meta_p, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if r.get("media_type", "image") != "image":
                        continue
                    if gold_only and r.get("gt_quality") != "gold":
                        continue
                    sid = f"{code}__{r['id']}"
                    if sid in excluded:
                        continue
                    raw_gid = r.get("group_id")
                    if raw_gid and str(raw_gid) in excluded_groups:
                        continue
                    img_p = data_root / code / r["file_name"]
                    if not img_p.exists():
                        continue
                    ann = _load_row_annotation(r, root)
                    if ann is None:
                        continue
                    gid = raw_gid or f"{code}:{r['id']}"
                    sp = assign_group_split(gid, r.get("split_hint"))
                    if split and sp != split:
                        continue
                    comp = score_image_complexity(ann, code=code, meta=r)
                    samples.append(OCRSample(
                        sample_id=sid,
                        code=code,
                        image_path=img_p,
                        annotation=ann,
                        meta=r,
                        complexity=comp,
                        split=sp,
                    ))
                    if max_samples and len(samples) >= max_samples:
                        return cls(samples)
        return cls(samples)

    @classmethod
    def from_manifest_jsonl(
        cls,
        manifest_path: str | Path,
        split: str | None = None,
        max_samples: int | None = None,
    ) -> "OCRDataset":
        if max_samples is not None and max_samples <= 0:
            return cls([])
        mp = Path(manifest_path)
        samples: list[OCRSample] = []
        with open(mp, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                img_p = Path(r["image_path"])
                if not img_p.is_absolute():
                    img_p = mp.parent / img_p
                if not img_p.exists():
                    continue
                raw_gt = r.get("gt")
                if raw_gt is None and r.get("gt_path"):
                    gp = Path(r["gt_path"])
                    if not gp.is_absolute():
                        gp = mp.parent / gp
                    raw_gt = json.loads(gp.read_text(encoding="utf-8"))
                if raw_gt is None:
                    continue
                d = json.loads(raw_gt) if isinstance(raw_gt, str) else raw_gt
                ann = OCRAnnotation.model_validate(d)
                code = r.get("code", "CUSTOM")
                gid = r.get("group_id") or f"{code}:{r['id']}"
                sp = r.get("split") or assign_group_split(gid, r.get("split_hint"))
                if split and sp != split:
                    continue
                comp = score_image_complexity(ann, code=code, meta=r)
                samples.append(OCRSample(
                    sample_id=r.get("sample_id") or f"{code}__{r['id']}",
                    code=code,
                    image_path=img_p,
                    annotation=ann,
                    meta=r,
                    complexity=comp,
                    split=sp,
                ))
                if max_samples is not None and len(samples) >= max_samples:
                    break
        return cls(samples)

    @classmethod
    def from_hf_dataset(
        cls,
        repo_id: str = "visheratin/veriread",
        split: str = "train",
        cache_dir: str | Path | None = None,
        codes: set[str] | None = None,
        token: str | None = None,
        max_samples: int | None = None,
    ) -> "OCRDataset":
        """Load directly from a Hugging Face Parquet dataset (e.g. `visheratin/veriread`)."""
        if max_samples is not None and max_samples <= 0:
            return cls([])
        from datasets import load_dataset  # type: ignore[import-not-found]

        hf_ds = load_dataset(repo_id, split=split, token=token)
        img_cache = (
            Path(cache_dir)
            if cache_dir is not None
            else Path.home() / ".cache" / "veriread" / repo_id.replace("/", "__") / split
        )
        img_cache.mkdir(parents=True, exist_ok=True)

        samples: list[OCRSample] = []
        for row in hf_ds:
            code = str(row.get("code", "CUSTOM"))
            if codes and code not in codes:
                continue
            sid = str(row["sample_id"])
            img_obj = row["image"]
            img_p = img_cache / f"{sid}.png"
            if not img_p.exists():
                img_obj.save(img_p)
            raw_gt = row["annotation_json"] if "annotation_json" in row else row["gt"]
            d = json.loads(raw_gt) if isinstance(raw_gt, str) else raw_gt
            ann = OCRAnnotation.model_validate(d)
            meta = {
                "id": row.get("id", sid),
                "code": code,
                "group_id": row.get("group_id"),
                "gt_quality": row.get("gt_quality", "gold"),
                "width": row.get("width"),
                "height": row.get("height"),
            }
            comp = score_image_complexity(ann, code=code, meta=meta)
            samples.append(
                OCRSample(
                    sample_id=sid,
                    code=code,
                    image_path=img_p,
                    annotation=ann,
                    meta=meta,
                    complexity=comp,
                    split="test" if split == "test" else "train",
                )
            )
            if max_samples is not None and len(samples) >= max_samples:
                break
        return cls(samples)


def _load_row_annotation(r: dict[str, Any], repo_root: Path) -> OCRAnnotation | None:
    raw_gt = r.get("gt")
    if not raw_gt and r.get("gt_path"):
        gp = repo_root / r["gt_path"]
        if gp.exists():
            raw_gt = gp.read_text(encoding="utf-8")
    if not raw_gt:
        return None
    try:
        d = json.loads(raw_gt) if isinstance(raw_gt, str) else raw_gt
        return OCRAnnotation.model_validate(d)
    except Exception:
        return None
