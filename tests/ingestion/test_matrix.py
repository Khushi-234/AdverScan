"""Live Hugging Face ingestion + evaluation matrix test (runs only when ADVERSCAN_LIVE_HF=1)."""

from __future__ import annotations

import os
import traceback
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import pytest
import yaml
from sklearn.datasets import load_breast_cancer, load_iris

from app.ingestion.pipeline import ingest_model
from frontend.services.attack_service import get_compatible_attacks
from frontend.services.ingestion_service import load_model_and_dataset

MAX_MODEL_BYTES = 500 * 1024 * 1024  # 500 MB cap
YAML_PATH = Path(__file__).with_name("matrix_pairs.yaml")
REPORT_PATH = Path(__file__).resolve().parents[2] / "matrix_report.txt"


def _load_pairs() -> List[Dict[str, Any]]:
    data = yaml.safe_load(YAML_PATH.read_text(encoding="utf-8"))
    return data.get("pairs", [])


def _check_repo_size_ok(model_id: str) -> Optional[str]:
    try:
        from huggingface_hub import HfApi
        info = HfApi().model_info(model_id, files_metadata=True)
        siblings = getattr(info, "siblings", None) or []
        total_bytes = sum(int(getattr(s, "size", 0) or 0) for s in siblings)
        if total_bytes > MAX_MODEL_BYTES:
            return f"Skipped: repo size {total_bytes / (1024 * 1024):.1f} MB exceeds 500 MB limit"
    except Exception:
        pass
    return None


def _materialize_dataset(spec: Optional[str], work_dir: Path) -> Optional[str]:
    if not spec:
        return None
    if spec == "local:iris":
        out = work_dir / "iris.csv"
        if not out.exists():
            d = load_iris(as_frame=True)
            df = d.frame
            df.to_csv(out, index=False)
        return str(out)
    if spec == "local:breast_cancer":
        out = work_dir / "breast_cancer.csv"
        if not out.exists():
            d = load_breast_cancer(as_frame=True)
            df = d.frame
            df.to_csv(out, index=False)
        return str(out)
    if spec.startswith("url:"):
        url = spec[4:]
        out = work_dir / Path(url).name
        if not out.exists():
            urllib.request.urlretrieve(url, str(out))
        return str(out)
    return spec


@pytest.mark.skipif(os.environ.get("ADVERSCAN_LIVE_HF") != "1", reason="Live HF matrix runs only when ADVERSCAN_LIVE_HF=1")
def test_live_hf_matrix(tmp_path: Path):
    pairs = _load_pairs()
    rows: List[Dict[str, Any]] = []
    tb_blocks: List[str] = []

    for p in pairs:
        pid = p["id"]
        model_id = p["model_id"]
        domain = p["domain"]
        framework = p["framework"]
        consent = bool(p.get("unsafe_allow_pickle", False))
        ds_spec = p.get("dataset")

        size_skip = _check_repo_size_ok(model_id)
        if size_skip:
            rows.append({
                "id": pid, "model_id": model_id, "ingest_ok": "SKIP", "dataset_ok": "SKIP",
                "failed_stage": "size_check", "error": size_skip, "compat": [],
            })
            continue

        ingest_ok = False
        dataset_ok = "N/A" if ds_spec is None else False
        failed_stage = "-"
        err_short = "-"
        compat_ids: List[str] = []

        # 1. ingest_model
        try:
            ing = ingest_model(
                model_path=model_id,
                data_domain=domain,
                framework=framework,
                unsafe_allow_pickle=consent,
            )
            ingest_ok = True
        except Exception as exc:
            failed_stage = "ingest_model"
            err_short = f"{type(exc).__name__}: {str(exc).splitlines()[0][:120]}"
            tb_blocks.append(f"=== PAIR {pid}: {model_id} (stage=ingest_model) ===\n{traceback.format_exc()}")
            rows.append({
                "id": pid, "model_id": model_id, "ingest_ok": False, "dataset_ok": dataset_ok,
                "failed_stage": failed_stage, "error": err_short, "compat": compat_ids,
            })
            continue

        # 2. load_model_and_dataset (same service function UI uses)
        ds_candidates: List[Optional[str]] = []
        if ds_spec is None:
            ds_candidates = [None]
        else:
            ds_candidates = [_materialize_dataset(ds_spec, tmp_path)]
            for alt in p.get("alt_datasets", []) or []:
                ds_candidates.append(_materialize_dataset(alt, tmp_path))

        res_data = None
        last_ds_tb = None
        last_ds_err = None
        for cand_ds in ds_candidates:
            try:
                res_data = load_model_and_dataset(
                    model_identifier=model_id,
                    dataset_name=cand_ds,
                    data_domain=domain,
                    framework=framework,
                    sample_size=5,
                    unsafe_allow_pickle=consent,
                    force_refresh=False,
                    allow_synthetic_fallback=False,
                )
                if ds_spec is not None and not res_data.get("dataset_resolved"):
                    raise RuntimeError(res_data.get("dataset_fallback_reason") or "dataset not resolved")
                if ds_spec is not None:
                    dataset_ok = True
                break
            except Exception as exc:
                last_ds_err = exc
                last_ds_tb = traceback.format_exc()

        if res_data is None or (ds_spec is not None and dataset_ok is not True):
            failed_stage = "load_model_and_dataset"
            err_short = f"{type(last_ds_err).__name__}: {str(last_ds_err).splitlines()[0][:120]}" if last_ds_err else "dataset_failed"
            tb_blocks.append(f"=== PAIR {pid}: {model_id} (stage=load_model_and_dataset) ===\n{last_ds_tb or ''}")
            # Still check compatible attacks on ingested adapter
            try:
                compat_ids = [a["id"] for a in get_compatible_attacks(ing.adapter, domain)]
            except Exception:
                pass
            rows.append({
                "id": pid, "model_id": model_id, "ingest_ok": ingest_ok, "dataset_ok": dataset_ok,
                "failed_stage": failed_stage, "error": err_short, "compat": compat_ids,
            })
            continue

        # 3. 5-sample forward pass (if dataset provided)
        try:
            adapter = res_data["adapter"]
            if ds_spec is not None and res_data.get("test_inputs") is not None:
                ti = res_data["test_inputs"]
                batch5 = {k: v[:5] for k, v in ti.items()} if isinstance(ti, dict) else ti[:5]
                out = adapter.predict(batch5)
                assert out is not None
        except Exception as exc:
            failed_stage = "forward_pass"
            err_short = f"{type(exc).__name__}: {str(exc).splitlines()[0][:120]}"
            tb_blocks.append(f"=== PAIR {pid}: {model_id} (stage=forward_pass) ===\n{traceback.format_exc()}")

        # 4. get_compatible_attacks
        try:
            compat_ids = [a["id"] for a in get_compatible_attacks(res_data["adapter"], domain)]
        except Exception as exc:
            if failed_stage == "-":
                failed_stage = "get_compatible_attacks"
                err_short = f"{type(exc).__name__}: {str(exc).splitlines()[0][:120]}"
            tb_blocks.append(f"=== PAIR {pid}: {model_id} (stage=get_compatible_attacks) ===\n{traceback.format_exc()}")

        rows.append({
            "id": pid, "model_id": model_id, "ingest_ok": ingest_ok, "dataset_ok": dataset_ok,
            "failed_stage": failed_stage, "error": err_short, "compat": compat_ids,
        })

    lines = [
        "id | model_id | ingest ok? | dataset ok? | stage that failed | exception type + first line | compatible attacks",
        "-" * 120,
    ]
    for r in rows:
        lines.append(
            f"{r['id']} | {r['model_id']} | {r['ingest_ok']} | {r['dataset_ok']} | {r['failed_stage']} | {r['error']} | {r['compat']}"
        )
    report_text = "\n".join(lines) + "\n\n" + "\n\n".join(tb_blocks)
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    print("\n" + "\n".join(lines))

