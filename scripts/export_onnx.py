from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from optimum.onnxruntime import ORTModelForFeatureExtraction, ORTModelForSequenceClassification
from transformers import AutoTokenizer

from src.config import (
    BGE_QUERY_PREFIX,
    BI_ENCODER_MODEL,
    CROSS_ENCODER_MODEL,
    MXBAI_CROSS_ENCODER_MODEL,
    ONNX_BI_ENCODER_DIR,
    ONNX_CROSS_ENCODER_DIR,
    ONNX_MXBAI_CROSS_ENCODER_DIR,
)

SAMPLE_QUERIES = [
    "Cancer cells consume glucose rapidly through aerobic glycolysis.",
    "Ivermectin is used to treat onchocerciasis.",
    "Silencing of Bcl2 is important for the maintenance and progression of tumors.",
    "CD4+ T-cells respond to IL-6 in autoimmune inflammation models.",
    "Venules have a thinner or absent smooth layer compared to arterioles.",
]

SAMPLE_PAIRS = [
    (
        "Cancer cells consume glucose through aerobic glycolysis.",
        "Targeting metabolic remodeling. Cancer cells acquire altered glucose metabolism.",
    ),
    (
        "Cancer cells consume glucose through aerobic glycolysis.",
        "Solar panels convert sunlight into electrical energy.",
    ),
    (
        "Ivermectin is used to treat onchocerciasis.",
        "Integrated control of neglected tropical diseases uses ivermectin for onchocerciasis.",
    ),
    (
        "Ivermectin is used to treat onchocerciasis.",
        "Long term pharmacotherapy for obesity and overweight.",
    ),
    (
        "Bcl2 is important for tumor maintenance.",
        "Antiapoptotic BCL-2 is required for maintenance of a model leukemia.",
    ),
]


def _create_cpu_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])


def _run_onnx_bi_encoder(model_dir: Path, texts: list[str]) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    session = _create_cpu_session(model_dir / "model_quantized.onnx")
    input_names = {inp.name for inp in session.get_inputs()}

    encoded = tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="np")
    ort_inputs = {k: v for k, v in encoded.items() if k in input_names}
    outputs = session.run(None, ort_inputs)
    cls_emb = outputs[0][:, 0, :].astype(np.float32)
    norms = np.linalg.norm(cls_emb, axis=1, keepdims=True)
    return cls_emb / np.clip(norms, 1e-12, None)


def _run_onnx_cross_encoder(model_dir: Path, pairs: list[tuple[str, str]]) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    session = _create_cpu_session(model_dir / "model_quantized.onnx")
    input_names = {inp.name for inp in session.get_inputs()}

    queries = [q for q, _ in pairs]
    docs = [d for _, d in pairs]
    encoded = tokenizer(
        queries,
        docs,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="np",
    )
    ort_inputs = {k: v for k, v in encoded.items() if k in input_names}
    logits = session.run(None, ort_inputs)[0]
    if logits.ndim == 2 and logits.shape[1] == 1:
        return logits[:, 0].astype(np.float32)
    if logits.ndim == 2 and logits.shape[1] >= 2:
        return logits[:, 1].astype(np.float32)
    return np.asarray(logits, dtype=np.float32).reshape(-1)


def _export_and_quantize(model_id: str, target_dir: Path, task: str) -> tuple[float, float]:
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if task == "feature-extraction":
        ort_model = ORTModelForFeatureExtraction.from_pretrained(model_id, export=True)
    elif task == "sequence-classification":
        ort_model = ORTModelForSequenceClassification.from_pretrained(model_id, export=True)
    else:
        raise ValueError(f"Unsupported task: {task}")

    ort_model.save_pretrained(str(target_dir))
    tokenizer.save_pretrained(str(target_dir))

    fp32_path = target_dir / "model.onnx"
    int8_path = target_dir / "model_quantized.onnx"
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["MatMul"],
    )

    fp32_mb = fp32_path.stat().st_size / (1024 * 1024)
    int8_mb = int8_path.stat().st_size / (1024 * 1024)
    return fp32_mb, int8_mb


def export_bge() -> dict[str, Any]:
    from sentence_transformers import SentenceTransformer

    fp32_mb, int8_mb = _export_and_quantize(
        BI_ENCODER_MODEL, ONNX_BI_ENCODER_DIR, "feature-extraction"
    )
    prefixed = [BGE_QUERY_PREFIX + q for q in SAMPLE_QUERIES]
    pt_model = SentenceTransformer(BI_ENCODER_MODEL, device="cpu")
    pt_vecs = np.asarray(
        pt_model.encode(prefixed, normalize_embeddings=True, convert_to_numpy=True),
        dtype=np.float32,
    )
    onnx_vecs = _run_onnx_bi_encoder(ONNX_BI_ENCODER_DIR, prefixed)
    cos_sims = np.sum(pt_vecs * onnx_vecs, axis=1)
    min_cos = float(np.min(cos_sims))
    mean_cos = float(np.mean(cos_sims))
    if min_cos < 0.98:
        raise RuntimeError(
            f"BGE ONNX INT8 cosine parity too low: min={min_cos:.4f} < 0.98"
        )
    return {
        "model": BI_ENCODER_MODEL,
        "status": "ok",
        "fp32_mb": round(fp32_mb, 2),
        "int8_mb": round(int8_mb, 2),
        "min_cosine_similarity": round(min_cos, 6),
        "mean_cosine_similarity": round(mean_cos, 6),
    }


def export_cross_encoder(model_id: str, target_dir: Path) -> dict[str, Any]:
    from sentence_transformers import CrossEncoder

    fp32_mb, int8_mb = _export_and_quantize(model_id, target_dir, "sequence-classification")
    pt_model = CrossEncoder(model_id, device="cpu")
    pt_scores = np.asarray(
        pt_model.predict(SAMPLE_PAIRS, show_progress_bar=False),
        dtype=np.float32,
    )
    onnx_scores = _run_onnx_cross_encoder(target_dir, SAMPLE_PAIRS)

    abs_diffs = np.abs(pt_scores - onnx_scores)
    pt_order = np.argsort(-pt_scores).tolist()
    onnx_order = np.argsort(-onnx_scores).tolist()
    corr = float(np.corrcoef(pt_scores, onnx_scores)[0, 1])

    if corr < 0.95 or pt_order != onnx_order:
        raise RuntimeError(
            f"{model_id} ONNX INT8 parity failed: pearson_r={corr:.4f}, "
            f"pt_order={pt_order}, onnx_order={onnx_order}"
        )

    return {
        "model": model_id,
        "status": "ok",
        "fp32_mb": round(fp32_mb, 2),
        "int8_mb": round(int8_mb, 2),
        "max_abs_diff": round(float(np.max(abs_diffs)), 4),
        "mean_abs_diff": round(float(np.mean(abs_diffs)), 4),
        "pearson_r": round(corr, 6),
        "pt_order": pt_order,
        "onnx_order": onnx_order,
        "order_match": pt_order == onnx_order,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and dynamically quantize models to ONNX.")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["bge", "minilm", "mxbai"],
        default=["bge", "minilm", "mxbai"],
        help="Models to export and quantize.",
    )
    args = parser.parse_args()

    results: dict[str, Any] = {}
    if "bge" in args.models:
        print(f"Exporting & quantizing {BI_ENCODER_MODEL}...")
        results["bge"] = export_bge()
        print(json.dumps(results["bge"], indent=2))

    if "minilm" in args.models:
        print(f"Exporting & quantizing {CROSS_ENCODER_MODEL}...")
        results["minilm"] = export_cross_encoder(CROSS_ENCODER_MODEL, ONNX_CROSS_ENCODER_DIR)
        print(json.dumps(results["minilm"], indent=2))

    if "mxbai" in args.models:
        print(f"Exporting & quantizing {MXBAI_CROSS_ENCODER_MODEL}...")
        try:
            results["mxbai"] = export_cross_encoder(
                MXBAI_CROSS_ENCODER_MODEL, ONNX_MXBAI_CROSS_ENCODER_DIR
            )
            print(json.dumps(results["mxbai"], indent=2))
        except Exception as exc:
            if ONNX_MXBAI_CROSS_ENCODER_DIR.exists():
                shutil.rmtree(ONNX_MXBAI_CROSS_ENCODER_DIR, ignore_errors=True)
            results["mxbai"] = {
                "model": MXBAI_CROSS_ENCODER_MODEL,
                "status": "fallback_pytorch",
                "error": f"{type(exc).__name__}: {exc}",
            }
            print(
                f"WARNING: {MXBAI_CROSS_ENCODER_MODEL} ONNX export/quantization failed; "
                f"will use PyTorch fallback. Error: {exc}"
            )

    summary_path = ONNX_BI_ENCODER_DIR.parent / "export_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    if summary_path.exists():
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
        existing.update(results)
        results = existing
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved ONNX export summary to {summary_path.resolve()}")


if __name__ == "__main__":
    main()
