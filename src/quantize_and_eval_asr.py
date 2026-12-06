import gc
import json
import os
import time
import warnings

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
warnings.filterwarnings("ignore")

import jiwer
import nemo.collections.asr as nemo_asr
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import psutil
import soundfile as sf
import torch


def get_ram_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    for ch in [".", ",", "?", "!", ";", ":", "\"", "(", ")", "-", "_"]:
        text = text.replace(ch, " ")
    return " ".join(text.split())


def find_cached_nemo_model() -> str:
    hf_cache = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
    for root, _, files in os.walk(hf_cache):
        for file in files:
            if file.endswith(".nemo") and "mbaza" in root.lower():
                return os.path.join(root, file)
    raise FileNotFoundError("Modèle Mbaza-ASR .nemo introuvable dans le cache local.")


def greedy_ctc_decode(log_probs: np.ndarray, vocab: list[str], blank_id: int) -> str:
    pred_ids = np.argmax(log_probs[0], axis=-1).tolist()
    tokens = []
    prev_id = None
    for idx in pred_ids:
        if idx != blank_id and idx != prev_id and 0 <= idx < len(vocab):
            tokens.append(vocab[idx])
        prev_id = idx
    return "".join(tokens).replace("▁", " ").strip()


def extract_audio_path(item: dict) -> str:
    for v in item.values():
        if isinstance(v, str) and v.lower().endswith(".wav"):
            return v
    raise KeyError(f"Aucun chemin .wav trouvé dans l'entrée : {item}")


def extract_ref_text(item: dict) -> str:
    for k in ("reference_text", "reference", "text", "transcript", "sentence"):
        if k in item and isinstance(item[k], str):
            return item[k]
    for v in item.values():
        if isinstance(v, str) and not v.lower().endswith(".wav"):
            return v
    return ""


def run_asr_quantization_experiment(
    eval_json_path: str = "data/eval_dataset.json",
    fp32_onnx_path: str = "models/mbaza_asr_fp32.onnx",
    int8_onnx_path: str = "models/mbaza_asr_int8.onnx",
    output_json_path: str = "results/asr_quantized_results.json",
):
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    nemo_path = find_cached_nemo_model()
    baseline_nemo_mb = round(os.path.getsize(nemo_path) / (1024 * 1024), 2)

    model = nemo_asr.models.EncDecCTCModelBPE.restore_from(
        restore_path=nemo_path, map_location=torch.device("cpu")
    )
    model.eval()
    vocab = list(model.decoder.vocabulary)
    blank_id = len(vocab)

    if not os.path.exists(fp32_onnx_path):
        model.export(fp32_onnx_path)
    fp32_onnx_mb = round(os.path.getsize(fp32_onnx_path) / (1024 * 1024), 2)

    q_start = time.perf_counter()
    if not os.path.exists(int8_onnx_path):
        quantize_dynamic(
            model_input=fp32_onnx_path,
            model_output=int8_onnx_path,
            weight_type=QuantType.QUInt8,
        )
    quantization_duration_sec = round(time.perf_counter() - q_start, 2)
    int8_onnx_mb = round(os.path.getsize(int8_onnx_path) / (1024 * 1024), 2)
    disk_reduction_pct = round(
        ((int8_onnx_mb - baseline_nemo_mb) / baseline_nemo_mb) * 100, 2
    )

    preprocessor = model.preprocessor
    preprocessor.eval()
    del model.encoder, model.decoder
    gc.collect()

    ram_before = get_ram_mb()
    load_t0 = time.perf_counter()
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    ort_sess = ort.InferenceSession(
        int8_onnx_path, sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    quantized_load_sec = round(time.perf_counter() - load_t0, 2)
    peak_ram_mb = get_ram_mb()

    input_names = [i.name for i in ort_sess.get_inputs()]

    with open(eval_json_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    samples = dataset.get("asr_samples", [])
    refs_all = []
    hyps_all = []
    total_audio_sec = 0.0
    total_infer_sec = 0.0
    per_sample = []

    def infer_one(wav_path: str) -> tuple[str, float]:
        audio_np, sr = sf.read(wav_path, dtype="float32")
        if audio_np.ndim > 1:
            audio_np = np.mean(audio_np, axis=-1)
        t0 = time.perf_counter()
        with torch.no_grad():
            sig = torch.from_numpy(audio_np).unsqueeze(0)
            sig_len = torch.tensor([sig.shape[1]], dtype=torch.long)
            processed_signal, processed_len = preprocessor(
                input_signal=sig, length=sig_len
            )
            ort_inputs = {
                input_names[0]: processed_signal.numpy(),
                input_names[1]: processed_len.numpy(),
            }
            log_probs = ort_sess.run(None, ort_inputs)[0]
        elapsed = time.perf_counter() - t0
        text = greedy_ctc_decode(log_probs, vocab, blank_id)
        return text, elapsed

    print(f"Évaluation ONNX INT8 sur {len(samples)} extraits (1 warm-up + mesures)...")
    _ = infer_one(extract_audio_path(samples[0]))

    for idx, item in enumerate(samples, start=1):
        audio_path = extract_audio_path(item)
        ref_raw = extract_ref_text(item)
        dur = sf.info(audio_path).duration

        pred_raw, infer_sec = infer_one(audio_path)
        peak_ram_mb = max(peak_ram_mb, get_ram_mb())

        ref_norm = normalize_text(ref_raw)
        pred_norm = normalize_text(pred_raw)

        refs_all.append(ref_norm)
        hyps_all.append(pred_norm)
        total_audio_sec += dur
        total_infer_sec += infer_sec

        sample_wer = round(jiwer.wer(ref_norm, pred_norm) * 100, 2)
        per_sample.append(
            {
                "id": idx,
                "audio": audio_path,
                "duration_sec": round(dur, 2),
                "inference_sec": round(infer_sec, 3),
                "wer_pct": sample_wer,
                "reference": ref_raw,
                "prediction_int8": pred_raw,
            }
        )

    global_wer_pct = round(jiwer.wer(refs_all, hyps_all) * 100, 2)
    global_rtf = round(total_infer_sec / total_audio_sec, 3)

    summary = {
        "optimization_method": "NeMo ONNX Export + ONNX Runtime Dynamic INT8 Quantization (QUInt8)",
        "artifact_path": int8_onnx_path,
        "comparison": {
            "disk_size_mb": {
                "baseline_nemo_fp32": baseline_nemo_mb,
                "exported_onnx_fp32": fp32_onnx_mb,
                "optimized_onnx_int8": int8_onnx_mb,
                "variation_vs_baseline_pct": disk_reduction_pct,
            },
            "load_time_sec": {
                "optimized_onnx_int8": quantized_load_sec,
            },
            "peak_ram_mb": {
                "ram_before_mb": ram_before,
                "optimized_onnx_int8": peak_ram_mb,
            },
            "inference_speed_rtf": {
                "optimized_onnx_int8": global_rtf,
            },
            "quality_wer_pct": {
                "optimized_onnx_int8": global_wer_pct,
            },
        },
        "samples": per_sample,
    }

    with open(output_json_path, "w", encoding="utf-8") as out:
        json.dump(summary, out, ensure_ascii=False, indent=2)

    print("=" * 65)
    print("RÉSULTATS QUANTIFICATION ASR (ONNX INT8 DYNAMIQUE)")
    print(f"- Taille disque : {baseline_nemo_mb} MB -> {int8_onnx_mb} MB ({disk_reduction_pct}%)")
    print(f"- Temps charg.  : {quantized_load_sec} s")
    print(f"- Pic RAM       : {peak_ram_mb} MB")
    print(f"- RTF global    : {global_rtf}")
    print(f"- WER global    : {global_wer_pct} %")
    print(f"- Sauvegardé    : {output_json_path}")


if __name__ == "__main__":
    run_asr_quantization_experiment()