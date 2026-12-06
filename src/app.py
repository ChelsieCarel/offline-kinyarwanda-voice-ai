import gc
import io
import json
import os
import tempfile
import time
import warnings

# Verrouillage strict du mode hors ligne (aucun accès réseau ou basculement cloud)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
warnings.filterwarnings("ignore")

import librosa
import nemo.collections.asr as nemo_asr
import numpy as np
import onnxruntime as ort
import psutil
import soundfile as sf
import streamlit as st
import torch
from transformers import AutoTokenizer


# ---------------------------------------------------------------------------
# Utilitaires système, mémoire et validation audio
# ---------------------------------------------------------------------------
def get_ram_usage_mb() -> float:
    process = psutil.Process(os.getpid())
    return round(process.memory_info().rss / (1024 * 1024), 2)


def find_cached_nemo_model() -> str:
    hf_cache = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
    for root, _, files in os.walk(hf_cache):
        for file in files:
            if file.endswith(".nemo") and "mbaza" in root.lower():
                return os.path.join(root, file)
    for root, _, files in os.walk(hf_cache):
        for file in files:
            if file.endswith(".nemo"):
                return os.path.join(root, file)
    raise FileNotFoundError(
        "Modèle Mbaza-ASR (.nemo) introuvable dans le cache local. "
        "Vérifiez le cache Hugging Face avant de couper Internet."
    )
def normalize_text(text: str) -> str:
    text = text.lower().strip()
    for ch in [".", ",", "?", "!", ";", ":", "\"", "(", ")", "-", "_"]:
        text = text.replace(ch, " ")
    return " ".join(text.split())

def validate_and_normalize_audio(
    audio_bytes: bytes,
    filename: str,
    silence_rms_threshold: float = 0.003,
    min_duration_sec: float = 0.4,
) -> tuple[str, float, float]:
    """
    Valide un flux audio, vérifie qu'il n'est ni invalide ni silencieux,
    et le normalise en WAV mono 16 kHz temporaire.
    Retourne : (chemin_wav_16k, duree_sec, niveau_rms)
    """
    if not audio_bytes or len(audio_bytes) < 64:
        raise ValueError("Fichier audio vide ou trop court pour contenir un signal valide.")

    try:
        # Tentative de lecture via soundfile puis librosa en fallback (MP3/OGG/WebM)
        bio = io.BytesIO(audio_bytes)
        try:
            data, sr = sf.read(bio, dtype="float32")
        except Exception:
            bio.seek(0)
            data, sr = librosa.load(bio, sr=None, mono=False)
    except Exception as exc:
        raise ValueError(
            f"Fichier audio invalide ou corrompu ({filename}). "
            f"Format non décodable localement : {exc}"
        ) from exc

    if data is None or data.size == 0:
        raise ValueError("Aucune donnée échantillonnée détectée dans le fichier audio.")

    # Conversion en mono si stéréo/multicanal
    if data.ndim > 1:
        data = np.mean(data, axis=-1)

    duration_sec = round(len(data) / float(sr), 2)
    if duration_sec < min_duration_sec:
        raise ValueError(
            f"Audio trop court ({duration_sec}s < {min_duration_sec}s). "
            "Veuillez enregistrer ou fournir un énoncé plus long."
        )

    # Calcul de l'énergie RMS pour détecter le silence complet ou quasi-complet
    rms = float(np.sqrt(np.mean(np.square(data))))
    if rms < silence_rms_threshold:
        raise ValueError(
            f"Fichier audio silencieux détecté (énergie RMS = {rms:.5f} < seuil {silence_rms_threshold}). "
            "Aucune parole audible à transcrire."
        )

    # Rééchantillonnage à 16 000 Hz requis par Mbaza-ASR
    if sr != 16000:
        data = librosa.resample(data, orig_sr=sr, target_sr=16000)

    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    sf.write(tmp_file.name, data, 16000, subtype="PCM_16")
    tmp_file.close()

    return tmp_file.name, duration_sec, round(rms, 5)


# ---------------------------------------------------------------------------
# Moteur d'inférence hors ligne (ASR + LLM ONNX)
# ---------------------------------------------------------------------------
class LocalVoiceEngine:
    def __init__(self, llm_dir: str = "models/gemma-4-e2b-onnx", num_threads: int = 4):
        self.llm_dir = llm_dir
        self.num_threads = num_threads
        self.asr_model = None
        self.tokenizer = None
        self.embed_sess = None
        self.decoder_sess = None
        self.embed_output_names = []
        self.decoder_inputs_meta = {}
        self.decoder_output_names = []

    def is_asr_loaded(self) -> bool:
        return self.asr_model is not None

    def is_llm_loaded(self) -> bool:
        return self.decoder_sess is not None and self.embed_sess is not None

    def load_asr(self) -> float:
        if self.is_asr_loaded():
            return 0.0
        nemo_path = find_cached_nemo_model()
        t0 = time.perf_counter()
        self.asr_model = nemo_asr.models.EncDecCTCModelBPE.restore_from(
            restore_path=nemo_path,
            map_location=torch.device("cpu"),
        )
        self.asr_model.eval()
        return round(time.perf_counter() - t0, 2)

    def unload_asr(self):
        if self.asr_model is not None:
            self.asr_model = None
            gc.collect()

    def load_llm(self) -> float:
        if self.is_llm_loaded():
            return 0.0
        embed_path = os.path.join(self.llm_dir, "onnx", "embed_tokens_q2f16.onnx")
        decoder_path = os.path.join(self.llm_dir, "onnx", "decoder_model_merged_q2f16.onnx")
        if not (os.path.exists(embed_path) and os.path.exists(decoder_path)):
            raise FileNotFoundError(
                f"Modèle LLM ONNX introuvable dans '{self.llm_dir}'. "
                "Vérifiez que les poids quantifiés locaux sont présents."
            )

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(self.llm_dir, local_files_only=True)

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = self.num_threads
        sess_options.inter_op_num_threads = 1
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.embed_sess = ort.InferenceSession(
            embed_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        self.decoder_sess = ort.InferenceSession(
            decoder_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        self.embed_output_names = [o.name for o in self.embed_sess.get_outputs()]
        self.decoder_inputs_meta = {i.name: i for i in self.decoder_sess.get_inputs()}
        self.decoder_output_names = [o.name for o in self.decoder_sess.get_outputs()]
        return round(time.perf_counter() - t0, 2)

    def unload_llm(self):
        if self.is_llm_loaded():
            self.embed_sess = None
            self.decoder_sess = None
            self.tokenizer = None
            gc.collect()

    def transcribe(self, wav_path: str) -> tuple[str, float]:
        t0 = time.perf_counter()
        with torch.no_grad():
            res = self.asr_model.transcribe([wav_path], verbose=False)
        latency = round(time.perf_counter() - t0, 3)
        first = res[0]
        text = (first.text if hasattr(first, "text") else str(first)).strip()
        return text, latency

    def _init_past_kv(self) -> dict:
        past = {}
        for name, meta in self.decoder_inputs_meta.items():
            if name.startswith("past_key_values."):
                shape = [
                    1 if idx == 0 else (dim if isinstance(dim, int) and dim > 0 else 0)
                    for idx, dim in enumerate(meta.shape)
                ]
                dtype = np.float16 if "float16" in meta.type else np.float32
                past[name] = np.zeros(tuple(shape), dtype=dtype)
        return past

    def generate_stream(
        self,
        prompt_text: str,
        max_new_tokens: int = 24,
        cancel_flag_key: str = "cancel_requested",
    ):
        """Générateur token par token permettant l'affichage progressif et l'annulation."""
        messages = [
            {"role": "user", "content": f"Answer briefly in Kinyarwanda: {prompt_text}"}
        ]
        if getattr(self.tokenizer, "chat_template", None):
            formatted = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            formatted = (
                f"<start_of_turn>user\n{messages[0]['content']}<end_of_turn>\n<start_of_turn>model\n"
            )

        input_ids = self.tokenizer(formatted, return_tensors="np")["input_ids"].astype(np.int64)
        total_seq_len = int(input_ids.shape[1])
        past_kv = self._init_past_kv()
        generated_tokens = []

        eos_ids = set()
        if self.tokenizer.eos_token_id is not None:
            eos_ids.add(int(self.tokenizer.eos_token_id))
        end_turn_id = self.tokenizer.convert_tokens_to_ids("<end_of_turn>")
        if isinstance(end_turn_id, int) and end_turn_id >= 0:
            eos_ids.add(end_turn_id)

        current_ids = input_ids
        t0 = time.perf_counter()

        for _ in range(max_new_tokens):
            if st.session_state.get(cancel_flag_key, False):
                break

            step_len = current_ids.shape[1]
            embed_out = self.embed_sess.run(None, {"input_ids": current_ids})
            embed_dict = dict(zip(self.embed_output_names, embed_out))

            feed = {
                "inputs_embeds": embed_dict["inputs_embeds"],
                "per_layer_inputs": embed_dict["per_layer_inputs"],
                "attention_mask": np.ones((1, total_seq_len), dtype=np.int64),
                "position_ids": np.arange(
                    total_seq_len - step_len, total_seq_len, dtype=np.int64
                )[None, :],
                "num_logits_to_keep": np.array(1, dtype=np.int64),
            }
            feed.update(past_kv)

            outputs = self.decoder_sess.run(None, feed)
            logits = outputs[0]

            for out_name, out_val in zip(self.decoder_output_names[1:], outputs[1:]):
                past_name = out_name.replace("present.", "past_key_values.", 1)
                if past_name in past_kv:
                    past_kv[past_name] = out_val

            next_token_id = int(np.argmax(logits[0, -1, :]))
            if next_token_id in eos_ids:
                break

            generated_tokens.append(next_token_id)
            partial_text = self.tokenizer.decode(
                generated_tokens, skip_special_tokens=True
            ).strip()
            elapsed = round(time.perf_counter() - t0, 2)
            yield partial_text, len(generated_tokens), elapsed

            current_ids = np.array([[next_token_id]], dtype=np.int64)
            total_seq_len += 1


def save_demo_log(entry: dict, log_path: str = "results/streamlit_demo_logs.json"):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logs = []
    if os.path.exists(log_path):
        try:
            with open(log_path, "r", encoding="utf-8") as f:
                logs = json.load(f)
        except Exception:
            logs = []
    logs.append(entry)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(logs, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Interface Utilisateur Streamlit
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Assistant Vocal Hors Ligne - Kinyarwanda",
    page_icon="🎙️",
    layout="wide",
)

# Initialisation de l'état persistant entre requêtes consécutives
if "engine" not in st.session_state:
    st.session_state.engine = LocalVoiceEngine()
if "history" not in st.session_state:
    st.session_state.history = []
if "cancel_requested" not in st.session_state:
    st.session_state.cancel_requested = False
if "input_reset_counter" not in st.session_state:
    st.session_state.input_reset_counter = 0

engine: LocalVoiceEngine = st.session_state.engine

# --- Barre latérale : Paramètres système & Architecture mémoire ---
with st.sidebar:
    st.header("⚙️ Configuration Hors Ligne")
    st.success("🔒 Mode 100 % Hors Ligne actif (`HF_HUB_OFFLINE=1`)\nAucun appel cloud autorisé.")

    memory_mode = st.radio(
        "Stratégie de chargement des modèles :",
        options=[
            "Séquentiel (économise la RAM : décharge ASR avant LLM)",
            "Simultané (garde ASR + LLM en RAM pour requêtes rapides)",
        ],
        index=0,
        help=(
            "Séquentiel : plafonne la RAM à ~2,64 Go en libérant l'ASR après transcription. "
            "Simultané : conserve les deux modèles en mémoire pour les requêtes consécutives."
        ),
    )
    is_sequential = memory_mode.startswith("Séquentiel")

    max_tokens = st.slider(
        "Nombre max de tokens générés (LLM) :",
        min_value=8,
        max_value=64,
        value=20,
        step=4,
    )

    st.divider()
    st.subheader("📊 État Mémoire Temps Réel")
    col_m1, col_m2 = st.columns(2)
    col_m1.metric("RAM Processus", f"{get_ram_usage_mb()} MB")
    col_m2.metric("Requêtes traitées", len(st.session_state.history))

    st.caption(
        f"**ASR en RAM :** {'✅ Chargé' if engine.is_asr_loaded() else '⚪ Déchargé'}  \n"
        f"**LLM en RAM :** {'✅ Chargé' if engine.is_llm_loaded() else '⚪ Déchargé'}"
    )

    if st.button("🧹 Libérer tous les modèles de la RAM", use_container_width=True):
        engine.unload_asr()
        engine.unload_llm()
        st.rerun()

# --- En-tête principal ---
st.title("🎙️ Application Vocale Hors Ligne — Kinyarwanda")
st.markdown(
    "**Pipeline local :** `Audio (16 kHz)` $\\rightarrow$ `Mbaza-ASR-Afrivoice-660h` "
    "$\\rightarrow$ `Gemma 4 E2B QAT ONNX (CPU)`"
)

# --- Zone 1 : Acquisition Audio (Microphone ou Fichier) ---
st.subheader("1. Entrée Vocale (Enregistrement ou Téléversement)")
tab_mic, tab_file = st.tabs(["🎤 Enregistrer au microphone", "📁 Téléverser un fichier audio"])

reset_key = st.session_state.input_reset_counter
audio_bytes = None
audio_name = None

with tab_mic:
    recorded_audio = st.audio_input(
        "Cliquez pour enregistrer votre question en kinyarwanda",
        key=f"mic_input_{reset_key}",
    )
    if recorded_audio is not None:
        audio_bytes = recorded_audio.getvalue()
        audio_name = "enregistrement_microphone.wav"

with tab_file:
    uploaded_file = st.file_uploader(
        "Choisissez un fichier audio (.wav, .mp3, .flac, .ogg)",
        type=["wav", "mp3", "flac", "ogg"],
        key=f"file_input_{reset_key}",
    )
    if uploaded_file is not None:
        audio_bytes = uploaded_file.getvalue()
        audio_name = uploaded_file.name
        st.audio(audio_bytes)

# --- Zone 2 : Option isolée de perturbation de transcription (Démonstration 5) ---
with st.expander("🧪 Option de démonstration : Simulation de propagation d'erreur ASR (isolée)"):
    st.info(
        "Cette option laisse la transcription ASR réelle intacte, mais permet d'envoyer une "
        "transcription perturbée au LLM afin d'illustrer comment une erreur ASR affecte la réponse finale."
    )
    simulate_asr_error = st.checkbox(
        "Activer la perturbation de transcription vers le LLM",
        value=False,
        key=f"sim_err_{reset_key}",
    )
    custom_perturbed_text = st.text_input(
        "Texte perturbé à injecter au LLM (laisser vide pour altérer automatiquement un mot de la transcription réelle) :",
        value="",
        key=f"perturbed_txt_{reset_key}",
    )

# --- Zone 3 : Contrôles d'exécution, d'annulation et de réinitialisation ---
col_run, col_cancel, col_reset = st.columns([2, 1, 1])

with col_run:
    run_clicked = st.button(
        "▶️ Lancer le traitement hors ligne",
        type="primary",
        use_container_width=True,
        disabled=(audio_bytes is None),
    )

with col_cancel:
    if st.button("⏹️ Annuler", use_container_width=True):
        st.session_state.cancel_requested = True
        st.warning("Demande d'annulation enregistrée...")

with col_reset:
    if st.button("🔄 Nouvelle requête", use_container_width=True):
        st.session_state.cancel_requested = False
        st.session_state.input_reset_counter += 1
        st.rerun()

# --- Exécution du Pipeline ---
if run_clicked and audio_bytes is not None:
    st.session_state.cancel_requested = False
    peak_ram_mb = get_ram_usage_mb()
    total_start = time.perf_counter()
    tmp_wav_path = None

    status_box = st.status("Initialisation du pipeline hors ligne...", expanded=True)

    try:
        # 1. Validation audio & détection de silence
        status_box.write("🔍 Validation du format audio et vérification du niveau sonore (RMS)...")
        tmp_wav_path, audio_dur_sec, rms_level = validate_and_normalize_audio(
            audio_bytes=audio_bytes, filename=audio_name
        )
        status_box.write(
            f"✅ Audio valide : **{audio_dur_sec} s** | Niveau sonore RMS : **{rms_level}**"
        )

        # 2. Étape ASR (Mbaza-ASR)
        status_box.write("🎧 Chargement et exécution de **Mbaza-ASR-Afrivoice-660h** (CPU)...")
        asr_load_sec = engine.load_asr()
        peak_ram_mb = max(peak_ram_mb, get_ram_usage_mb())

        asr_transcript, asr_latency_sec = engine.transcribe(tmp_wav_path)
        peak_ram_mb = max(peak_ram_mb, get_ram_usage_mb())
        rtf = round(asr_latency_sec / audio_dur_sec, 3) if audio_dur_sec > 0 else 0.0

        if not asr_transcript:
            raise ValueError(
                "La transcription ASR est vide : aucune parole intelligible n'a été reconnue."
            )

        status_box.write(
            f"✅ Transcription ASR terminée en **{asr_latency_sec} s** (RTF : {rtf}) | RAM : {peak_ram_mb} MB"
        )

        # Déchargement ASR si mode séquentiel sélectionné
        if is_sequential:
            engine.unload_asr()
            status_box.write("🧹 Modèle ASR déchargé de la RAM (mode séquentiel).")

        if st.session_state.cancel_requested:
            status_box.update(label="⏹️ Traitement annulé par l'utilisateur après l'ASR.", state="error")
            st.stop()

        # Préparation de l'entrée LLM (réelle vs perturbation isolée)
        llm_input_text = asr_transcript
        perturbation_applied = False
        if simulate_asr_error:
            perturbation_applied = True
            if custom_perturbed_text.strip():
                llm_input_text = custom_perturbed_text.strip()
            else:
                words = asr_transcript.split()
                if len(words) >= 2:
                    # Altération phonétique/lexicale simulée sur un mot clé
                    words[0] = words[0][::-1]
                    llm_input_text = " ".join(words)
                else:
                    llm_input_text = asr_transcript + " [ijambo ryangiritse]"

        # 3. Étape LLM (Gemma 4 E2B ONNX)
        status_box.write("🧠 Chargement et génération avec **Gemma 4 E2B QAT ONNX** (CPU)...")
        llm_load_sec = engine.load_llm()
        peak_ram_mb = max(peak_ram_mb, get_ram_usage_mb())

        st.subheader("2. Résultats du Traitement")
        col_res1, col_res2 = st.columns(2)

        with col_res1:
            st.markdown("**📝 Transcription ASR réelle (mesurée) :**")
            st.info(asr_transcript)
            if perturbation_applied:
                st.warning(f"**⚠️ Entrée perturbée envoyée au LLM (simulation) :**\n\n{llm_input_text}")

        with col_res2:
            st.markdown("**🤖 Réponse générée par Gemma 4 ONNX :**")
            response_placeholder = st.empty()
            response_placeholder.markdown("*Génération des tokens sur CPU en cours...*")

        final_response = ""
        tokens_count = 0
        llm_latency_sec = 0.0

        for partial_text, tok_num, elapsed in engine.generate_stream(
            prompt_text=llm_input_text,
            max_new_tokens=max_tokens,
            cancel_flag_key="cancel_requested",
        ):
            final_response = partial_text
            tokens_count = tok_num
            llm_latency_sec = elapsed
            peak_ram_mb = max(peak_ram_mb, get_ram_usage_mb())
            response_placeholder.success(
                f"{final_response}\n\n*(Tokens : {tokens_count}/{max_tokens} — {llm_latency_sec}s)*"
            )

        total_response_time_sec = round(time.perf_counter() - total_start, 2)
        was_cancelled = st.session_state.cancel_requested

        if was_cancelled:
            status_box.update(label="⏹️ Génération interrompue à la demande de l'utilisateur.", state="error")
        else:
            status_box.update(
                label=f"✅ Interaction complète terminée en {total_response_time_sec}s (Pic RAM : {peak_ram_mb} MB)",
                state="complete",
            )

        # Affichage des métriques de l'interaction
        st.subheader("3. Métriques de Performance de l'Interaction")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Temps total", f"{total_response_time_sec} s")
        m2.metric("Latence ASR / LLM", f"{asr_latency_sec}s / {llm_latency_sec}s")
        m3.metric("Pic RAM maximal", f"{peak_ram_mb} MB")
        m4.metric("Mode mémoire", "Séquentiel" if is_sequential else "Simultané")

        # Enregistrement dans l'historique de session et sur disque
        record = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "audio_file": audio_name,
            "audio_duration_sec": audio_dur_sec,
            "memory_strategy": "sequential" if is_sequential else "simultaneous",
            "asr_transcript_measured": asr_transcript,
            "perturbation_simulated": perturbation_applied,
            "llm_input_used": llm_input_text,
            "llm_response": final_response,
            "tokens_generated": tokens_count,
            "asr_latency_sec": asr_latency_sec,
            "llm_latency_sec": llm_latency_sec,
            "total_time_sec": total_response_time_sec,
            "peak_ram_mb": peak_ram_mb,
            "cancelled": was_cancelled,
        }
        st.session_state.history.insert(0, record)
        save_demo_log(record)

    except ValueError as user_err:
        status_box.update(label="⚠️ Fichier audio rejeté", state="error")
        st.error(f"**Erreur de validation audio :** {user_err}")
    except Exception as sys_err:
        status_box.update(label="❌ Erreur d'exécution", state="error")
        st.error(f"**Erreur système hors ligne :** {sys_err}")
    finally:
        if tmp_wav_path and os.path.exists(tmp_wav_path):
            try:
                os.remove(tmp_wav_path)
            except OSError:
                pass

# --- Historique des requêtes consécutives (Démonstration 4) ---
if st.session_state.history:
    st.divider()
    st.subheader("📜 Historique des Requêtes Consécutives (Session Active)")
    for idx, item in enumerate(st.session_state.history, start=1):
        label = (
            f"#{len(st.session_state.history) - idx + 1} | {item['audio_file']} "
            f"({item['total_time_sec']}s | Pic RAM : {item['peak_ram_mb']} MB | "
            f"{'Séquentiel' if item['memory_strategy'] == 'sequential' else 'Simultané'})"
        )
        if item["perturbation_simulated"]:
            label += " [🧪 Perturbation ASR simulée]"
        with st.expander(label, expanded=(idx == 1)):
            st.write(f"**Transcription ASR mesurée :** {item['asr_transcript_measured']}")
            if item["perturbation_simulated"]:
                st.write(f"**Texte perturbé envoyé au LLM :** {item['llm_input_used']}")
            st.write(f"**Réponse LLM :** {item['llm_response']}")