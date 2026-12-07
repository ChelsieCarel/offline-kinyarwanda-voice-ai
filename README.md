# Assistant Vocal 100 % Hors Ligne pour le Kinyarwanda (Mbaza-ASR + Gemma 4 ONNX)

Application vocale locale et autonome conçue pour fonctionner **sans connexion Internet** et **sans carte graphique (GPU)** sur un ordinateur portable standard sous contrainte matérielle (Intel Core i5-1145G7, 16 Go RAM, ~8 Go d'espace disque libre).

* **Démonstration vidéo :** (https://drive.google.com/file/d/1jfxYvr1wWb7Ev3GfMmK1ADjMNR5UBRUP/view?usp=sharing)
* **Rapport Technique PDF :** (https://drive.google.com/file/d/1yDIPsOWQkr1MWt9id6qE2-3MSe7i4u7F/view?usp=sharing)
* **Modèle de reconnaissance vocale (ASR) :** `DigitalUmuganda/Mbaza-ASR-Afrivoice-660h` (référence `FP32` et version optimisée localement `ONNX INT8`)
* **Modèle de compréhension et réponse (LLM) :** `onnx-community/gemma-4-E2B-it-qat-mobile-ONNX` (exécuté via ONNX Runtime CPU)

---

## 1. Architecture et Organisation du Dépôt

* `src/run_asr_benchmark.py` : Évaluation individuelle du modèle vocal de référence (`Mbaza-ASR FP32`).
* `src/quantize_and_eval_asr.py` : Export ONNX et quantification dynamique `INT8` (`QUInt8`) de `Mbaza-ASR`, suivis de son évaluation comparative.
* `src/run_llm_benchmark.py` : Évaluation individuelle du modèle de réponse (`Gemma 4 E2B ONNX`) sur 5 consignes fixes en kinyarwanda.
* `src/pipeline.py` : Pipeline complet 100 % hors ligne (`HF_HUB_OFFLINE=1`) enchaînant ASR et LLM avec libération séquentielle de la RAM.
* `src/app.py` : Interface web locale **Streamlit** (enregistrement micro, téléversement audio, gestion du silence/fichiers invalides, modes mémoire séquentiel/simultané, simulateur isolé d'erreur ASR).
* `tests/test_pipeline_checks.py` : Contrôles automatisés vérifiant le calcul du WER et le rejet des fichiers corrompus ou silencieux.
* `data/eval_dataset.json` : Jeu d'évaluation verrouillé (11 extraits audio AfriVoice avec transcriptions vérifiées + 5 consignes LLM).
* `results/` : Journaux JSON bruts de toutes les mesures (`asr_benchmark_results.json`, `asr_quantized_results.json`, `llm_benchmark_results.json`, `pipeline_e2e_results.json`, `streamlit_demo_logs.json`).

---

## 2. Environnement Matériel, Logiciel et Dépendances

| Composant | Spécification utilisée |
| :--- | :--- |
| **Processeur** | Intel Core i5-1145G7 (x86_64, 4 cœurs, CPU uniquement) |
| **Mémoire vive (RAM)** | 16 Go |
| **Stockage disponible** | ~8 Go libres sur disque |
| **Système d'exploitation** | Windows 10 Professionnel (64 bits) |
| **Langage et moteurs** | Python 3.11, PyTorch (CPU), ONNX Runtime (`CPUExecutionProvider`), Streamlit |
| **Bibliothèques clés** | `nemo_toolkit[asr]`, `torch`, `onnxruntime`, `transformers`, `streamlit`, `soundfile`, `librosa`, `jiwer`, `psutil` |

---

## 3. Commandes Reproductibles (Installation, Transformation et Exécution)

### Étape 1 : Installation de l'environnement (Internet requis uniquement ici)

```powershell
git clone [https://github.com/ChelsieCarel/offline-kinyarwanda-voice-ai.git](https://github.com/ChelsieCarel/offline-kinyarwanda-voice-ai.git)
cd offline-kinyarwanda-voice-ai
python -m venv env
.\env\Scripts\Activate.ps1
pip install -r requirements.txt

```
### Étape 2 : Évaluation des modèles de référence

```powershell
python src/run_asr_benchmark.py
python src/run_llm_benchmark.py
```

### Étape 3 : Quantification locale du modèle vocal (NeMo FP32 -> ONNX INT8)

```powershell
python src/quantize_and_eval_asr.py
```

### Étape 4 : Exécution 100 % hors ligne (Application Streamlit, Pipeline CLI et Tests)

```powershell
# Lancer l'interface utilisateur locale Streamlit
streamlit run src/app.py --server.address 127.0.0.1

# Ou exécuter le pipeline en ligne de commande
python src/pipeline.py --audio data/audio/kin_afrivoice_test_02.wav --max-tokens 20

# Lancer les contrôles automatisés (WER, détection de silence et fichiers invalides)
python tests/test_pipeline_checks.py
```

## 4. Résultats Mesurés et Comparaison des Optimisations

### A: Optimisation du modèle vocal (Mbaza-ASR-Afrivoice-660h sur 11 extraits audio)

|Métrique |Ligne de base (NeMo FP32) |Modèle optimisé (ONNX INT8) | Variation|
| :--- | :--- |:--- | :--- |
| Taille sur disque	 |464,16 Mo	| 137,26 Mo	| -70,43 %| 
| Temps de chargement  |	2,32 s| 	1,71 s| 	-26,29 %| 
| Pic mémoire (RAM)	 |1 580,00 Mo	| 1 606,85 Mo| 	+1,70 %| 
| Vitesse (RTF global)  |	0,187| 	0,107| 	-42,78 % (plus rapide)| 
| Qualité (WER global) |	4,96 %| 	4,96 %| 	0,00 % (aucune perte)| 


### B: Performances du modèle de réponse (Gemma 4 E2B QAT ONNX) et du Pipeline Complet

|Configuration testée| 	Temps de chargement	| Vitesse / Latence	| Pic mémoire (RAM)|
| :--- | :--- |:--- | :--- |
|LLM seul (5 prompts, 20 tokens max)| 8,65 s|	0,21 tok/s (moy. 89,87 s)	|1 867,85 Mo (1,87 Go)|
|Pipeline CLI complet (test_02.wav)| 	7,05 s| 	74,17 s (ASR 1,24 s + LLM 72,93 s)	|2 644,41 Mo (2,64 Go)|
|Application Streamlit (3 requêtes suivies)| 	Séquentiel| 	260,2 s à 332,3 s / requête	| 2 658,53 Mo (2,66 Go)|



## 5. Choix d'Architecture et Limites Observées

* **Gestion séquentielle de la RAM** : L'application libère automatiquement Mbaza-ASR de la mémoire (gc.collect()) avant de charger Gemma 4 ONNX, maintenant la consommation maximale autour de 2,65 Go sur un PC de 16 Go.

* **Compromis CPU vs NPU**: La quantification INT8 rend la reconnaissance vocale quasi instantanée (RTF = 0,107). En revanche, le modèle Gemma 4 E2B q2f16 effectue des conversions logicielles FP16 vers FP32 sur processeur x86 standard (~0,21–0,27 tok/s) et présente des répétitions lexicales en kinyarwanda. Une conversion au format GGUF INT4 pur CPU ou un déploiement sur smartphone doté d'un NPU dédié résoudrait ce goulot d'étranglement.

---



