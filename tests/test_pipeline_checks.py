import io
import os
import sys
import unittest
import wave
import jiwer
import numpy as np

# Permet d'importer les fonctions de src/
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from app import normalize_text, validate_and_normalize_audio


class TestOfflineVoicePipelineChecks(unittest.TestCase):
    def test_wer_calculation_consistency(self):
        """Vérifie le calcul exact du WER après normalisation symétrique."""
        ref = normalize_text("Inkoko zifite ibara ry'umweru.")
        hyp_exact = normalize_text("inkoko zifite ibara ry'umweru")
        hyp_one_error = normalize_text("inkoko zifite ibara ry'umutuku")

        self.assertEqual(jiwer.wer(ref, hyp_exact), 0.0)
        self.assertAlmostEqual(jiwer.wer(ref, hyp_one_error), 0.25, places=2)

    def test_reject_corrupted_audio_file(self):
        """Vérifie qu'un fichier texte renommé en .wav est rejeté proprement."""
        fake_wav = b"Ceci n'est pas un fichier audio valide"
        with self.assertRaises(ValueError) as ctx:
            validate_and_normalize_audio(fake_wav, "corrompu.wav")
        self.assertIn("invalide", str(ctx.exception).lower())

    def test_reject_silent_audio_file(self):
        """Vérifie qu'un enregistrement totalement silencieux est bloqué avant l'ASR."""
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            silent_samples = np.zeros(16000 * 2, dtype=np.int16)  # 2 secondes de silence
            wf.writeframes(silent_samples.tobytes())

        with self.assertRaises(ValueError) as ctx:
            validate_and_normalize_audio(buf.getvalue(), "silence.wav")
        self.assertIn("silencieux", str(ctx.exception).lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)