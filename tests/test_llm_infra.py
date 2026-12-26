import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.ollama_client import OllamaClient
from scripts.seed_ollama_store import APPROVED_MANIFEST_SHA256, seed


class OllamaInfrastructureTests(unittest.TestCase):
    def test_models_and_stream_usage(self):
        client = OllamaClient("http://ollama.test/")
        with patch("urllib.request.urlopen", return_value=io.BytesIO(b'{"models":[{"name":"qwen3:1.7b"}]}')):
            self.assertEqual(client.models(), {"qwen3:1.7b": None})
        stream = (
            b'{"message":{"content":"Iris"},"done":false}\n'
            b'{"message":{"content":""},"done":true,"eval_count":4,"prompt_eval_count":6}\n'
        )
        with patch("urllib.request.urlopen", return_value=io.BytesIO(stream)) as request:
            result = client.chat("qwen3:1.7b", "Explain Iris")
        self.assertEqual(request.call_args.args[0].full_url, "http://ollama.test/api/chat")
        payload = json.loads(request.call_args.args[0].data)
        self.assertIs(payload["think"], False)
        self.assertEqual(result["answer"], "Iris")
        self.assertEqual(result["output_tokens"], 4)
        self.assertGreaterEqual(result["elapsed_seconds"], result["ttft_seconds"])

    def test_missing_usage_fails(self):
        stream = b'{"message":{"content":"Hi"},"done":true}\n'
        with patch("urllib.request.urlopen", return_value=io.BytesIO(stream)), self.assertRaises(ValueError):
            OllamaClient().chat("qwen3:1.7b", "Hello")

    def test_ttft_starts_at_answer_not_thinking(self):
        stream = (
            b'{"message":{"thinking":"Reasoning"},"done":false}\n'
            b'{"message":{"content":" "},"done":false}\n'
            b'{"message":{"content":"Answer"},"done":false}\n'
            b'{"message":{"content":""},"done":true,"eval_count":8}\n'
        )
        with (
            patch("urllib.request.urlopen", return_value=io.BytesIO(stream)),
            patch("scripts.ollama_client.time.perf_counter", side_effect=[10.0, 13.0, 15.0]),
        ):
            result = OllamaClient().chat("qwen3:1.7b", "Hello")
        self.assertEqual(result["ttft_seconds"], 3.0)
        self.assertEqual(result["answer"], " Answer")

    def test_thinking_only_or_blank_answer_fails(self):
        stream = (
            b'{"message":{"thinking":"Reasoning"},"done":false}\n'
            b'{"message":{"content":"  "},"done":true,"eval_count":8}\n'
        )
        with (
            patch("urllib.request.urlopen", return_value=io.BytesIO(stream)),
            self.assertRaisesRegex(ValueError, "no answer content"),
        ):
            OllamaClient().chat("qwen3:1.7b", "Hello")

    def test_seed_checks_hash_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / "source", root / "destination"
            content = b"synthetic model"
            digest = hashlib.sha256(content).hexdigest()
            (source / "blobs").mkdir(parents=True)
            (source / "blobs" / f"sha256-{digest}").write_bytes(content)
            manifest = source / "manifests/registry.ollama.ai/library/qwen3/1.7b"
            manifest.parent.mkdir(parents=True)
            descriptor = {"digest": f"sha256:{digest}"}
            manifest.write_text(json.dumps({"config": descriptor, "layers": [descriptor]}), encoding="utf-8")
            manifest_digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
            with patch.dict(APPROVED_MANIFEST_SHA256, {"qwen3:1.7b": manifest_digest}):
                seed(source, destination, "qwen3:1.7b")
                self.assertEqual((destination / manifest.relative_to(source)).read_bytes(), manifest.read_bytes())
                with self.assertRaisesRegex(ValueError, "empty"):
                    seed(source, destination, "qwen3:1.7b")
                (source / "blobs" / f"sha256-{digest}").write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "Blob checksum"):
                    seed(source, root / "other", "qwen3:1.7b")

    def test_unapproved_manifest_is_rejected_before_copying(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / "source", root / "destination"
            manifest = source / "manifests/registry.ollama.ai/library/qwen3/1.7b"
            manifest.parent.mkdir(parents=True)
            manifest.write_bytes(b"tampered manifest")
            with self.assertRaisesRegex(ValueError, "Manifest checksum"):
                seed(source, destination, "qwen3:1.7b")
            self.assertFalse(destination.exists())
            with self.assertRaisesRegex(ValueError, "no approved manifest"):
                seed(source, destination, "llama3.2:3b")
            self.assertFalse(destination.exists())
