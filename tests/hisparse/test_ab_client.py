"""Run the A/B client against simulated tokenizer and SSE responses."""
import importlib.util
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[2] / "examples" / "hcu" / "hisparse_ab_client.py"
SPEC = importlib.util.spec_from_file_location("hisparse_ab_client", SCRIPT)
client = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(client)


def stream(rid="test", prompt=8192, rank=0, cumulative=True):
    frames = []
    ids = [9, 10, 10]
    for i, token in enumerate(ids):
        meta = dict(id=rid, prompt_tokens=prompt, dp_rank=rank, completion_tokens=i + 1)
        if i == 2:
            meta["finish_reason"] = {"type": "length"}
        frame = dict(output_ids=ids[:i + 1] if cumulative else [token],
                     text="甲乙乙"[:i + 1] if cumulative else "甲乙乙"[i], meta_info=meta)
        frames.append(b"data: " + json.dumps(frame).encode() + b"\n")
    frames.append(b"data: [DONE]\n")
    return frames


class ClientTest(unittest.TestCase):
    def test_timing_and_output_modes(self):
        for cumulative in (True, False):
            row = dict(output_len=3, prompt=8192, rank=0, rid="test")
            with patch.object(client.time, "perf_counter", side_effect=[1, 2, 4, 7, 7]):
                client._parse_stream(stream(cumulative=cumulative), row, 0, 10)
            self.assertEqual(row["output_ids"], [9, 10, 10])
            self.assertEqual(row["text"], "甲乙乙")
            self.assertEqual(row["ttft_ms"], 1000)
            self.assertEqual(row["tpot_ms"], 1500)
            self.assertEqual(row["last_token_ms"], 4000)
            self.assertEqual(row["e2e_ms"], 7000)

    def test_stream_validation(self):
        for lines in (stream(rank=1), stream(prompt=8191), stream(rid="wrong"), stream()[:-1]):
            row = dict(output_len=3, prompt=8192, rank=0, rid="test")
            with self.assertRaises(ValueError):
                client._parse_stream(lines, row, client.time.perf_counter(), 10)
        with self.assertRaises(TimeoutError):
            client._parse_stream(stream(), {}, client.time.perf_counter() - 2, 1)

    def test_both_lengths_and_offsets(self):
        for length in (8192, 16384):
            def encode(s):
                return list(map(ord, s))

            sample = client.make_sample(encode, length, 123, 0)
            ids = sample["input_ids"]
            self.assertEqual(len(ids), length)
            self.assertEqual(sample, client.make_sample(encode, length, 123, 0))
            self.assertNotEqual(sample["input_sha256"],
                                client.make_sample(encode, length, 123, 1)["input_sha256"])
            for marker in sample["markers"]:
                start = marker["token_offset"]
                text = "".join(map(chr, ids[start:start + marker["tokens"]]))
                self.assertIn(marker["name"], text)
                self.assertIn(marker["code"], text)

    def test_paired_concurrent_replay_with_shared_manifest(self):
        calls = {}

        def server(req, timeout):
            if isinstance(req, str):
                self.assertTrue(req.endswith("/metrics"))
                return io.BytesIO(b"sglang:test 4")
            body = json.loads(req.data)
            if req.full_url.endswith("/tokenize"):
                ids = list(map(ord, body["prompt"]))
                return io.BytesIO(json.dumps(dict(tokens=ids, count=len(ids))).encode())
            self.assertTrue(req.full_url.endswith("/generate"))
            rid = body["rid"]
            self.assertEqual(body["routed_dp_rank"], 0)
            self.assertTrue(body["stream"])
            self.assertEqual(body["sampling_params"], dict(temperature=0, ignore_eos=True, max_new_tokens=3))
            calls[rid] = body["input_ids"]
            return io.BytesIO(b"".join(stream(rid=rid)))

        with TemporaryDirectory() as folder, patch.object(client.urllib.request, "urlopen", server):
            root = Path(folder)
            args = SimpleNamespace(inputs=root / "shared.json", tokenizer=None, url="http://local",
                                   input_len=8192, output_len=3, batch=2, repeat=2, seed=123,
                                   timeout=10, no_metrics=False, dp_rank=0)
            for arm in ("bench-A", "trace-B"):
                args.arm, args.out = arm, root / f"{arm}.json"
                client.run(args)
                report = json.loads(args.out.read_text(encoding="utf-8"))
                self.assertTrue(report["ok"])
                self.assertEqual(report["metrics_after"], "sglang:test 4")
                self.assertEqual(len(report["rounds"]), 2)
                self.assertEqual(len(report["requests"]), 4)
                for r in report["requests"]:
                    self.assertEqual(r["input_sha256"], client.digest(calls[r["rid"]]))
            self.assertEqual(len(calls), 8)
            for i in range(2):
                self.assertEqual(calls[f"bench-A-b2-r1-i{i}"], calls[f"trace-B-b2-r2-i{i}"])
            raw = json.loads(args.inputs.read_text(encoding="utf-8"))
            raw["samples"][0]["input_ids"][0] += 1
            args.inputs.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                client.load_inputs(args)


if __name__ == "__main__":
    unittest.main()
