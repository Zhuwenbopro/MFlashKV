"""Replay deterministic Chinese token IDs on one SGLang attention DP.

Run both arms with the same --inputs path. The first invocation creates it.
Example: python -u hisparse_ab_client.py --url http://127.0.0.1:30180 --arm A
  --input-len 8192 --output-len 128 --batch 1 --repeat 1 --timeout 600
  --inputs prompts.json --out a.json
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import threading
import time
import urllib.error
import urllib.request
import uuid


def _json(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(ids):
    return hashlib.sha256(_json(ids).encode()).hexdigest()


def _check(test, message):
    if not test:
        raise ValueError(message)


def _ids(ids):
    _check(isinstance(ids, list) and all(type(x) is int and x >= 0 for x in ids), "invalid token IDs")
    return ids


def _post(url, body):
    return urllib.request.Request(url, data=_json(body).encode(),
                                  headers={"Content-Type": "application/json"})


def encoder(args):
    if args.tokenizer:
        from tokenizers import Tokenizer

        path = args.tokenizer
        tok = Tokenizer.from_file(str(path / "tokenizer.json" if path.is_dir() else path))
        return lambda text: tok.encode(text, add_special_tokens=False).ids

    def encode(text):
        for path in ("/tokenize", "/v1/tokenize"):
            req = _post(args.url + path, dict(prompt=text, add_special_tokens=False))
            try:
                with urllib.request.urlopen(req, timeout=args.timeout) as f:
                    reply = json.load(f)
            except urllib.error.HTTPError as e:
                if e.code == 404 and path == "/tokenize":
                    continue
                raise RuntimeError(f"{path} HTTP {e.code}: {e.read(500)!r}") from e
            ids = _ids(reply["tokens"])
            _check(reply.get("count", len(ids)) == len(ids), "tokenizer count mismatch")
            return ids

    return encode


def make_sample(encode, length, seed, index):
    """Put three lookup keys at reproducible, different offsets in each log."""
    rng = random.Random(f"c4-{seed}-{index}")
    intro = encode(f"<｜begin▁of▁sentence｜><｜User｜>这是第{index + 1}册巡检日志，请从中查找三条带核验码的记录。\n")
    ending = encode("\n日志到此结束。请先按青帆、白鹭、红枫的顺序写出各自的六位核验码，"
                    "再分段概括巡检中的常见现象和改进建议，写约五百字。<｜Assistant｜></think>")
    records = []
    for n in range(length // 20 + 12):
        place = rng.choice(("河口", "林场", "码头", "西桥", "泵站", "水库", "灯塔", "东堤"))
        state = rng.choice(("仪表读数平稳", "水面有少量浮叶", "信号曾短暂停顿", "雨后能见度下降"))
        action = rng.choice(("已复测并签字", "安排次日巡查", "增加一次抽样", "交由夜班复核"))
        records.append(f"第{n+1}条，{place}{rng.randrange(10,99)}号点，"
                       f"水温{rng.randrange(8,30)}度，{state}，{action}。\n")
    # Keep all filler tokenization requests below the model context limit.
    body = []
    for i in range(0, len(records), 64):
        body.extend(encode("".join(records[i:i + 64])))
        if len(body) >= length:
            break
    _check(len(body) >= length, "insufficient filler tokens")
    out, cursor, marks = list(intro), 0, []
    names = ["青帆", "白鹭", "红枫"]
    rng.shuffle(names)
    codes = rng.sample(range(100000, 1000000), 3)
    for i, name in enumerate(names):
        pos = int(length * (0.13 + 0.33 * i + rng.uniform(-0.045, 0.045)))
        if pos < len(out):
            raise ValueError("input too short for three lookup keys")
        n = pos - len(out)
        out.extend(body[cursor:cursor + n])
        cursor += n
        code = str(codes[i])
        phrase = encode(f"\n专项核验记录，{name}的核验码是{code}。\n")
        marks.append(dict(name=name, code=code, token_offset=pos, tokens=len(phrase)))
        out.extend(phrase)
    n = length - len(out) - len(ending)
    _check(n >= 0, "input too short for question")
    out.extend(body[cursor:cursor + n])
    out.extend(ending)
    _check(len(out) == length, "failed to construct exact prompt length")
    return dict(index=index, input_ids=out, input_sha256=digest(out), markers=marks)


def load_inputs(args):
    path = args.inputs
    if not path.exists():
        encode = encoder(args)
        rows = [make_sample(encode, args.input_len, args.seed, i) for i in range(args.batch)]
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as f:
            f.write(_json(dict(version=1, seed=args.seed, input_len=args.input_len, samples=rows)))
    doc = json.loads(path.read_text(encoding="utf-8"))
    _check((doc["version"], doc["seed"], doc["input_len"]) == (1, args.seed, args.input_len),
           "shared prompt seed, length or version mismatch")
    rows = doc["samples"][:args.batch]
    _check(len(rows) == args.batch, "not enough samples in the shared prompt file")
    for i, row in enumerate(rows):
        ids = _ids(row["input_ids"])
        _check(row["index"] == i and len(ids) == args.input_len and digest(ids) == row["input_sha256"],
               f"invalid prompt length or hash for sample {i}")
    _check(len({r["input_sha256"] for r in rows}) == args.batch, "duplicate prompts")
    return rows


def _parse_stream(lines, row, start, timeout):
    """Resolve both cumulative and incremental SGLang SSE streams."""
    chunks, meta, done = [], {}, False
    for line in lines:
        received = time.perf_counter() - start
        if received > timeout:
            raise TimeoutError("generation exceeded request deadline")
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            done = True
            break
        frame = json.loads(data)
        if frame.get("error"):
            raise RuntimeError(str(frame["error"]))
        meta = frame["meta_info"]
        row["meta_info"] = meta
        chunks.append((received * 1000, _ids(frame.get("output_ids") or []), frame.get("text") or ""))
    row["e2e_ms"] = 1000 * (time.perf_counter() - start)
    _check(done and chunks, "incomplete SSE stream")
    count = meta["completion_tokens"]
    frames = [(ms, ids, text) for ms, ids, text in chunks if ids]
    _check(bool(frames), "stream did not contain output_ids")
    cumulative = len(frames[-1][1]) == count
    output, timeline = [], []
    for ms, ids, _ in frames:
        if cumulative:
            _check(ids[:len(output)] == output, "inconsistent cumulative output")
            if len(ids) == len(output):
                continue
            output = ids
        else:
            output.extend(ids)
        timeline.append([ms, len(output)])
    first, last = timeline[0][0], timeline[-1][0]
    text = (next((s for _, _, s in reversed(chunks) if s), "") if cumulative
            else "".join(x[2] for x in chunks))
    row.update(output_ids=output, output_sha256=digest(output), text=text,
               generated=count, stream_mode="cumulative" if cumulative else "incremental",
               token_events=timeline, ttft_ms=first, last_token_ms=last,
               tpot_ms=(last - first) / (count - 1) if count > 1 and len(timeline) > 1 else None)
    _check(len(output) == count == row["output_len"], "output length mismatch")
    _check(meta["prompt_tokens"] == row["prompt"], "prompt count mismatch")
    _check(meta["dp_rank"] == row["rank"], "DP route mismatch")
    _check(meta.get("id", row["rid"]) == row["rid"], "request ID mismatch")
    _check((meta.get("finish_reason") or {}).get("type") == "length", "unexpected finish reason")


def generate(args, rep, sample, gate):
    i = sample["index"]
    rid = f"{args.arm}-b{args.batch}-r{rep}-i{i}"
    row = dict(arm=args.arm, repeat=rep, index=i, rid=rid, rank=args.dp_rank,
               prompt=args.input_len, output_len=args.output_len, input_sha256=sample["input_sha256"])
    request = _post(args.url + "/generate", dict(
        rid=rid, input_ids=sample["input_ids"], routed_dp_rank=args.dp_rank, stream=True,
        sampling_params=dict(temperature=0, ignore_eos=True, max_new_tokens=args.output_len),
    ))
    gate.wait(timeout=args.timeout)
    row["start"] = time.time()
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=args.timeout) as f:
            _parse_stream(f, row, start, args.timeout)
        row["ok"] = True
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, urllib.error.HTTPError):
            message += " " + exc.read(1000).decode(errors="replace")
        row.update(ok=False, error=message)
    end = time.perf_counter()
    row["end"] = time.time()
    return start, end, row


def _metrics(args):
    if args.no_metrics:
        return None
    try:
        with urllib.request.urlopen(args.url + "/metrics", timeout=min(args.timeout, 8)) as f:
            return f.read().decode("utf-8", errors="replace")
    except OSError as exc:
        return {"unavailable": str(exc)}


def run(args):
    samples = load_inputs(args)
    run_id = uuid.uuid4().hex[:16]
    report = dict(arm=args.arm, run_id=run_id, url=args.url, rank=args.dp_rank,
                  input_len=args.input_len, output_len=args.output_len, batch=args.batch,
                  repeat=args.repeat, seed=args.seed, inputs=str(args.inputs),
                  samples=[{k: v for k, v in s.items() if k != "input_ids"} for s in samples],
                  requests=[], rounds=[], ok=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + "." + run_id + ".tmp")

    def save():
        tmp.write_text(_json(report), encoding="utf-8")
        tmp.replace(args.out)

    print("input_sha256", [s["input_sha256"] for s in samples], flush=True)
    report["metrics_before"] = _metrics(args)
    try:
        with cf.ThreadPoolExecutor(max_workers=args.batch) as executor:
            for rep in range(1, args.repeat + 1):
                gate = threading.Barrier(args.batch)
                jobs = [executor.submit(generate, args, rep, s, gate) for s in samples]
                batch = [job.result() for job in jobs]
                rows = [r for _, _, r in batch]
                report["requests"].extend(rows)
                first = min(t for t, _, _ in batch)
                last = max(t for _, t, _ in batch)
                summary = dict(repeat=rep, wall_s=last - first,
                               skew_ms=(max(t for t, _, _ in batch) - first) * 1000,
                               ok=all(r["ok"] for r in rows))
                if summary["ok"]:
                    tpots = [r["tpot_ms"] for r in rows if r["tpot_ms"] is not None]
                    summary.update(ttft_ms=statistics.mean(r["ttft_ms"] for r in rows),
                                   tpot_ms=statistics.mean(tpots) if len(tpots) == len(rows) else None,
                                   output_tps=sum(r["generated"] for r in rows) / (last - first))
                report["rounds"].append(summary)
                print(_json(summary), flush=True)
                save()
                if not summary["ok"]:
                    raise RuntimeError([r["error"] for r in rows if not r["ok"]])
        report["ok"] = True
    finally:
        report["metrics_after"] = _metrics(args)
        save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--input-len", type=int, default=8192)
    parser.add_argument("--output-len", type=int, default=128)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--dp-rank", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, help="local tokenizer.json or its directory")
    parser.add_argument("--no-metrics", action="store_true")
    args = parser.parse_args()
    args.url = args.url.rstrip("/")
    if min(args.input_len, args.output_len, args.batch, args.repeat) <= 0 or args.dp_rank < 0:
        parser.error("lengths and batch counts must be positive, rank nonnegative")
    if not 0 < args.timeout < math.inf or args.inputs.resolve() == args.out.resolve():
        parser.error("use a finite positive timeout and different --inputs and --out paths")
    run(args)


if __name__ == "__main__":
    main()
