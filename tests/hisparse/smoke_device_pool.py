"""HIP Graph replay vs the CPU C4 oracle. No physical SSD required."""

import json
from types import SimpleNamespace

import torch

from mflashkv.c4_blocks import ROW_BYTES, pack_row
from mflashkv.device_c4 import DeviceC4HostPool
from mflashkv.sglang_hisparse import TieredC4HostPool

B, K, N, L = 4, 512, 17, 2


def fixture():
    initial = [torch.randint(256, (36, ROW_BYTES), dtype=torch.uint8) for _ in range(L)]
    pair = []
    for gpu in (False, True):
        cls = DeviceC4HostPool if gpu else TieredC4HostPool
        p = SimpleNamespace(
            page_size=64,
            bytes_per_page_padded=ROW_BYTES,
            kv_buffer=[x.cuda() for x in initial] if gpu else initial,
        )
        store = cls(
            config=dict(backend="hcu_memory" if gpu else "memory", ddr_rows_per_layer=B + 3),
            device_pool=p,
            num_host_pages=N,
            max_requests=B,
            **({"_strict": False} if gpu else {}),
        )
        pair.append((p, store))
    return pair


def fill(pair, plan):
    p, pool = pair
    for layer, buf in enumerate(p.kv_buffer):
        pool.fill_misses(
            layer_id=layer,
            device_buffer=buf,
            miss_src=plan[0],
            miss_dst=plan[1],
            miss_count=plan[2],
            num_real_reqs=plan[3],
        )


def verify(pair):
    (p, ref), (g, dev) = pair
    dev.check()
    a, b = ref.stats(), dev.stats()
    for k in a.keys() & b.keys():
        assert a[k] == b[k], (k, a, b)
    pages = dev._work["pages"].tolist()
    lists = dev._work["lists"].tolist()
    for layer in range(L):
        expect = [(h % N, line.valid) for h, line in ref._pool._lru[layer].items()]
        order = []
        i = lists[layer][2]
        while i != -1:
            assert 0 <= i < N and len(order) < N
            order.append((i, pages[layer][i][3]))
            i = pages[layer][i][5]
        assert expect == order, (layer, expect, order)
        src, dst = p.kv_buffer[layer], g.kv_buffer[layer].cpu()
        if not torch.equal(src, dst):
            raise AssertionError((layer, (src != dst).nonzero()[:6].tolist()))


def compare():
    pair = fixture()
    (p, ref), (g, dev) = pair
    plan = [
        torch.full((B, K), -1, dtype=torch.int64),
        torch.full((B, K), -1, dtype=torch.int32),
        torch.full((B,), -1, dtype=torch.int32),
        torch.zeros(1, dtype=torch.int32),
    ]
    live = [x.cuda() for x in plan]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fill(pair[1], live)
    stream.synchronize()
    fill(pair[0], plan)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        fill(pair[1], live)
    replays = 0

    def replay(counts, src):
        nonlocal replays
        for t in plan:
            t.fill_(-1)
        plan[3].fill_(len(counts))
        plan[2][: len(counts)] = torch.tensor(counts, dtype=torch.int32)
        places = torch.randperm(36 * 64, dtype=torch.int32)
        start = 0
        for i, n in enumerate(counts):
            plan[0][i, :n] = src[start : start + n]
            plan[1][i, :n] = places[start : start + n]
            start += n
        for dest, value in zip(live, plan):
            dest.copy_(value)
        graph.replay()
        replays += 1
        fill(pair[0], plan)
        verify(pair)

    for cycle in range(3):
        handles = ref.alloc(N * 64)
        assert torch.equal(dev.alloc(N * 64), handles)
        assert dev.alloc(1) is None
        for buf, tgt in zip(p.kv_buffer, g.kv_buffer):
            buf.random_(0, 256)
            tgt.copy_(buf)
        snapshot = [buf.clone() for buf in p.kv_buffer]
        start = 0
        for end in (7, 65, N * 64 - 3):
            for pool, store in pair:
                store.backup_from_device_all_layer(
                    pool, handles[start:end], torch.arange(start, end)
                )
            verify(pair)
            start = end
        for i, row in enumerate(handles.view(-1, 64)[:-1]):
            for layer in range(L):
                assert dev._disk[int(row[0]) // 64 % N, layer].numpy().tobytes() == pack_row(
                    snapshot[layer][i].numpy()
                )
        ids = torch.tensor([0, 1, 6, 0, 63, 127, 130, end - 1, end - 65])
        replay([4, 0, 5], handles[ids])
        replay([4, 0, 5], handles[ids])
        replay([], handles[:0])
        for counts in [[512] * B, [0] * B, [73], [0, 17], [97, 11, 13, 499]] * 3:
            replay(counts, handles[torch.randint(end, (sum(counts),))])
        for pool, store in pair:
            store.backup_from_device_all_layer(pool, handles[end:], torch.arange(end, N * 64))
        replay([3], handles[end:])
        for _, store in pair:
            store.free(handles)
        verify(pair)
    graph.reset()
    stats = dev.stats()
    assert stats["fill_calls"] == (1 + replays) * L
    for _, store in pair:
        store.destroy()
    return dict(replays=replays, stats=stats)


def fault(code):
    pair = fixture()
    p, dev = pair[1]
    slots = dev.alloc(64 * 5)
    dev.backup_from_device_all_layer(p, slots, torch.arange(len(slots)))
    dev.check()
    if code == 6:
        dev.backup_from_device_all_layer(p, torch.tensor([64 * 5]), torch.tensor([0]))
    if code == 7:
        dev._disk[0, 0, 0, 9] ^= 1
    if code == 4:
        dev.free(slots)
        assert not torch.equal(slots, dev.alloc(len(slots)))
    before = p.kv_buffer[0].clone()
    fill(
        pair[1],
        [
            slots[:2].cuda().view(1, 2),
            torch.zeros((1, 2), device="cuda", dtype=torch.int32),
            torch.tensor([2 if code == 3 else 1], device="cuda", dtype=torch.int32),
            torch.ones(1, device="cuda", dtype=torch.int32),
        ],
    )
    assert dev.stats()["fault"] == code, dev.stats()
    if code == 7:
        assert dev.stats()["crc_errors"] == 1 and torch.equal(before, p.kv_buffer[0])
    try:
        dev.check()
    except RuntimeError as exc:
        assert f"latched error {code}" in str(exc)
    else:
        raise AssertionError("expected sticky error")
    for _, store in pair:
        store.destroy()


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(130973)
    with torch.inference_mode():
        result = compare()
        for kind in (3, 4, 6, 7):
            fault(kind)
    print(json.dumps(dict(result, ok=True, faults_checked=[3, 4, 6, 7])))
