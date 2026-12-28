"""No device access. Verify mapping, transaction boundaries and unwinding."""
import random
import threading
import unittest
from unittest.mock import patch

import torch

from mflashkv.stripe import StripeReader, StripeStorage, validate_members


def cfg():
    return dict(library="mock", first_block=16, block_count=512,
                stripe_members=[dict(index=i, first_block=(i + 1) * 16, block_count=512)
                                for i in range(4)])


class Disk:
    def __init__(self, index, **kw):
        self.arr = torch.zeros((512, 4096), dtype=torch.uint8)
        self.index = index
        self.closed = self.failed = False

    def write(self, data, *, offset):
        if self.failed:
            raise OSError()
        view = data.view(-1, 4096)
        self.arr[offset:offset+len(view)].copy_(view)

    def read_into(self, data, *, offset):
        view = data.view(-1, 4096)
        view.copy_(self.arr[offset:offset+len(view)])

    def read_pages_scatter(self, tensor, offsets, destinations):
        for b, d in zip(offsets, destinations):
            tensor.view(-1, 4096)[d].copy_(self.arr[b])

    def close(self):
        self.closed = True


class StripeTest(unittest.TestCase):
    def setUp(self):
        with patch("mflashkv.host.HostStorage", Disk):
            self.w = StripeStorage(cfg())
        self.addCleanup(self.w.close)

    @torch.inference_mode()
    def test_unaligned_and_repeated(self):
        flat = torch.zeros((512, 4096), dtype=torch.uint8)
        rng = random.Random(2812)
        for a,n in [(0,512), (15,2), (60,141), (511,1)]+[
            (rng.randrange(320),rng.randrange(1,192)) for _ in range(21)
        ]:
            data = torch.randint(1,256,(n,4096),dtype=torch.uint8)
            self.w.write(data,offset=a)
            flat[a:a+n].copy_(data)
            dest = torch.empty_like(data)
            self.w.read_into(dest,offset=a)
            self.assertTrue(torch.equal(data,dest))
        for b in range(512):
            self.assertTrue(torch.equal(flat[b],self.w.handles[b//16%4].arr[b//64*16+b%16]))
        r = StripeReader(self.w,lambda index, **_:self.w.handles[index],device_read=False)
        self.addCleanup(r.close)
        idx = [31,15,63,16,511,17,70,17,120,200,401,9]
        dst = torch.empty((len(idx),4096),dtype=torch.uint8)
        r.read_pages_into(dst,idx)
        self.assertTrue(torch.equal(dst,flat[idx]))

    def test_pin_layout(self):
        self.assertEqual(self.w.layout("single-direct"),"single")
        data = torch.ones((66,4096),dtype=torch.uint8)
        self.w.write(data,offset=13)
        self.assertTrue(torch.equal(self.w.handles[0].arr[13:79],data))
        self.assertFalse(any(d.arr.any() for d in self.w.handles[1:]))
        with self.assertRaises(RuntimeError):
            self.w.layout("stripe-host")
        self.w.reset_layout()
        self.assertEqual(self.w.layout("stripe-host"),"stripe")
        self.assertEqual(self.w.layout("stripe-direct"),"stripe")

    def test_before_submit(self):
        data = torch.ones((19,4096),dtype=torch.uint8)
        for b in [-1,494,True]:
            with self.assertRaises(ValueError):
                self.w.write(data,offset=b)
        self.assertFalse(any(d.arr.any() for d in self.w.handles))
        for key,val in [('first_block',5),('index',1),('block_count',127)]:
            c = cfg()
            c['stripe_members'][2][key] = val
            with self.assertRaises(ValueError):
                validate_members(c)

    def test_drain_on_error(self):
        start = threading.Barrier(4,timeout=4)
        done = []
        def job(d):
            start.wait()
            if not d:
                raise OSError("test")
            done.append(d)
        with self.assertRaises(OSError):
            self.w.run(job,[(i,) for i in range(4)])
        self.assertEqual(sorted(done),[1,2,3])
        self.w.close()
        self.assertTrue(all(d.closed for d in self.w.handles))
