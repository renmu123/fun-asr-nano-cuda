"""Compile the two bundled sources in memory once per CUDA worker."""
from functools import lru_cache
from pathlib import Path
import ctypes as c
import os
import math
import sys
import torch
from .. import MAX_BATCH_SIZE
from .runtime import MAX_ATTENTION_SLOTS, architecture

SCALE = 128**-0.5
P, U, I, C, Z = c.c_void_p, c.c_uint, c.c_int, c.c_char_p, c.c_size_t


def check(rc, name):
    if rc:
        raise RuntimeError(f"{name} failed ({rc})")


@lru_cache(maxsize=1)
def nvrtc():
    root = Path(torch.__file__).resolve().parent
    major = str(torch.version.cuda).split(".")[0]
    if not major.isdecimal():
        raise ValueError("当前 PyTorch 无 CUDA 运行时")
    search = [
        root / "lib",
        root.parent / "nvidia" / "cuda_nvrtc" / "lib",
        root.parent / "nvidia" / ("cu" + major) / "lib",
    ]
    if sys.platform == "win32":
        for folder in search:
            for dll in sorted(folder.glob(f"nvrtc64_{major}*.dll")):
                if ".alt." not in dll.name:
                    with os.add_dll_directory(str(folder)):
                        return c.WinDLL(str(dll))
        raise FileNotFoundError("未找到与 PyTorch 匹配的 NVRTC DLL")
    for folder in search:
        for file in sorted(folder.glob(f"libnvrtc.so.{major}*")):
            return c.CDLL(str(file))
    return c.CDLL(f"libnvrtc.so.{major}")


def compile_cuda(filename):
    src = Path(__file__).with_name(filename).read_bytes()
    lib = nvrtc()
    n = I()
    check(lib.nvrtcGetNumSupportedArchs(c.byref(n)), "nvrtcGetNumSupportedArchs")
    supported = (I * n.value)()
    check(lib.nvrtcGetSupportedArchs(supported), "nvrtcGetSupportedArchs")
    arch = architecture(torch.cuda.get_device_capability(), supported)
    options = (f"--gpu-architecture={arch}".encode("ascii"), b"--std=c++17")
    return compile_program(lib, filename, src, options)


def compile_program(lib, filename, src, options):
    prog = P()
    check(
        lib.nvrtcCreateProgram(c.byref(prog), C(src), C(filename.encode("ascii")), 0, None, None),
        "nvrtcCreateProgram",
    )
    try:
        rc = lib.nvrtcCompileProgram(prog, len(options), (C * len(options))(*options))
        size = Z()
        if rc:
            lib.nvrtcGetProgramLogSize(prog, c.byref(size))
            log = c.create_string_buffer(size.value)
            lib.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(log.value.decode(errors="replace"))
        check(lib.nvrtcGetCUBINSize(prog, c.byref(size)), "nvrtcGetCUBINSize")
        buf = c.create_string_buffer(size.value)
        check(lib.nvrtcGetCUBIN(prog, buf), "nvrtcGetCUBIN")
        return buf.raw
    finally:
        lib.nvrtcDestroyProgram(c.byref(prog))


class Module:
    def __init__(self):
        self.device = torch.cuda.current_device()
        cubin = compile_cuda(self.filename)
        self.driver = d = c.WinDLL("nvcuda.dll") if sys.platform == "win32" else c.CDLL("libcuda.so.1")
        self.mod = P()
        check(d.cuModuleLoadData(c.byref(self.mod), C(cubin)), "cuModuleLoadData")
        self.fn = {}
        for name in self.names:
            ptr = P()
            check(d.cuModuleGetFunction(c.byref(ptr), self.mod, C(name.encode())), name)
            self.fn[name] = ptr
        self.launch = d.cuLaunchKernel
        self.launch.argtypes = [P, U, U, U, U, U, U, U, P, c.POINTER(P), P]

    def run(self, name, blocks, threads, *args):
        params = [
            P(a.data_ptr())
            if isinstance(a, torch.Tensor)
            else (I(a) if isinstance(a, int) else c.c_float(a))
            for a in args
        ]
        argv = (P * len(params))(*(c.addressof(a) for a in params))
        stream = torch.cuda.current_stream(self.device).cuda_stream
        check(self.launch(self.fn[name], blocks, 1, 1, threads, 1, 1, 0, stream, argv, None), name)

    def require(self, n, *tensors, dtype=torch.bfloat16):
        for a in tensors:
            if (
                not a.is_cuda
                or a.device.index != self.device
                or a.dtype != dtype
                or not a.is_contiguous()
                or a.numel() != n
            ):
                raise ValueError(
                    f"expected {n} packed {dtype} values, received "
                    f"{a.shape} {a.dtype} {a.stride()} {a.device}"
                )


class Fused(Module):
    names = ("add_norm", "qk_cache", "silu_mul")
    filename = "fused.cu"

    def add_norm(self, x, delta, norm):
        b = x.shape[0]
        if not 1 <= b <= MAX_BATCH_SIZE:
            raise ValueError("batch outside supported reduction layout")
        self.require(1024 * b, x, delta)
        self.require(1024, norm.weight)
        r, h = torch.empty_like(x), torch.empty_like(x)
        self.run("add_norm", b, 256, x, delta, norm.weight, r, h, float(norm.variance_epsilon))
        return r, h

    def qk_cache(self, q, k, v, attn, cos, sin, offset, slots):
        b = q.shape[0]
        if not 1 <= b <= MAX_BATCH_SIZE or attn.q_norm.variance_epsilon != attn.k_norm.variance_epsilon:
            raise ValueError("unexpected Q/K layout")
        self.require(b * 2048, q)
        self.require(b * 1024, k, v)
        self.require(128, attn.q_norm.weight, attn.k_norm.weight)
        self.require(128 * b, cos, sin)
        self.require(1, offset, dtype=torch.long)
        cap = slots.keys.size(2)
        if (
            not 1 <= cap <= 8192
            or slots.keys.shape != slots.values.shape
            or (slots.keys.shape != (b, 8, cap, 128))
        ):
            raise ValueError("unexpected KV layout")
        self.require(b * 1024 * cap, slots.keys, slots.values)
        out = torch.empty_like(q)
        self.run(
            "qk_cache",
            b * 6,
            128,
            q,
            k,
            v,
            attn.q_norm.weight,
            attn.k_norm.weight,
            cos,
            sin,
            offset,
            out,
            slots.keys,
            slots.values,
            cap,
            float(attn.q_norm.variance_epsilon),
        )
        return out.view(b, 8, 2, 128)

    def silu_mul(self, gate, up):
        n = gate.numel()
        if not 0 < n < 2**30:
            raise ValueError("invalid MLP size")
        self.require(n, gate, up)
        out = torch.empty_like(gate)
        self.run("silu_mul", (n + 127) // 128, 128, gate, up, out, n)
        return out


class Attention(Module):
    names = ("qk", "probabilities", "pv")
    filename = "attention.cu"

    def forward(self, q, k, v, mask):
        if k.ndim != 4:
            raise ValueError("expected four-dimensional KV cache")
        b, _, cap, _ = k.shape
        if (
            not 1 <= b <= MAX_BATCH_SIZE
            or not 1 <= cap <= MAX_ATTENTION_SLOTS
            or q.shape != (b, 8, 2, 128)
            or k.shape != (b, 8, cap, 128)
            or v.shape != k.shape
            or mask.shape != (b, 1, 1, cap)
        ):
            raise ValueError("unsupported attention shape")
        heads = b * 8
        tiles = (cap + 7) // 8
        self.require(heads * 256, q)
        self.require(heads * cap * 128, k, v)
        self.require(b * cap, mask, dtype=torch.bool)
        logits = q.new_empty((b, 8, 2, cap), dtype=torch.float32)
        p = torch.empty_like(logits)
        out = torch.empty_like(q)
        self.run("qk", heads * tiles, 128, q, k, logits, math.sqrt(SCALE), cap, tiles)
        self.run("probabilities", heads, 64, logits, mask, p, cap)
        self.run("pv", heads * 4, 128, p, v, out, cap)
        return out


@lru_cache(maxsize=1)
def fused():
    return Fused()


@lru_cache(maxsize=1)
def attention():
    return Attention()
