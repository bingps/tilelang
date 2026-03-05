import argparse
import os
import sys

import torch

from tilelang.profiler import do_bench

import sparse_mla_fwd_pipelined


def ceildiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def build_dense_inputs(
    batch: int,
    seqlen_kv: int,
    heads: int,
    block_size: int,
    num_split: int,
    device: str,
):
    dv = 512
    d = 576
    dpe = d - dv
    h_kv = 1
    block_N = 64
    block_H = min(64, heads)
    total_blocks = ceildiv(seqlen_kv, block_N)
    num_split = min(max(1, num_split), total_blocks)
    max_seqlen_pad = ceildiv(seqlen_kv, block_size) * block_size
    blocks_per_batch = max_seqlen_pad // block_size

    q = (torch.randn((batch, 1, heads, d), dtype=torch.float16, device=device) / 10).clamp_(-10, 10)
    blocked_k = (
        (torch.randn((batch * blocks_per_batch, block_size, h_kv, d), dtype=torch.float16, device=device) / 10).clamp_(-10, 10).contiguous()
    )

    cache_seqlens = torch.full((batch,), seqlen_kv, dtype=torch.int32, device=device)
    block_table = torch.arange(
        batch * max_seqlen_pad // block_size, dtype=torch.int32, device="cuda"
    ).view(batch, max_seqlen_pad // block_size)
    block_table = block_table.view(-1)[torch.randperm(block_table.numel())].view(batch, -1)

    q_nope = q[..., :dv].contiguous().view(batch, heads, dv)
    q_pe = q[..., dv:].contiguous().view(batch, heads, dpe)

    blocked_k_nope = blocked_k[..., :dv].contiguous()
    blocked_k_pe = blocked_k[..., dv:].contiguous()
    kv_nope = blocked_k_nope.view(-1, h_kv, dv)
    kv_pe = blocked_k_pe.view(-1, h_kv, dpe)

    glse = torch.empty((batch, heads, num_split), dtype=torch.float16, device=device)
    out_partial = torch.empty((batch, heads, num_split, dv), dtype=torch.float16, device=device)

    deepseek_mla_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "deepseek_mla"))
    if deepseek_mla_dir not in sys.path:
        sys.path.insert(0, deepseek_mla_dir)
    from example_mla_decode_paged import mla_decode_tilelang

    kernel = mla_decode_tilelang(
        batch,
        heads,
        h_kv,
        max_seqlen_pad,
        dv,
        dpe,
        block_N,
        block_H,
        num_split,
        block_size,
        softmax_scale=(d**-0.5),
    )

    def fn():
        return kernel(q_nope, q_pe, kv_nope, kv_pe, block_table, cache_seqlens, glse, out_partial)

    flops = batch * heads * seqlen_kv * (d + dv) * 2
    return fn, flops, num_split


def build_sparse_inputs(
    batch: int,
    seqlen_kv: int,
    heads: int,
    topk: int,
    device: str,
):
    d = 576
    dv = 512
    h_kv = 1
    seq_len = 1
    kv_stride = 1
    q_start_s_index = seqlen_kv - seq_len

    q = (torch.randn((batch, seq_len, heads, d), dtype=torch.bfloat16, device=device) / 10).clamp_(-10, 10)
    kv = (torch.randn((batch, seqlen_kv, h_kv, d), dtype=torch.bfloat16, device=device) / 10).clamp_(-10, 10)

    indices = torch.empty((batch, seq_len, h_kv, topk), dtype=torch.int32, device=device)
    for b in range(batch):
        indices[b, 0, 0] = torch.randperm(seqlen_kv, device=device)[:topk].to(torch.int32)

    q_start_s_index_t = torch.tensor([q_start_s_index], dtype=torch.int32, device=device)
    kernel = sparse_mla_fwd_pipelined.sparse_mla_fwd_interface(
        q,
        kv,
        indices,
        q_start_s_index,
        kv_stride,
        return_kernel=True,
        print_kernel=False,
    )

    def fn():
        return kernel(q, kv, indices, q_start_s_index_t)

    flops = batch * heads * topk * (d + dv) * 2
    return fn, flops


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--B", type=int, default=1)
    parser.add_argument("--SKV", type=int, default=8192)
    parser.add_argument("--H", type=int, default=128)
    parser.add_argument("--topk", type=int, default=2048)
    parser.add_argument("--block_size", type=int, default=64)
    parser.add_argument("--num_split", type=int, default=1)
    parser.add_argument("--warmup_ms", type=float, default=25)
    parser.add_argument("--rep_ms", type=float, default=100)
    parser.add_argument("--backend", type=str, default="event", choices=["event", "cupti", "cudagraph"])
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to run this benchmark.")

    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    device = "cuda"

    dense_fn, dense_flops, num_split = build_dense_inputs(args.B, args.SKV, args.H, args.block_size, args.num_split, device)
    sparse_fn, sparse_flops = build_sparse_inputs(args.B, args.SKV, args.H, args.topk, device)

    dense_fn()
    torch.cuda.synchronize()
    sparse_fn()
    torch.cuda.synchronize()

    dense_ms = do_bench(dense_fn, warmup=args.warmup_ms, rep=args.rep_ms, backend=args.backend, return_mode="mean")
    sparse_ms = do_bench(sparse_fn, warmup=args.warmup_ms, rep=args.rep_ms, backend=args.backend, return_mode="mean")

    dense_tflops = dense_flops / (dense_ms * 1e-3) / 1e12
    sparse_tflops = sparse_flops / (sparse_ms * 1e-3) / 1e12

    print(
        f"dense mla_decode_tilelang: B={args.B}, S_q=1, SKV={args.SKV}, H={args.H}, num_split={num_split}, dtype=float16, {dense_ms:.4f} ms, {dense_tflops:.2f} TFLOPs"
    )
    print(
        f"sparse sparse_mla_fwd:      B={args.B}, S_q=1, SKV={args.SKV}, H={args.H}, topk={args.topk}, dtype=bfloat16, {sparse_ms:.4f} ms, {sparse_tflops:.2f} TFLOPs"
    )
    print(f"speedup (dense/sparse): {dense_ms / sparse_ms:.2f}x")


if __name__ == "__main__":
    main()
