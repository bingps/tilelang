import argparse
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class LogSpec:
    name: str
    path: Path
    latency_re: re.Pattern


def _run_capture(cmd: List[str], cwd: Path) -> str:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    return proc.stdout or ""


def _parse_ms(text: str, latency_re: re.Pattern) -> Dict[int, List[float]]:
    batch_re = re.compile(r"batch size:\s*(\d+)")
    current_batch = None
    out: Dict[int, List[float]] = {}
    for line in text.splitlines():
        m_b = batch_re.search(line)
        if m_b:
            current_batch = int(m_b.group(1))
            continue
        m_l = latency_re.search(line)
        if m_l and current_batch is not None:
            out.setdefault(current_batch, []).append(float(m_l.group(1)))
    return out


def _reduce(ms_by_batch: Dict[int, List[float]], reduction: str) -> Dict[int, float]:
    out: Dict[int, float] = {}
    for b, vals in ms_by_batch.items():
        if not vals:
            continue
        if reduction == "mean":
            out[b] = sum(vals) / len(vals)
        elif reduction == "min":
            out[b] = min(vals)
        elif reduction == "max":
            out[b] = max(vals)
        else:
            raise ValueError(f"Unknown reduction: {reduction}")
    return out


def _align(a: Dict[int, float], b: Dict[int, float]) -> Tuple[List[int], List[float], List[float]]:
    batches = sorted(set(a.keys()) | set(b.keys()))
    a_vals = [a.get(x, float("nan")) for x in batches]
    b_vals = [b.get(x, float("nan")) for x in batches]
    return batches, a_vals, b_vals


def _parse_csv_tables_us(text: str) -> Tuple[Dict[int, float], Dict[int, float]]:
    diff_us: Dict[int, float] = {}
    copy_us: Dict[int, float] = {}

    mode = None
    header_seen = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("Benchmark:"):
            if "avg launch latency" in line:
                mode = "diff"
                header_seen = False
            elif "copy_diff" in line:
                mode = "copy"
                header_seen = False
            else:
                mode = None
                header_seen = False
            continue
        if line == "bs,avg_us":
            header_seen = True
            continue
        if mode in ("diff", "copy") and header_seen:
            m = re.match(r"^(\d+),\s*([0-9]*\.?[0-9]+)$", line)
            if not m:
                continue
            bs = int(m.group(1))
            us = float(m.group(2))
            if mode == "diff":
                diff_us[bs] = us
            else:
                copy_us[bs] = us

    return diff_us, copy_us


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]

    parser = argparse.ArgumentParser()
    parser.add_argument("--logs_dir", type=str, default=str(repo_root / "examples" / "bench_logs"))
    parser.add_argument("--out", type=str, default=str(repo_root / "examples" / "mla_batch_latency_us_multi_diff.png"))
    parser.add_argument("--reduction", type=str, choices=["mean", "min", "max"], default="mean")
    parser.add_argument(
        "--diff_indices_path",
        type=str,
        default=str(repo_root / "examples" / "deepseek_v32" / "diff_indices"),
    )
    parser.add_argument(
        "--diff_count_targets",
        type=str,
        default="48,512,2048",
    )
    args = parser.parse_args()

    logs_dir = Path(args.logs_dir).resolve()
    logs_dir.mkdir(parents=True, exist_ok=True)

    decode = LogSpec(
        name="dense decode (s=2048, split=8)",
        path=logs_dir / "example_mla_decode_paged.log",
        latency_re=re.compile(r"Tile-lang:\s*([0-9]*\.?[0-9]+)\s*ms"),
    )
    sparse = LogSpec(
        name="sparse decode (topk=2048)",
        path=logs_dir / "sparse_mla_fwd_pipelined.log",
        latency_re=re.compile(r"Average time:\s*([0-9]*\.?[0-9]+)\s*ms"),
    )

    decode_text = decode.path.read_text(encoding="utf-8")
    sparse_text = sparse.path.read_text(encoding="utf-8")

    decode_ms = _reduce(_parse_ms(decode_text, decode.latency_re), args.reduction)
    sparse_ms = _reduce(_parse_ms(sparse_text, sparse.latency_re), args.reduction)

    if not decode_ms:
        raise RuntimeError(f"No pairs parsed from {decode.path}")
    if not sparse_ms:
        raise RuntimeError(f"No pairs parsed from {sparse.path}")

    decode_us_map = {k: v * 1000.0 for k, v in decode_ms.items()}
    sparse_us_map = {k: v * 1000.0 for k, v in sparse_ms.items()}

    diff_indices_bin = Path(args.diff_indices_path).resolve()
    if not diff_indices_bin.exists():
        raise RuntimeError(f"diff_indices not found: {diff_indices_bin}")

    diff_targets = [int(x.strip()) for x in args.diff_count_targets.split(",") if x.strip()]
    if not diff_targets:
        raise RuntimeError("No diff_count_targets provided")

    totals_by_target: Dict[int, Dict[int, float]] = {}
    diff_by_target: Dict[int, Dict[int, float]] = {}
    copy_by_target: Dict[int, Dict[int, float]] = {}
    for t in diff_targets:
        out = _run_capture([str(diff_indices_bin), str(t)], cwd=diff_indices_bin.parent)
        (logs_dir / f"diff_indices_diff{t}.log").write_text(out, encoding="utf-8")
        diff_us_map, copy_us_map = _parse_csv_tables_us(out)
        if not diff_us_map or not copy_us_map:
            raise RuntimeError(f"Failed to parse diff_indices output for diff_count_target={t}")
        diff_by_target[t] = diff_us_map
        copy_by_target[t] = copy_us_map
        totals_by_target[t] = {
            b: decode_us_map[b] + diff_us_map[b] + copy_us_map[b]
            for b in decode_us_map.keys() & diff_us_map.keys() & copy_us_map.keys()
        }

    batches, decode_us, sparse_us = _align(decode_us_map, sparse_us_map)

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    (dense_line,) = ax.plot(batches, decode_us, marker="o", linewidth=2, label=decode.name)
    ax.plot(batches, sparse_us, marker="o", linewidth=2, label=sparse.name)

    dash_patterns = [
        (1.0, 1.0),
        (1.0, 2.0),
        (1.0, 3.0),
        (1.0, 4.0),
    ]
    for i, t in enumerate(diff_targets):
        total_map = totals_by_target[t]
        xs = sorted(total_map.keys())
        ys = [total_map[b] for b in xs]
        (line,) = ax.plot(
            xs,
            ys,
            linestyle=":",
            linewidth=2,
            color=dense_line.get_color(),
            alpha=0.9 - 0.15 * (i % 4),
            label=f"{decode.name} + diff+copy (diff={t})",
        )
        line.set_dashes(dash_patterns[i % len(dash_patterns)])

    ax.set_xlabel("Batch size")
    ax.set_ylabel("Latency (µs)")
    ax.set_title(f"MLA latency vs batch (reduction={args.reduction})")
    ax.set_xscale("log", base=2)
    ax.set_xticks(batches)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.grid(True, axis="y", linestyle="--", linewidth=0.7, alpha=0.6)
    ax.legend()
    fig.tight_layout()

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)

    print("Parsed results (µs):")
    for b in batches:
        dense_v = decode_us_map.get(b, float("nan"))
        sparse_v = sparse_us_map.get(b, float("nan"))
        tail = []
        for t in diff_targets:
            dv = diff_by_target[t].get(b, float("nan"))
            cv = copy_by_target[t].get(b, float("nan"))
            tv = totals_by_target[t].get(b, float("nan"))
            tail.append(f"diff{t}:(diff={dv:.2f},copy={cv:.2f},total={tv:.1f})")
        print(f"  batch={b:<4d} dense={dense_v:.1f} sparse={sparse_v:.1f} " + " ".join(tail))
    print(f"Saved plot: {out_path}")


if __name__ == "__main__":
    main()

