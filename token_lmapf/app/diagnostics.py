from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from ..core.constants import ACTION_TO_DELTA, WAIT
from ..data.datasets import SegmentDataset
from ..models.dynamic_models import load_dynamic_policy, load_dynamic_tokenizer
from ..training.dynamic_training import RecurrentContextDataset
from ..training.training import resolve_device


def _path_metrics(patch: torch.Tensor, actions: list[int], goal: tuple[int, int]) -> tuple[bool, bool, bool]:
    radius = patch.shape[-1] // 2
    x = y = radius
    fully_valid = bool(actions)
    known_safe = bool(actions)
    dx_total = dy_total = 0
    for action in actions:
        dx, dy = ACTION_TO_DELTA[int(action)]
        dx_total += dx
        dy_total += dy
        x += dx
        y += dy
        if not (0 <= x < patch.shape[-2] and 0 <= y < patch.shape[-1]):
            fully_valid = False
            break
        if float(patch[0, x, y]) > 0.5:
            fully_valid = False
            known_safe = False
            break
    before = abs(goal[0]) + abs(goal[1])
    after = abs(goal[0] - dx_total) + abs(goal[1] - dy_total)
    return fully_valid, known_safe, bool(actions) and after < before


@torch.no_grad()
def diagnose(run_dir: Path, method: str, device: torch.device, top_k: int = 10) -> dict[str, float]:
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    data_root = run_dir / "data"
    if not data_root.exists() and config.get("source_run"):
        data_root = Path(config["source_run"]) / "data"
    segments = SegmentDataset(data_root / f"segments_{method}_test.jsonl", int(config["data"]["max_segment_len"]))
    train_cfg = config["tokenizer"]
    dataset = RecurrentContextDataset(
        segments, int(train_cfg.get("burn_in", 4)), int(train_cfg.get("recurrence", 8)),
    )
    loader = DataLoader(dataset, batch_size=int(train_cfg["batch_size"]), shuffle=False, num_workers=0)
    tokenizer = load_dynamic_tokenizer(str(run_dir / "models" / f"tokenizer_{method}.pt"), device)
    policy = load_dynamic_policy(str(run_dir / "models" / f"policy_{method}.pt"), device)
    counts = {
        "samples": 0,
        "label_top1": 0,
        "label_top5": 0,
        "label_top10": 0,
        "oracle_exact": 0,
        "oracle_fully_valid": 0,
        "oracle_known_safe": 0,
        "top1_fully_valid": 0,
        "top1_known_safe": 0,
        "top1_progress": 0,
        "topk_has_fully_valid": 0,
        "topk_has_nonwait_valid": 0,
        "first_valid_progress": 0,
    }
    oracle_length = top1_length = first_valid_length = 0
    for batch in loader:
        patch = batch["patch"].to(device)
        actions = batch["actions"].to(device)
        lengths = batch["length"].to(device)
        goal_delta = batch["goal_delta"].to(device)
        dynamic = batch["dynamic"].to(device)
        distance = batch["distance"].to(device)
        sequence = batch["context_sequence"].to(device, non_blocking=device.type == "cuda")
        burn_in = int(batch["burn_in"][0])
        decode_frames = batch["decode_frames"].to(device, non_blocking=device.type == "cuda")
        # Label codes: encode the expert segment (teacher forcing).
        encoded = tokenizer.encode(
            patch, distance, actions, lengths, dynamic,
            context_sequence=sequence, burn_in=burn_in,
        )
        geometry_labels, coordination_labels = encoded[2], encoded[5]
        labels = tokenizer.join_codes(geometry_labels, coordination_labels)
        logits, _, _, _ = policy(
            patch, goal_delta, dynamic, distance, context_sequence=sequence, burn_in=burn_in,
            return_state=True,
        )
        k = min(top_k, logits.shape[-1])
        top = logits.topk(k, dim=-1).indices
        counts["label_top1"] += int((top[:, 0] == labels).sum())
        counts["label_top5"] += int((top[:, : min(5, k)] == labels[:, None]).any(dim=-1).sum())
        counts["label_top10"] += int((top == labels[:, None]).any(dim=-1).sum())
        # Stepwise decode: each step conditions on h(now+s), the unrolled state
        # of the expert's real observation stream (mirrors the online path).
        _, states = tokenizer.shared_context.unroll(
            torch.cat((sequence, decode_frames[:, 1:]), 1), burn_in=burn_in, return_states=True,
        )
        offset = sequence.shape[1] - 1
        decode_states = states[:, offset : offset + decode_frames.shape[1]]
        oracle_decoded = tokenizer.decode_steps(
            decode_frames, decode_states,
            tokenizer.geometry_codebook(geometry_labels),
            tokenizer.coordination_codebook(coordination_labels),
        ).argmax(-1)
        top_geometry, top_coordination = tokenizer.split_codes(top.reshape(-1))
        top_decoded = tokenizer.decode_steps(
            decode_frames[:, None].expand(-1, k, -1, -1, -1, -1).reshape(-1, *decode_frames.shape[1:]),
            decode_states[:, None].expand(-1, k, -1, -1).reshape(-1, *decode_states.shape[1:]),
            tokenizer.geometry_codebook(top_geometry),
            tokenizer.coordination_codebook(top_coordination),
        ).argmax(-1)
        for index in range(len(labels)):
            sample_index = int(batch["index"][index])
            record = segments.record(sample_index)
            truth = [int(action) for action in record["actions"]]
            goal = tuple(int(value) for value in record["goal_delta"])
            oracle = [int(action) for action in oracle_decoded[index][: len(truth)]]
            full, known, _ = _path_metrics(patch[index].cpu(), oracle, goal)
            counts["oracle_exact"] += int(oracle == truth)
            counts["oracle_fully_valid"] += int(full)
            counts["oracle_known_safe"] += int(known)
            oracle_length += len(oracle)
            candidates = [
                [int(action) for action in top_decoded[index * k + row][: len(truth)]]
                for row in range(k)
            ]
            first = candidates[0]
            full, known, progress = _path_metrics(patch[index].cpu(), first, goal)
            counts["top1_fully_valid"] += int(full)
            counts["top1_known_safe"] += int(known)
            counts["top1_progress"] += int(progress)
            top1_length += len(first)
            valid_candidates = []
            for candidate in candidates:
                candidate_full, _, candidate_progress = _path_metrics(patch[index].cpu(), candidate, goal)
                if candidate_full:
                    valid_candidates.append((candidate, candidate_progress))
            counts["topk_has_fully_valid"] += int(bool(valid_candidates))
            nonwait = [item for item in valid_candidates if any(action != WAIT for action in item[0])]
            counts["topk_has_nonwait_valid"] += int(bool(nonwait))
            if nonwait:
                counts["first_valid_progress"] += int(nonwait[0][1])
                first_valid_length += len(nonwait[0][0])
            counts["samples"] += 1
    samples = max(counts["samples"], 1)
    result = {key: value / samples for key, value in counts.items() if key != "samples"}
    result.update({
        "method": method,
        "samples": counts["samples"],
        "oracle_mean_length": oracle_length / samples,
        "top1_mean_length": top1_length / samples,
        "first_valid_mean_length": first_valid_length / max(counts["topk_has_nonwait_valid"], 1),
    })
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Decompose tokenizer, policy and safety-filter errors")
    parser.add_argument("--run", type=Path, default=Path("runs/pogema_vq_prefix_min3_mild35_seed7"))
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    device = resolve_device(args.device)
    results = [diagnose(args.run, "event", device, args.top_k)]
    output = args.output or args.run / "metrics" / "diagnostics.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "results": results}, indent=2))


if __name__ == "__main__":
    main()
