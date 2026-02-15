
from __future__ import annotations
import argparse
import os
import pickle
import time

from mydl import build_cnn_from_config, cross_entropy
from mydl.utils import accuracy_from_logits, stack_batch
from data import ImageFolderDataset, DataLoader


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="Hidden test dataset parent folder")
    ap.add_argument("--weights", required=True, help="Path to saved weights (best.pkl)")
    ap.add_argument("--batch_size", type=int, default=64)
    args = ap.parse_args()

    with open(args.weights, "rb") as f:
        ckpt = pickle.load(f)

    cfg = ckpt["config"]
    class_to_idx = ckpt["class_to_idx"]
    model_stats = ckpt.get("model_stats", {})
    load_time_train = ckpt.get("dataset_load_time_seconds", None)

    # rebuild model from checkpoint config (evaluation must not require code modifications) fileciteturn1file2L24-L27
    model = build_cnn_from_config(cfg)
    model.load_state_dict(ckpt["state_dict"], prefix="model.")
    model.eval()  # disable dropout for evaluation

    # load test dataset (also measure loading time and print) fileciteturn1file1L8-L9
    ds = ImageFolderDataset.build(
        args.data_dir,
        img_size=int(cfg.get("img_size", 32)),
        augment=False,
        seed=int(cfg.get("seed", 42)),
        num_workers=int(cfg.get("data_workers", 4)),
        cache_in_memory=bool(cfg.get("cache_in_memory", True)),
    )

    # If hidden test uses same folder names, mapping should match training.
    # We still keep training mapping in the checkpoint for consistency.
    if set(ds.class_to_idx.keys()) != set(class_to_idx.keys()):
        print("[WARN] Test classes differ from training classes. Using test folder mapping.")
    else:
        ds.class_to_idx = class_to_idx

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, seed=int(cfg.get("seed", 42)), augment=False)

    t0 = time.time()
    total_loss = 0.0
    total_acc = 0.0
    batches = 0
    for xs, ys in loader:
        x = stack_batch(xs)
        logits = model(x)
        loss = cross_entropy(logits, ys)
        total_loss += loss.data[0]
        total_acc += accuracy_from_logits(logits, ys)
        batches += 1

    dt = time.time() - t0
    test_loss = total_loss / max(1, batches)
    test_acc = total_acc / max(1, batches)

    print(f"[DATA] load_time_seconds={ds.load_time_seconds:.3f}  samples={len(ds)}  classes={len(ds.class_to_idx)}")
    if load_time_train is not None:
        print(f"[DATA] (train_load_time_seconds_from_ckpt)={float(load_time_train):.3f}")
    print(f"[MODEL] params={model_stats.get('params','?')}  MACs={model_stats.get('macs','?')}  FLOPs={model_stats.get('flops','?')}")
    print(f"[EVAL] loss={test_loss:.4f}  acc={test_acc:.4f}  eval_time_s={dt:.1f}")
    print(f"[NOTE] Constraint reminder: evaluation must finish within 1 hour per dataset. fileciteturn1file1L26-L27")


if __name__ == "__main__":
    main()
