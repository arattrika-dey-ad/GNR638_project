
from __future__ import annotations
import argparse
import json
import os
import time
import pickle

from mydl import build_cnn_from_config, cross_entropy, SGD
from mydl.utils import seed_everything, accuracy_from_logits, stack_batch, model_complexity_from_config
from data import ImageFolderDataset, DataLoader, train_val_split


def resolve_config(cfg: dict, num_classes: int) -> dict:
    cfg = json.loads(json.dumps(cfg))  # deep copy via json
    # allow "auto" for last linear out_features
    layers = cfg["model"]["layers"]
    for i, layer in enumerate(layers):
        if layer["type"].lower() == "linear":
            if str(layer.get("out_features", "")).lower() == "auto":
                layer["out_features"] = num_classes
    # allow "auto" for in_features of linear after flatten by simulating shape
    # We'll infer when layer has in_features == "auto"
    C, H, W = cfg.get("input_shape", [3, 32, 32])
    for layer in layers:
        t = layer["type"].lower()
        if t == "conv2d":
            k = layer["k"]
            stride = layer.get("stride", 1)
            padding = layer.get("padding", 0)
            out_ch = layer["out_ch"]
            Hpad = H + 2 * padding
            Wpad = W + 2 * padding
            H = (Hpad - k) // stride + 1
            W = (Wpad - k) // stride + 1
            C = out_ch
        elif t == "maxpool2d":
            k = layer.get("k", 2)
            stride = layer.get("stride", k)
            H = (H - k) // stride + 1
            W = (W - k) // stride + 1
        elif t == "flatten":
            C = C * H * W
            H, W = 1, 1
        elif t == "linear":
            if str(layer.get("in_features", "")).lower() == "auto":
                layer["in_features"] = C  # after flatten, C stores features
            C = layer["out_features"]
            H, W = 1, 1
        elif t == "relu":
            pass
    return cfg


def evaluate(model, loader) -> tuple[float, float]:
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
    if batches == 0:
        return 0.0, 0.0
    return total_loss / batches, total_acc / batches


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="Parent folder with class subfolders of PNG images")
    ap.add_argument("--config", required=True, help="Path to model config json")
    ap.add_argument("--out_dir", default="runs", help="Where to save checkpoints/logs")
    args = ap.parse_args()

    with open(args.config, "r") as f:
        cfg = json.load(f)

    seed = int(cfg.get("seed", 42))
    seed_everything(seed)

    # -------- dataset load (measure and report) --------
    ds = ImageFolderDataset.build(
        args.data_dir,
        img_size=int(cfg.get("img_size", 32)),
        augment=False,
        seed=seed,
        num_workers=int(cfg.get("data_workers", 4)),
        cache_in_memory=bool(cfg.get("cache_in_memory", True)),
    )

    train_ds, val_ds = train_val_split(ds, val_ratio=float(cfg.get("val_ratio", 0.1)), seed=seed)

    num_classes = len(ds.class_to_idx)
    cfg = resolve_config(cfg, num_classes=num_classes)

    # print required dataset loading time during training fileciteturn1file1L8-L9
    print(f"[DATA] load_time_seconds={ds.load_time_seconds:.3f}  samples={len(ds)}  classes={num_classes}")

    # required complexity metrics printed during training fileciteturn1file1L17-L18
    stats = model_complexity_from_config(cfg, input_shape=tuple(cfg.get("input_shape", [3, 32, 32])))
    print(f"[MODEL] params={stats['params']}  MACs={stats['macs']}  FLOPs={stats['flops']}  (per-image forward)")

    model = build_cnn_from_config(cfg)
    opt_cfg = cfg.get("optimizer", {})
    opt = SGD(
        model.parameters(),
        lr=float(opt_cfg.get("lr", 0.03)),
        momentum=float(opt_cfg.get("momentum", 0.9)),
        weight_decay=float(opt_cfg.get("weight_decay", 0.0)),
    )

    bs = int(cfg.get("batch_size", 32))
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, seed=seed, augment=bool(cfg.get("augment", False)))
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, seed=seed, augment=False)

    epochs = int(cfg.get("epochs", 10))
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, "best.pkl")

    # LR scheduling config
    lr_decay_every = int(cfg.get("lr_decay_every", 0))  # 0 = no decay
    lr_decay_factor = float(cfg.get("lr_decay_factor", 0.5))

    best_val_acc = -1.0
    start_train = time.time()
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        total_loss = 0.0
        total_acc = 0.0
        batches = 0

        # LR step decay
        if lr_decay_every > 0 and epoch > 1 and (epoch - 1) % lr_decay_every == 0:
            opt.lr *= lr_decay_factor
            print(f"[LR] decayed to {opt.lr:.6f}")

        model.train()  # enable dropout
        for xs, ys in train_loader:
            x = stack_batch(xs)
            logits = model(x)
            loss = cross_entropy(logits, ys)

            model.zero_grad()
            loss.backward()
            opt.step()

            total_loss += loss.data[0]
            total_acc += accuracy_from_logits(logits, ys)
            batches += 1

        train_loss = total_loss / max(1, batches)
        train_acc = total_acc / max(1, batches)

        model.eval()  # disable dropout for validation
        val_loss, val_acc = evaluate(model, val_loader)

        dt = time.time() - t0
        print(
            f"[EPOCH {epoch:03d}/{epochs}] "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
            f"epoch_time_s={dt:.1f} | load_time_s={ds.load_time_seconds:.3f} "
            f"| params={stats['params']} MACs={stats['macs']} FLOPs={stats['flops']}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            checkpoint = {
                "config": cfg,
                "class_to_idx": ds.class_to_idx,
                "state_dict": model.state_dict(prefix="model."),
                "best_val_acc": best_val_acc,
                "dataset_load_time_seconds": ds.load_time_seconds,
                "model_stats": stats,
            }
            with open(ckpt_path, "wb") as f:
                pickle.dump(checkpoint, f)
            print(f"[CKPT] saved -> {ckpt_path} (best_val_acc={best_val_acc:.4f})")

    total_dt = time.time() - start_train
    print(f"[DONE] total_train_time_s={total_dt:.1f}  best_val_acc={best_val_acc:.4f}")
    print(f"[NOTE] Constraint reminder: training must finish within 3 hours per dataset. fileciteturn1file1L26-L27")


if __name__ == "__main__":
    main()
