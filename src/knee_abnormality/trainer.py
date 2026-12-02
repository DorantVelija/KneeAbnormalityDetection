"""Shared AMP-enabled training loop and study-level checkpoint selection."""

from __future__ import annotations

import copy
from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm

from .validation import (
    aggregate_study_predictions,
    audit_split_overlap,
    evaluate_by_label_source,
    evaluate_multilabel,
    evaluate_nested_oof,
    make_group_kfold_splits,
    run_inference,
)


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    desc: str = "Training",
) -> float:
    """Train model for one epoch with optional CUDA mixed precision."""
    model.train()
    running_loss = 0.0
    total_samples = 0
    use_amp = device.type == "cuda"

    for images, labels, _ in tqdm(loader, desc=desc, leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        total_samples += batch_size

    return running_loss / max(1, total_samples)


def fit_model(
    model: nn.Module,
    train_loader,
    val_loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    label_cols: list[str],
    epochs: int = 5,
    checkpoint_path: str | Path | None = None,
    scheduler=None,
    pooling: str = "mean",
    tag: str = "Model",
) -> tuple[nn.Module, list[dict]]:
    """Train across epochs and select best weights by study-level Macro AUROC."""
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    best_auroc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            desc=f"{tag} Epoch {epoch}/{epochs}",
        )
        if scheduler is not None:
            scheduler.step()

        uids, y_true, y_prob = run_inference(model, val_loader, device)
        _, study_true, study_prob = aggregate_study_predictions(
            uids, y_true, y_prob, pooling=pooling
        )
        metrics_df = evaluate_multilabel(study_true, study_prob, label_cols)

        macro_auroc = float(metrics_df["AUROC"].mean())
        macro_prauc = float(metrics_df["PR_AUC"].mean())
        default_f1 = float(metrics_df["Default_F1_0.5"].mean())
        mean_brier = float(metrics_df["Brier_Score"].mean())

        print(
            f"[{tag}] Epoch {epoch}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Study Macro AUROC: {macro_auroc:.4f} | "
            f"Study PR-AUC: {macro_prauc:.4f} | "
            f"Default F1: {default_f1:.4f} | "
            f"Brier: {mean_brier:.4f}"
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "study_macro_auroc": round(macro_auroc, 4),
                "study_macro_prauc": round(macro_prauc, 4),
                "default_macro_f1": round(default_f1, 4),
                "brier_score": round(mean_brier, 4),
            }
        )

        if macro_auroc > best_auroc:
            best_auroc = macro_auroc
            best_state = copy.deepcopy(model.state_dict())
            if checkpoint_path is not None:
                Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
                torch.save(best_state, checkpoint_path)
                print(f"  --> Saved best checkpoint to {checkpoint_path} (AUROC={best_auroc:.4f})")

    model.load_state_dict(best_state)
    return model, history


def run_kfold_experiment(
    arch: str,
    df,
    study_to_series,
    uid_map,
    series_meta,
    label_cols: list[str],
    device: torch.device,
    epochs: int = 4,
    batch_size: int = 64,
    lr: float = 1e-4,
    loss_name: str = "focal",
    central_slices: int = 5,
    strategy: str = "series_aware",
    pooling: str = "mean",
    n_splits: int = 5,
    checkpoint_path: str | Path | None = None,
    oof_path: str | Path | None = None,
    num_workers: int | None = None,
) -> dict:
    """Run leak-free GroupKFold training + nested-OOF study-level evaluation."""
    import copy
    import numpy as np
    import torch.optim as optim
    from torch.utils.data import DataLoader

    from .config import get_dataloader_kwargs
    from .data import DiagnosticKneeDataset, get_transforms
    from .losses import build_loss
    from .models import create_model

    train_tf, eval_tf = get_transforms()
    dl_kwargs = get_dataloader_kwargs(device, num_workers)
    folds = make_group_kfold_splits(df, n_splits=n_splits)

    all_slice_uids, all_slice_true, all_slice_prob, all_slice_folds = [], [], [], []
    all_study_uids, all_study_true, all_study_prob, all_study_folds = [], [], [], []
    best_fold_auc = -1.0
    best_fold_state = None

    for fold_num, (train_idx, val_idx) in enumerate(folds, start=1):
        train_df, val_df = df.iloc[train_idx], df.iloc[val_idx]
        audit_split_overlap(
            train_df["StudyInstanceUID"], val_df["StudyInstanceUID"], strict=True
        )
        print(f"\n=== [{arch.upper()}] Fold {fold_num}/{n_splits} (Studies: train={len(train_df)}, val={len(val_df)}) ===")

        train_ds = DiagnosticKneeDataset(
            train_df,
            study_to_series,
            uid_map,
            label_cols=label_cols,
            transform=train_tf,
            central_slices=central_slices,
            strategy=strategy,
            series_meta_df=series_meta,
        )
        val_ds = DiagnosticKneeDataset(
            val_df,
            study_to_series,
            uid_map,
            label_cols=label_cols,
            transform=eval_tf,
            central_slices=central_slices,
            strategy=strategy,
            series_meta_df=series_meta,
        )

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, **dl_kwargs)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **dl_kwargs)

        model = create_model(arch, num_classes=len(label_cols), pretrained=True, device=device)
        criterion = build_loss(loss_name)
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

        model, _ = fit_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            label_cols=label_cols,
            epochs=epochs,
            checkpoint_path=None,
            scheduler=scheduler,
            pooling=pooling,
            tag=f"{arch}-F{fold_num}",
        )

        slice_uids, slice_true, slice_prob = run_inference(model, val_loader, device)
        study_uids, study_true, study_prob = aggregate_study_predictions(
            slice_uids, slice_true, slice_prob, pooling=pooling
        )
        fold_metrics = evaluate_multilabel(study_true, study_prob, label_cols)
        fold_auc = float(fold_metrics["AUROC"].mean())
        if fold_auc > best_fold_auc:
            best_fold_auc = fold_auc
            best_fold_state = copy.deepcopy(model.state_dict())

        all_slice_uids.append(slice_uids)
        all_slice_true.append(slice_true)
        all_slice_prob.append(slice_prob)
        all_slice_folds.append(np.full(len(slice_uids), fold_num, dtype=np.int32))

        all_study_uids.append(study_uids)
        all_study_true.append(study_true)
        all_study_prob.append(study_prob)
        all_study_folds.append(np.full(len(study_uids), fold_num, dtype=np.int32))

    if checkpoint_path is not None and best_fold_state is not None:
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_fold_state, checkpoint_path)
        print(f"\nSaved best {arch} K-Fold checkpoint to {checkpoint_path} (AUROC={best_fold_auc:.4f})")

    cat_slice_uids = np.concatenate(all_slice_uids)
    cat_slice_true = np.vstack(all_slice_true)
    cat_slice_prob = np.vstack(all_slice_prob)
    cat_slice_folds = np.concatenate(all_slice_folds)

    cat_study_uids = np.concatenate(all_study_uids)
    cat_study_true = np.vstack(all_study_true)
    cat_study_prob = np.vstack(all_study_prob)
    cat_study_folds = np.concatenate(all_study_folds)

    if oof_path is not None:
        Path(oof_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            oof_path,
            study_uids=cat_study_uids,
            study_true=cat_study_true,
            study_prob=cat_study_prob,
            study_folds=cat_study_folds,
            slice_uids=cat_slice_uids,
            slice_true=cat_slice_true,
            slice_prob=cat_slice_prob,
            slice_folds=cat_slice_folds,
        )
        print(f"Saved OOF predictions to {oof_path}")

    fold_summary_df, overall_df, global_thresholds = evaluate_nested_oof(
        cat_study_uids, cat_study_true, cat_study_prob, cat_study_folds, label_cols
    )
    subgroup_df = evaluate_by_label_source(
        df, cat_study_uids, cat_study_true, cat_study_prob, label_cols, global_thresholds
    )

    return {
        "arch": arch,
        "study_uids": cat_study_uids,
        "study_true": cat_study_true,
        "study_prob": cat_study_prob,
        "study_folds": cat_study_folds,
        "slice_uids": cat_slice_uids,
        "slice_true": cat_slice_true,
        "slice_prob": cat_slice_prob,
        "slice_folds": cat_slice_folds,
        "fold_summary": fold_summary_df,
        "overall_metrics": overall_df,
        "thresholds": global_thresholds,
        "subgroup_metrics": subgroup_df,
    }
