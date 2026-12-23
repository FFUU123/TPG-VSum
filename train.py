#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# train.py  –  end-to-end 5-fold 训练 + 验证 + 保存 best 权重
# ----------------------------------------------------------

import os, h5py, shutil, math, numpy as np, torch, torch.nn.functional as F
from pathlib import Path

from tqdm import tqdm
from torch.optim.swa_utils import AveragedModel

from config import get_config
from dataset import create_dataloader
from evaluation_metrics import get_corr_coeff
from generate_summary import generate_summary
from model import set_model
from utils import report_params, print_args, get_gt, dpp_diversity_loss, spearman_soft_loss
from models.GoogleNet import GoogleNet_Att  # 只为 sanity-check

import torch.backends.cudnn as cudnn

cudnn.benchmark = True
cudnn.enabled = True

# ——————————————————— 环境 & 基础 ———————————————————
# os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
# torch.autograd.set_detect_anomaly(True)
np.set_printoptions(precision=3, suppress=True)

cfg = get_config(parse=False)  # 不读取命令行
cfg.datasets = ["TVSum", "SumMe"]
supported = {'TVSum', 'SumMe'}
cfg.datasets = [str(d).strip() for d in cfg.datasets if str(d).strip() in supported]
print("[DEBUG] datasets to run:", cfg.datasets)
if not cfg.datasets:
    raise RuntimeError("No supported datasets left (expect TVSum or SumMe).")

cfg.num_selected = 25

cfg.epochs_finetune = None
finetune_epochs = None

single_only = getattr(cfg, 'single_split', None)  # ← 没有就默认为 None          # 不读取命令行
device = torch.device(cfg.device)

resume_ckpt = cfg.resume_ckpt  # 路径或 None
finetune_epochs = cfg.epochs_finetune  # int 或 None


def simple_kfold(n_splits, n_samples, shuffle=True, random_state=42):
    rng = np.random.default_rng(random_state)
    idx = np.arange(n_samples)
    if shuffle:
        rng.shuffle(idx)
    fold_sizes = np.full(n_splits, n_samples // n_splits, dtype=int)
    fold_sizes[: n_samples % n_splits] += 1
    current = 0
    for fold_size in fold_sizes:
        start, stop = current, current + fold_size
        test_idx = idx[start:stop]
        train_idx = np.concatenate([idx[:start], idx[stop:]])
        yield train_idx, test_idx
        current = stop


if "SumMe" in cfg.datasets:
    cfg.learning_rate = "3e-4"  # 字符串 → 与默认保持一致类型
    cfg.epochs = 80
    cfg.lam = 0.30
    cfg.L_cov_w = 0.20
    cfg.rank_w = 0.10
    cfg.div_w = 0.03  # 约束选出的关键帧之间不冗余，避免挑选内容高度相似的帧。
    cfg.adapt_phi = True

print_args(cfg)
report_params(
    model_name=cfg.model_name, Scale=cfg.Scale, Softmax_axis=cfg.Softmax_axis,
    Balance=cfg.Balance, Positional_encoding=cfg.Positional_encoding,
    Positional_encoding_shape=cfg.Positional_encoding_shape,
    Positional_encoding_way=cfg.Positional_encoding_way,
    Dropout_on=cfg.Dropout_on, Dropout_ratio=cfg.Dropout_ratio,
    Classifier_on=cfg.Classifier_on, CLS_on=cfg.CLS_on, CLS_mix=cfg.CLS_mix,
    key_value_emb=cfg.key_value_emb, Skip_connection=cfg.Skip_connection,
    Layernorm=cfg.Layernorm
)

Path("./weights").mkdir(exist_ok=True, parents=True)

supported = {'TVSum', 'SumMe'}
cfg.datasets = [d for d in cfg.datasets if str(d).strip() in supported]
if not cfg.datasets:
    raise RuntimeError("No supported datasets left (expect one of: TVSum, SumMe).")

# ——————————————————— 训练⧸验证 ———————————————————

cfg.datasets = [str(d).strip() for d in cfg.datasets]
for dataset in tqdm(cfg.datasets, desc="DATASET", ncols=72):
    print(f"\n══════════════ {dataset} ══════════════")

    try:
        user_scores = get_gt(dataset)
    except Exception as e:
        import traceback;

        traceback.print_exc()
        raise SystemExit(f"[FATAL] get_gt({dataset}) 失败: {e}")

    dataset_len = 25 if dataset == "SumMe" else 50  # SumMe / TVSum
    video_idx = np.arange(dataset_len)
    batch_size = 1 if cfg.batch_size == "1" else int(
        (cfg.SumMe_len if dataset == "SumMe" else cfg.TVSum_len) *
        0.8 * float(cfg.batch_size)
    )

    single_only = getattr(cfg, 'single_split', None)  # None 或 '1'...'5'
    for split_id, (train_idx, test_idx) in enumerate(simple_kfold(5, len(video_idx), shuffle=True, random_state=42), 1):
        # —— 若指定只跑单 split 且当前不是目标，直接跳过 ——
        if single_only and str(split_id) != str(single_only):
            continue
        print(f"\n──── Split {split_id} ────")

        try:
            train_loader, test_loader = create_dataloader(
                dataset=dataset, train_idx=train_idx, test_idx=test_idx,
                batch_size=batch_size, shuffle_train=True
            )
        except Exception as e:
            import traceback;

            traceback.print_exc()
            raise SystemExit(f"[FATAL] create_dataloader({dataset}) 失败: {e}")

        model = set_model(
            model_name=cfg.model_name, Scale=cfg.Scale, Softmax_axis=cfg.Softmax_axis,
            Balance=cfg.Balance, Positional_encoding=cfg.Positional_encoding,
            Positional_encoding_shape=cfg.Positional_encoding_shape,
            Positional_encoding_way=cfg.Positional_encoding_way,
            Dropout_on=cfg.Dropout_on, Dropout_ratio=cfg.Dropout_ratio,
            Classifier_on=cfg.Classifier_on, CLS_on=cfg.CLS_on, CLS_mix=cfg.CLS_mix,
            key_value_emb=cfg.key_value_emb, Skip_connection=cfg.Skip_connection,
            Layernorm=cfg.Layernorm
        ).to(device)

        # ---------------- Resume / Finetune ----------------
        if resume_ckpt:
            print(f'✓  Resume from {resume_ckpt}')
            model.load_state_dict(torch.load(resume_ckpt, map_location=device),
                                  strict=False)

        # 2) 先创建 EMA（两种模式都用得到）
        ema = AveragedModel(model)

        # 3) 判定是否只微调 graph_head
        has_gh = hasattr(model, "graph_head")

        if finetune_epochs and has_gh:  # —— 微调模式 & 存在 GraphHead ——
            # 3-a 冻结 backbone，只保留 graph_head
            for n, p in model.named_parameters():
                p.requires_grad_('graph_head' in n)  # True / False OK

            base_lr = 5e-3  # graph_head 较大 lr
            total_epochs = finetune_epochs

        else:  # —— 全量训练（包括：没开 finetune，或模型根本没 graph_head） ——
            if finetune_epochs and not has_gh:
                print("⚠ finetune_epochs 被设置，但当前模型没有 graph_head，已回退为全量训练。")
            base_lr = float(cfg.learning_rate)
            total_epochs = cfg.epochs

        # 4) 现在再统计哪些参数可训练
        graph_head = getattr(model, "graph_head", None)
        if graph_head is not None:
            gh_params = [p for p in graph_head.parameters() if p.requires_grad]
        else:
            gh_params = []

        gh_param_ids = {id(p) for p in gh_params}
        other_params = [
            p for p in model.parameters()
            if p.requires_grad and id(p) not in gh_param_ids
        ]

        # 5) 构建优化器
        # optimizer = torch.optim.Adam(
        #     [{"params": other_params, "lr": base_lr}] +          # 为空时自动跳过
        #     [{"params": gh_params,     "lr": base_lr * 4}],
        #     weight_decay=float(cfg.weight_decay)
        # )
        param_groups = [{"params": other_params, "lr": base_lr}]
        if len(gh_params) > 0:  # 只有在存在 GraphHead 参数时才追加这个组
            param_groups.append({"params": gh_params, "lr": base_lr * 4})
        optimizer = torch.optim.Adam(param_groups, weight_decay=float(cfg.weight_decay))
        # （可选）验证微调时 other_params 是否真的为空
        if finetune_epochs and has_gh:
            assert len(other_params) == 0, "Backbone 仍在训练！请检查 requires_grad_ 设置"

        if (dataset == "SumMe" and Path("./weights/TVSum_pretrain.pt").exists()
                and resume_ckpt is None):
            state = torch.load("./weights/TVSum_pretrain.pt", map_location=device)
            model.load_state_dict(state, strict=False)
            print("✓  Loaded TVSum_pretrain.pt for SumMe fine-tune")

        criterion = torch.nn.MSELoss()

        # 基础学习率

        # —— 拆分 graph_head 参数，给它更大学习率 ——

        save_path = Path(f"./weights/{dataset}/split{split_id}.pt")
        save_path.parent.mkdir(parents=True, exist_ok=True)
        best_metric = -math.inf
        best_k = -1e9
        best_s = -1e9
        if dataset == "SumMe" and split_id == 4:
            best_sp, patience = -1e9, 6

            # ========== Epoch Loop ==========
        for epoch in range(total_epochs):
            # —— Warm-up：前 5 epoch 把 graph_head 的 LR 再翻倍 ——
            if len(gh_params) > 0:
                if epoch < 5:
                    for g in optimizer.param_groups:
                        if any(id(p) in gh_param_ids for p in g["params"]):
                            g["lr"] = base_lr * 8
                elif epoch == 5:
                    for g in optimizer.param_groups:
                        if any(id(p) in gh_param_ids for p in g["params"]):
                            g["lr"] = base_lr * 4
            # —— ① TRAIN ---------------------------------------------------
            model.train()
            accum_steps = batch_size  # 你原来的 cnt_bucket 语义就是累积步数
            scaler = torch.cuda.amp.GradScaler(enabled=True)  # 可省略 AMP

            loss_accum_value = 0.0
            pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1:03d} - TRAIN", leave=False, ncols=72)
            for step, (feat, gtscore, ds_name, vid) in enumerate(pbar, 1):
                feat, gtscore = feat.to(device), gtscore.to(device)

                with torch.cuda.amp.autocast(enabled=True):
                    out = model(feat)
                    pred = out["prediction"].squeeze(0)
                    att_w = out["importance"].squeeze(0)
                    gt = gtscore.squeeze(0)

                    T = att_w.size(0)
                    if gt.size(0) != T:
                        gt = F.pad(gt, (0, max(0, T - gt.size(0))))[:T]

                    idx = out["topk_idx"]
                    if idx is None or idx.numel() == 0:
                        phi = float(type(model)._adaptive_ratio(T, base=0.18, max_r=0.30, tau=300))
                        K = max(1, int(round(phi * T)))
                        idx = att_w.topk(min(K, T)).indices
                    idx = idx.long()

                    if pred.dim() > 1:
                        pred = pred.squeeze()
                    if pred.size(0) == T:
                        loss_key = F.mse_loss(pred[idx], gt[idx])
                    elif pred.size(0) == idx.numel():
                        loss_key = F.mse_loss(pred, gt[idx])
                    else:
                        raise RuntimeError(f"pred shape {pred.shape} doesn't match T={T} or K={idx.numel()}.")

                    # —— 其余 loss 与原逻辑相同 —— #
                    with h5py.File(f"./data/eccv16_dataset_{ds_name.lower()}_google_pool5.h5", "r") as h5:
                        n_seg = torch.as_tensor(np.array(h5[vid]["n_frame_per_seg"]),
                                                dtype=torch.long, device=att_w.device)
                    quota = torch.round(n_seg.float() / n_seg.sum() * idx.numel()).long()
                    quota[0] += idx.numel() - quota.sum()
                    seg_id = torch.repeat_interleave(torch.arange(len(n_seg), device=att_w.device), n_seg)
                    sel_cnt = torch.bincount(seg_id[idx], minlength=len(n_seg))
                    L_cov = F.l1_loss(sel_cnt.float(), quota.float())

                    L_rank = torch.nan_to_num(spearman_soft_loss(
                        out["feat_all"].matmul(torch.ones(out["feat_all"].size(1), device=out["feat_all"].device)), gt
                    ))

                    feat_sel = out["feat_sel"]
                    if feat_sel.numel() == 0 or feat_sel.size(0) < 2:
                        L_div = torch.tensor(0., device=pred.device)
                    else:
                        # 关键：退出 autocast，以 FP32 计算 logdet
                        with torch.cuda.amp.autocast(enabled=False):
                            L_div = dpp_diversity_loss(feat_sel.to(torch.float32), max_m=100, jitter=1e-5)

                    att_w_norm = att_w / (att_w.sum() + 1e-6)
                    entropy = -(att_w_norm * (att_w_norm + 1e-12).log()).sum()
                    uniform = torch.full_like(att_w_norm, 1. / att_w_norm.shape[0])
                    kl_att = F.kl_div(att_w_norm.log(), uniform, reduction='batchmean')

                    gt_mask = (gt > gt.mean()).float()

                    # --- 首选：logits 路径（AMP 安全） ---
                    if "importance_logit" in out and out["importance_logit"] is not None:
                        logit = out["importance_logit"]  # (T,)
                        L_imp = F.binary_cross_entropy_with_logits(
                            logit, gt_mask.to(logit.dtype)
                        )
                    else:
                        # --- 回退：概率版（在 FP32 & autocast False 下计算） ---
                        with torch.cuda.amp.autocast(enabled=False):
                            p = out["importance"].to(torch.float32).clamp(1e-6, 1 - 1e-6)
                            t = gt_mask.to(torch.float32)
                            L_imp = F.binary_cross_entropy(p, t)

                    with torch.cuda.amp.autocast(enabled=False):
                        p = att_w.to(torch.float32).clamp(1e-6, 1 - 1e-6)  # 防 log(0)
                        t = gt_mask.to(torch.float32)
                        L_imp = F.binary_cross_entropy(p, t)

                    loss_all = F.mse_loss(
                        out["feat_all"].matmul(torch.ones(out["feat_all"].size(1), device=out["feat_all"].device)), gt
                    )

                    lam, rank_w, div_w, bce_coef = 0.45, 0.25, 0.20, 4.0
                    ent_w = min(epoch / 5.0, 1.0) * 0.40
                    L_std_penalty = torch.tensor(0.0, device=pred.device)
                    if att_w.std().item() < 1e-3:
                        L_std_penalty = torch.tensor(1.0, device=pred.device)

                    total_loss = (lam * loss_key +
                                  (1 - lam) * loss_all +
                                  cfg.L_cov_w * L_cov +
                                  div_w * L_div +
                                  rank_w * L_rank +
                                  bce_coef * L_imp +
                                  ent_w * entropy +
                                  0.05 * kl_att +
                                  0.10 * L_std_penalty)

                    total_loss = total_loss / accum_steps  # 梯度累积缩放

                if not torch.isfinite(total_loss):
                    optimizer.zero_grad(set_to_none=True)
                    continue
                scaler.scale(total_loss).backward()
                loss_accum_value += float(total_loss.detach().item())

                if step % accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    ema.update_parameters(model)
                    loss_accum_value = 0.0

            # 处理剩余 batch
            tail = len(train_loader) % accum_steps
            if tail != 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                ema.update_parameters(model)

            # —— ② VALID ---------------------------------------------------
            # —— ② VALID ---------------------------------------------------
            model.eval()
            val_kd, val_sp = [], []
            with torch.no_grad():
                for feat, gtscore, ds_name, vid in test_loader:
                    feat = feat.to(device)
                    out = model(feat)

                    pred = out["prediction"].squeeze().cpu().numpy()
                    att = out["importance"].squeeze().cpu().numpy()

                    with h5py.File(f"./data/eccv16_dataset_{ds_name.lower()}_google_pool5.h5", "r") as h5:
                        g = h5[vid]
                        sb = np.array(g["change_points"])
                        n_fr = int(g["n_frames"][()])
                        picks = np.array(g["picks"])
                        usr_sum = np.array(g.get("user_summary", []))  # (num_users, n_frames) for SumMe

                    # 选帧（这里你是用 att 做 Top-K）
                    T = len(att)
                    phi = 0.20
                    K = max(1, int(round(phi * T)))
                    sel = np.argsort(-att)[:K]

                    frame_scores = np.zeros_like(att, dtype=np.float32)  # 长度 = T
                    frame_scores[sel] = 1.0
                    summary = generate_summary([sb], [frame_scores.tolist()], [n_fr], [picks])[0]  # (n_frames,)

                    if ds_name == "SumMe":
                        # SumMe: user_summary 为 (num_users, n_frames)，先聚合为 1D
                        gt_1d = usr_sum.mean(axis=0).astype(np.float32) if usr_sum.size else np.zeros(n_fr,
                                                                                                      dtype=np.float32)
                        sp, kd = get_corr_coeff([summary], [vid], 'SumMe', gt_1d)
                    else:
                        # TVSum: 用 T 维连续分数（att）对齐到 picks 做相关性
                        scr = np.resize(att, picks.shape)  # 连续预测对齐到 picks 的长度


                        def _tvsum_gt_for(vid_str, user_scores_list, picks_len):
                            # 把 'video_XX' 转为 0-based 下标
                            try:
                                idx = int(str(vid_str).split('_')[-1]) - 1
                            except Exception:
                                idx = int(vid_str) if str(vid_str).isdigit() else 0

                            gt = np.asarray(user_scores_list[idx])  # (20, L) 或 (L,)
                            if gt.ndim == 2:
                                gt = gt.mean(axis=0)  # 对 20 位标注者求均值
                            if gt.shape[0] != picks_len:
                                gt = np.resize(gt, picks_len)  # 与 picks 做安全对齐
                            return gt.astype(np.float32)


                        gt_tv = _tvsum_gt_for(vid, user_scores, len(picks))
                        sp, kd = get_corr_coeff([scr], [vid], 'TVSum', gt_tv)

                    val_kd.append(0.0 if np.isnan(kd) else kd)
                    val_sp.append(0.0 if np.isnan(sp) else sp)

            # ③ 评估 & 保存最佳模型
            mean_k = float(np.mean(val_kd)) if val_kd else 0.0
            mean_s = float(np.mean(val_sp)) if val_sp else 0.0
            metric = mean_s

            print(f"[{dataset}-S{split_id}] Epoch {epoch + 1:03d}: "
                  f"Kendall={mean_k:.4f}, Spearman={mean_s:.4f}")

            if metric > best_metric:
                best_metric = metric
                best_k = mean_k  # ← 更新 best kendall
                best_s = mean_s  # ← 更新 best spearman
                print(f"  ✔  Saved new BEST (epoch {epoch + 1}, metric {metric:.4f}) → {save_path}")
                torch.save(ema.module.state_dict(), save_path)

            # ✅ 每轮都打印一次 best
            print(f"[Split{split_id}] (split{split_id}.pt)  Kendall={best_k:.3f}, Spearman={best_s:.3f}")

            # 最后模型（不管是不是 best）都保存 last.pt
            torch.save(ema.module.state_dict(), Path(f"./weights/{dataset}/split{split_id}_last.pt"))
