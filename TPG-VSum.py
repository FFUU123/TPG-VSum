import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch import Tensor
from typing import Any, Callable, List, Optional, Tuple

from models.positional_encoding import FixedPositionalEncoding, LearnablePositionalEncoding, RelativePositionalEncoding, \
    ConditionalPositionalEncoding

from torch_geometric.nn import SAGEConv

#from torch.utils.checkpoint import checkpoint


def ckpt(module, *inputs):
    """
    现在不再使用 torch.utils.checkpoint，直接正常前向。
    这样就不会和 DDP 的 backward 冲突。
    """
    return module(*inputs)

class GraphHead(nn.Module):
    def __init__(self, dim=1024, layers=3,
                 knn_k=15, knn_chunk=256, temporal_window=30, use_fp16=True):
        super().__init__()
        self.sage_layers = nn.ModuleList([SAGEConv(dim, dim) for _ in range(layers)])
        self.act = nn.ReLU()
        self.fc = nn.Linear(dim, 1)

        self.knn_k = knn_k
        self.knn_chunk = knn_chunk
        self.temporal_window = temporal_window  # 限制 |i-j| <= window，极省显存
        self.use_fp16 = use_fp16  # 仅用于构边时的相似度计算

    @torch.no_grad()
    def _build_edges(self, feats: torch.Tensor) -> torch.Tensor:
        dev = feats.device
        T, D = feats.shape

        # 先做L2归一化，后面用 matmul 当余弦
        f = F.normalize(feats, dim=-1)

        # 1) 时间窗口（最省显存）
        if self.temporal_window and self.temporal_window > 0:
            w = int(self.temporal_window)
            src_all, dst_all = [], []
            for i in range(T):
                j0 = max(0, i - w);
                j1 = min(T, i + w + 1)
                q = f[i:i + 1]  # (1,D)
                cand = f[j0:j1]  # (C,D)
                S = q @ cand.T  # (1,C)
                k = min(self.knn_k, S.size(1))
                topk = S.squeeze(0).topk(k=k, dim=-1).indices
                dst = torch.arange(j0, j1, device=dev, dtype=torch.long)[topk]
                src = torch.full((k,), i, device=dev, dtype=torch.long)
                src_all.append(src);
                dst_all.append(dst)
            src = torch.cat(src_all);
            dst = torch.cat(dst_all)
            return torch.stack([src, dst], dim=0)

        # 2) 全局分块 top-k（次省显存）
        f_local = f
        try:
            if self.use_fp16 and f_local.is_cuda:
                f_local = f_local.half()
            src_all, dst_all = [], []
            for i in range(0, T, self.knn_chunk):
                Fi = f_local[i:i + self.knn_chunk]  # (c,D)
                S = Fi @ f_local.T  # (c,T)
                k = min(self.knn_k, S.size(1))
                idx = S.topk(k=k, dim=1).indices  # (c,k)
                src = torch.arange(i, i + Fi.size(0), device=f_local.device, dtype=torch.long).unsqueeze(1).expand_as(
                    idx)
                src_all.append(src.reshape(-1))
                dst_all.append(idx.reshape(-1))
                del S
            src = torch.cat(src_all);
            dst = torch.cat(dst_all)
            return torch.stack([src, dst], dim=0).to(dev)
        except RuntimeError:
            # 万一仍然 OOM，退回 CPU 构边
            f_cpu = f.cpu()
            src_all, dst_all = [], []
            for i in range(0, T, self.knn_chunk):
                Fi = f_cpu[i:i + self.knn_chunk]
                S = Fi @ f_cpu.T
                k = min(self.knn_k, S.size(1))
                idx = S.topk(k=k, dim=1).indices
                src = torch.arange(i, i + Fi.size(0), device=f_cpu.device, dtype=torch.long).unsqueeze(1).expand_as(idx)
                src_all.append(src.reshape(-1))
                dst_all.append(idx.reshape(-1))
            src = torch.cat(src_all);
            dst = torch.cat(dst_all)
            return torch.stack([src, dst], dim=0).to(dev)

    def forward(self, feats: torch.Tensor, edge_index: Optional[Tensor] = None):
        if edge_index is None:
            edge_index = self._build_edges(feats)
        h = feats
        for sage in self.sage_layers:
            h = self.act(sage(h, edge_index))
        logits = self.fc(h).squeeze(-1)
        return logits



class SimpleImportanceHead(nn.Module):
    """
    不构图、不用GNN，只对每一帧特征单独打分的头。
    输入: feats (T, D)
    输出: logits (T,)
    """
    def __init__(self, dim=1024, hidden=512):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        h = self.act(self.fc1(feats))        # (T, hidden)
        logits = self.fc2(h).squeeze(-1)     # (T,)
        return logits

class TimePromptFusion(nn.Module):
    """
    每帧插入 M 个时间提示（learnable），与该帧特征做一次块内注意力融合，输出仍为每帧 1 个 D 向量。
    """

    def __init__(self, dim: int, max_frames: int = 4096, M: int = 2):
        super().__init__()
        self.dim = dim
        self.M = M
        self.time_prompt = nn.Embedding(max_frames, dim)  # e_t
        self.slot_embed = nn.Embedding(M, dim)  # p_j
        # 块内注意力：W2(ReLU(W1(x))) → 标量权重
        self.attn_w1 = nn.Linear(dim, dim)
        self.attn_w2 = nn.Linear(dim, 1)
        # 融合后做一个轻量投影 + 残差
        self.proj = nn.Linear(dim, dim)
        self.alpha = nn.Parameter(torch.tensor(1.0))  # 融合强度（可学）

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        """
        x_seq: (T, D)  —— 每帧 CNN 特征
        return: (T, D) —— 融合时间提示后的帧特征
        """
        device = x_seq.device
        dtype = x_seq.dtype
        T, D = x_seq.shape
        # 1) 时间提示 e_t，和 M 个槽位 p_j
        t_ids = torch.arange(T, device=device)
        e_t = self.time_prompt(t_ids)  # (T, D)
        p_j = self.slot_embed(torch.arange(self.M, device=device))  # (M, D)

        # 2) 构造 M 个提示：e_t + p_j
        #    (T, 1, D) + (1, M, D) → (T, M, D)
        prompts = e_t.unsqueeze(1) + p_j.unsqueeze(0)

        # 3) 与帧向量拼块：block = [prompt_1..M, frame] → (T, M+1, D)
        block = torch.cat([prompts, x_seq.unsqueeze(1)], dim=1)

        # 4) 块内注意力
        h = torch.relu(self.attn_w1(block))  # (T, M+1, D)
        score = self.attn_w2(h).squeeze(-1)  # (T, M+1)
        weight = torch.softmax(score, dim=1)  # (T, M+1)
        fused = torch.einsum('tmd,tm->td', block, weight)  # (T, D)

        # 5) 轻量投影 + 残差
        out = x_seq + self.alpha * self.proj(fused)
        return out


# Channel Attention Module
class ChannelAttention(nn.Module):
    def __init__(self, in_channels: int, reduction: int = 16):
        super(ChannelAttention, self).__init__()
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False)
        self.relu = nn.ReLU()
        self.fc2 = nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        avg_out = self.global_avg_pool(x)
        avg_out = self.fc1(avg_out)
        avg_out = self.relu(avg_out)
        avg_out = self.fc2(avg_out)
        return x * self.sigmoid(avg_out)


# Edit GoogleNet by replacing last parts with adaptive average pooling layers
class GoogleNet_Att(nn.Module):
    __constants__ = ["aux_logits", "transform_input"]

    # ---------- helper ----------
    def forward(self, x: torch.Tensor):
        """
        x: (B, C, T, W)
        """
        n_frame = x.shape[2]
        return self._forward(x, n_frame)

    @staticmethod
    def make_pool(k_w: int, s_w: int) -> nn.Module:
        """
        只在 width(D) 方向做池化，高度(T) 不变。
        若 kernel==stride==1 时直接返回 Identity()，否则返回 MaxPool2d。
        """
        if k_w == 1 and s_w == 1:
            return nn.Identity()
        return nn.MaxPool2d(kernel_size=(1, k_w),
                            stride=(1, s_w),
                            ceil_mode=True)

    @staticmethod
    def conv1d_like(in_c, out_c, k_w, s_w, p_w):
        """conv 只在 width(D) 方向做"""
        return nn.Conv2d(in_c, out_c,
                         kernel_size=(1, k_w),
                         stride=(1, s_w),
                         padding=(0, p_w),
                         bias=False)

    # ----------------------------

    def __init__(self,
                 num_classes: int = 1000,
                 init_weights: Optional[bool] = None) -> None:
        super().__init__()
        cb = BasicConv2d
        mp = GoogleNet_Att.make_pool  # ← 改名更简短
        cv1d = GoogleNet_Att.conv1d_like

        # -------- stem ----------
        self.conv1 = cb(3, 64, kernel_size=7, stride=2, padding=3)
        self.maxpool1 = mp(3, 2)  # 宽度 /2

        self.conv2 = cb(64, 64, kernel_size=1)  # 不变
        self.conv3 = cb(64, 192, kernel_size=3, stride=1, padding=1)
        self.maxpool2 = mp(3, 2)

        # -------- inception 3 ----------
        self.inception3a = Inception(192, 64, 96, 128, 16, 32, 32)
        self.inception3b = Inception(256, 128, 128, 192, 32, 96, 64)
        self.maxpool3 = mp(3, 2)  # 只压宽度

        # -------- inception 4 ----------
        self.inception4a = Inception(480, 192, 96, 208, 16, 48, 64)
        self.inception4b = Inception(512, 160, 112, 224, 24, 64, 64)
        self.inception4c = Inception(512, 128, 128, 256, 24, 64, 64)
        self.inception4d = Inception(512, 112, 144, 288, 32, 64, 64)
        self.inception4e = Inception(528, 256, 160, 320, 32, 128, 128)
        self.maxpool4 = mp(3, 2)  # 同样加了“宽度不足就跳过”逻辑

        # -------- inception 5 ----------
        self.inception5a = Inception(832, 256, 160, 320, 32, 128, 128)
        self.inception5b = Inception(832, 384, 192, 384, 48, 128, 128)

        # -------- channel attention ----------
        self.channel_attention3a = ChannelAttention(256)
        self.channel_attention3b = ChannelAttention(480)
        self.channel_attention4a = ChannelAttention(512)
        self.channel_attention4b = ChannelAttention(512)
        self.channel_attention4c = ChannelAttention(512)
        self.channel_attention4d = ChannelAttention(528)
        self.channel_attention4e = ChannelAttention(832)
        self.channel_attention5a = ChannelAttention(832)
        self.channel_attention5b = ChannelAttention(1024)

        self.fc = nn.Linear(1024, num_classes)

        self.use_time_prompts = True  # 需要时可切换
        self.time_prompt_max_frames = 4096
        self.time_prompt_M = 2
        self.tp_fuse = TimePromptFusion(dim=1024,
                                        max_frames=self.time_prompt_max_frames,
                                        M=self.time_prompt_M)

        if init_weights:
            for m in self.modules():
                if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                    torch.nn.init.trunc_normal_(m.weight, mean=0.0, std=0.01, a=-2, b=2)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)

    def _forward(self, x: Tensor, n_frame) -> Tuple[Tensor, Optional[Tensor], Optional[Tensor]]:
        x = self.conv1(x)
        x = self.maxpool1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.maxpool2(x)

        if self.training:
            # 确保有梯度的输入供 checkpoint 使用
            x.requires_grad_(True)

            x = ckpt(self.inception3a, x);
            x = self.channel_attention3a(x)
            x = ckpt(self.inception3b, x);
            x = self.channel_attention3b(x)
            x = ckpt(self.maxpool3, x)

            x = ckpt(self.inception4a, x);
            x = self.channel_attention4a(x)
            x = ckpt(self.inception4b, x);
            x = self.channel_attention4b(x)
            x = ckpt(self.inception4c, x);
            x = self.channel_attention4c(x)
            x = ckpt(self.inception4d, x);
            x = self.channel_attention4d(x)
            x = ckpt(self.inception4e, x);
            x = self.channel_attention4e(x)
            x = ckpt(self.maxpool4, x)

            x = ckpt(self.inception5a, x);
            x = self.channel_attention5a(x)
            x = ckpt(self.inception5b, x);
            x = self.channel_attention5b(x)
        else:
            # eval 路径不做 checkpoint（更快）
            x = self.inception3a(x);
            x = self.channel_attention3a(x)
            x = self.inception3b(x);
            x = self.channel_attention3b(x)
            x = self.maxpool3(x)

            x = self.inception4a(x);
            x = self.channel_attention4a(x)
            x = self.inception4b(x);
            x = self.channel_attention4b(x)
            x = self.inception4c(x);
            x = self.channel_attention4c(x)
            x = self.inception4d(x);
            x = self.channel_attention4d(x)
            x = self.inception4e(x);
            x = self.channel_attention4e(x)
            x = self.maxpool4(x)

            x = self.inception5a(x);
            x = self.channel_attention5a(x)
            x = self.inception5b(x);
            x = self.channel_attention5b(x)

        # 这里用函数式自适应池化，不创建新模块
        x = F.adaptive_avg_pool2d(x, (n_frame, 1))  # (B,1024,n_frame,1)
        x = x.squeeze(-1).squeeze(0)  # (1024, n_frame)
        x = x.permute(1, 0)  # (n_frame, 1024)

        # ====== 时间提示融合保持不变 ======
        if getattr(self, 'use_time_prompts', False):
            x = self.tp_fuse(x)

        return x


class Inception(nn.Module):
    def __init__(
            self,
            in_channels: int,
            ch1x1: int,
            ch3x3red: int,
            ch3x3: int,
            ch5x5red: int,
            ch5x5: int,
            pool_proj: int,
            conv_block: Optional[Callable[..., nn.Module]] = None,
    ) -> None:
        super().__init__()
        if conv_block is None:
            conv_block = BasicConv2d
        self.branch1 = conv_block(in_channels, ch1x1, kernel_size=1)

        self.branch2 = nn.Sequential(
            conv_block(in_channels, ch3x3red, kernel_size=1), conv_block(ch3x3red, ch3x3, kernel_size=3, padding=1)
        )

        self.branch3 = nn.Sequential(
            conv_block(in_channels, ch5x5red, kernel_size=1),
            conv_block(ch5x5red, ch5x5, kernel_size=3, padding=1),
        )

        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1, ceil_mode=True),
            conv_block(in_channels, pool_proj, kernel_size=1),
        )

    def _forward(self, x: Tensor) -> List[Tensor]:
        branch1 = self.branch1(x)
        branch2 = self.branch2(x)
        branch3 = self.branch3(x)
        branch4 = self.branch4(x)

        outputs = [branch1, branch2, branch3, branch4]
        return outputs

    def forward(self, x: Tensor) -> Tensor:
        outputs = self._forward(x)
        return torch.cat(outputs, 1)


class BasicConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, **kwargs: Any) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, bias=False, **kwargs)
        self.bn = nn.BatchNorm2d(out_channels, eps=0.001)

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv(x)
        x = self.bn(x)

        return F.relu(x, inplace=True)




    # def forward(self, x, k=None, hard=False):
    #     # 汇总概率，最后再 softmax
    #     probs = torch.stack([h(x, hard=False)[0] for h in self.heads])
    #     prob  = probs.mean(0)
    #     if self.training or not hard:
    #         return prob, None
    #     else:
    #         k = k or int(0.15 * len(prob))
    #         topk = prob.topk(k).indices
    #         return prob, topk


##############################################################################
#   Define our proposed model
##############################################################################
class TPG_GoogleNet(nn.Module):
    def __init__(self,
                 model_name,
                 Scale,
                 Softmax_axis,
                 Balance,
                 Positional_encoding,
                 Positional_encoding_shape,
                 Positional_encoding_way,
                 Dropout_on,
                 Dropout_ratio,
                 Classifier_on,
                 CLS_on,
                 CLS_mix,
                 key_value_emb,
                 Skip_connection,
                 Layernorm,
                 dim=1024):
        super().__init__()
        self.dim = dim
        self.googlenet = GoogleNet_Att()
        self.temporal_encoding = None

        # 只保留 GraphHead
        self.graph_head = GraphHead(dim=self.dim, layers=3, knn_k=15, temporal_window=30, use_fp16=True)

        self.model_name = model_name
        self.Scale = Scale
        self.Softmax_axis = Softmax_axis
        self.Balance = Balance

        self.Positional_encoding = Positional_encoding
        self.Positional_encoding_shape = Positional_encoding_shape
        self.Positional_encoding_way = Positional_encoding_way
        self.Dropout_on = Dropout_on
        self.Dropout_ratio = Dropout_ratio

        self.Classifier_on = Classifier_on
        self.CLS_on = CLS_on
        self.CLS_mix = CLS_mix

        self.key_value_emb = key_value_emb
        self.Skip_connection = Skip_connection
        self.Layernorm = Layernorm

        # ---------------- 位置编码 ----------------
        if self.Positional_encoding is not None:
            if self.Positional_encoding == 'FPE':
                self.Positional_encoding_op = FixedPositionalEncoding(
                    Positional_encoding_shape=self.Positional_encoding_shape,
                    dim=self.dim
                )
            elif self.Positional_encoding == 'RPE':
                self.Positional_encoding_op = RelativePositionalEncoding(
                    Positional_encoding_shape=self.Positional_encoding_shape,
                    dim=self.dim
                )
            elif self.Positional_encoding == 'LPE':
                self.Positional_encoding_op = LearnablePositionalEncoding(
                    Positional_encoding_shape=self.Positional_encoding_shape,
                    dim=self.dim
                )
            elif self.Positional_encoding == 'CPE':
                self.Positional_encoding_op = ConditionalPositionalEncoding(
                    Positional_encoding_shape=self.Positional_encoding_shape,
                    Positional_encoding_way=self.Positional_encoding_way,
                    dim=self.dim
                )
            elif self.Positional_encoding is None:
                pass
            else:
                raise

        if self.Positional_encoding_way == 'Transformer':
            self.Positional_encoding_embedding = nn.Linear(in_features=self.dim, out_features=self.dim)
        elif self.Positional_encoding_way == 'PGL_SUM' or self.Positional_encoding_way is None:
            pass
        else:
            raise

        if self.Dropout_on:
            self.dropout = nn.Dropout(p=float(self.Dropout_ratio))

        # ---------------- 分类头 ----------------
        if self.Classifier_on:
            self.linear1 = nn.Sequential(
                nn.Linear(in_features=self.dim, out_features=self.dim),
                nn.ReLU(),
                nn.Dropout(p=0.5),
                nn.LayerNorm(normalized_shape=self.dim, eps=1e-6)
            )
            self.linear2 = nn.Linear(in_features=self.dim, out_features=1)

            for name, param in self.named_parameters():
                if name in ['linear1.0.weight', 'linear2.0.weight']:
                    nn.init.xavier_uniform_(param, gain=np.sqrt(2.0))
                elif name in ['linear1.0.bias', 'linear2.0.bias']:
                    nn.init.constant_(param, 0.1)
        else:
            self.gap = nn.AdaptiveAvgPool1d(1)

        # ---------------- CLS token ----------------
        if self.CLS_on:
            self.CLS = nn.Parameter(torch.zeros(1, 3, 1, 1024))
            self.adjust = nn.AdaptiveAvgPool2d((None, self.dim))

        # ---------------- KV embedding ----------------
        if self.key_value_emb is not None:
            if self.key_value_emb.lower() == 'k':
                self.key_embedding = nn.Linear(in_features=1024, out_features=self.dim)
            elif self.key_value_emb.lower() == 'v':
                self.value_embedding = nn.Linear(in_features=self.dim, out_features=self.dim)
            elif ''.join(sorted(self.key_value_emb.lower())) == 'kv':
                self.key_embedding = nn.Linear(in_features=1024, out_features=self.dim)
                if self.model_name == 'GoogleNet_Attention':
                    self.value_embedding = nn.Linear(in_features=1024, out_features=self.dim)
            else:
                raise

        if self.Layernorm:
            if self.Skip_connection == 'KC':
                self.layernorm1 = nn.BatchNorm2d(num_features=1)
            elif self.Skip_connection == 'CF':
                self.layernorm2 = nn.BatchNorm2d(num_features=1)
            elif self.Skip_connection == 'IF':
                self.layernorm3 = nn.BatchNorm2d(num_features=1)
            elif self.Skip_connection is None:
                pass
            else:
                raise

    @staticmethod
    def _adaptive_ratio(L, base=0.15, max_r=0.35, tau=300):
        # 这里可以保留 / 不用也行，不影响
        return base + (max_r - base) / (1.0 + np.exp(-(L - tau) / tau))

    def get_value_embedding(self, x, key_value_emb):
        if key_value_emb is None:
            return x

        if key_value_emb.lower() == 'v':
            return self.value_embedding(x)
        elif ''.join(sorted(key_value_emb.lower())) == 'kv':
            if self.model_name == 'GoogleNet_Attention':
                return self.value_embedding(x)
            elif self.model_name == 'GoogleNet':
                return x
        raise ValueError("Invalid key_value_emb option: {}".format(key_value_emb))

    def forward(self, x):
        # x: (B, C, T, W)
        n_frame = x.shape[2]
        adjust = lambda t: F.adaptive_avg_pool2d(t, (n_frame, self.dim))

        # ----- 1. Positional_encoding_way = Transformer 时的预处理 -----
        if self.Positional_encoding_way == 'Transformer':
            x = self.Positional_encoding_embedding(x)

        # CLS token
        if self.CLS_on:
            x = torch.cat((self.CLS, x), dim=2)
            self.adjust.output_size = (n_frame, self.dim)
            x = self.adjust(x)

        # Transformer 风格的位置编码 + Dropout
        if self.Positional_encoding_way == 'Transformer':
            if self.Positional_encoding is not None:
                x = self.Positional_encoding_op(x)
            if self.Dropout_on:
                x = self.dropout(x)
        elif self.Positional_encoding_way in ['PGL_SUM', None]:
            pass
        else:
            raise

        # Key embedding
        if self.key_value_emb is not None and self.key_value_emb.lower() in ['k', 'kv']:
            key = self.key_embedding(x)
        elif self.key_value_emb is None:
            key = x
        else:
            raise

        # ----- 2. GoogleNet backbone + Channel Attention -----
        x_att = self.googlenet(key)  # (T, D=1024)

        # Skip connection (KC)
        if self.Skip_connection is not None:
            if self.Skip_connection == 'KC':
                x_att = x_att + key.squeeze(0)[0]
                if self.Layernorm:
                    x_att = self.layernorm1(x_att.unsqueeze(0).unsqueeze(0)).squeeze(0).squeeze(0)
            elif self.Skip_connection in ['CF', 'IF']:
                pass
            else:
                raise

        # Combine CLS token (CNN)
        if self.CLS_on and self.CLS_mix == 'CNN':
            self.adjust.output_size = (n_frame, self.dim)
            x_att = self.adjust(x_att.unsqueeze(0)).squeeze(0)
            x = self.adjust(x.squeeze(0)).unsqueeze(0)

        # Scaling factor
        if self.Scale is not None:
            if self.Scale == 'D':
                scaling_factor = x_att.shape[1]
            elif self.Scale == 'T':
                scaling_factor = x_att.shape[0]
            elif self.Scale == 'T_D':
                scaling_factor = x_att.shape[0] * x_att.shape[1]
            else:
                raise
            scaling_factor = scaling_factor ** 0.5
            x_att = x_att / scaling_factor

        # PGL-SUM 风格的位置编码
        if self.Positional_encoding_way == 'PGL_SUM':
            if self.Positional_encoding is not None:
                x_att = self.Positional_encoding_op(x_att)
        elif self.Positional_encoding_way in ['Transformer', None]:
            pass
        else:
            raise

        # ----- 3. softmax_axis 决定注意力的方向 -----
        x = x.squeeze(0)[0]
        if self.Softmax_axis == 'T':
            temporal_attention = F.softmax(x_att, dim=0)
        elif self.Softmax_axis == 'D':
            spatial_attention = F.softmax(x_att, dim=1)
        elif self.Softmax_axis == 'TD':
            temporal_attention = F.softmax(x_att, dim=0)
            spatial_attention = F.softmax(x_att, dim=1)
        elif self.Softmax_axis is None:
            pass
        else:
            raise

        # CLS + softmax 混合模式
        if self.CLS_on and self.CLS_mix == 'SM':
            if self.Softmax_axis == 'T':
                temporal_attention = adjust(temporal_attention.unsqueeze(0)).squeeze(0)
            elif self.Softmax_axis == 'D':
                spatial_attention = adjust(spatial_attention.unsqueeze(0)).squeeze(0)
            elif self.Softmax_axis == 'TD':
                temporal_attention = adjust(temporal_attention.unsqueeze(0)).squeeze(0)
                spatial_attention = adjust(spatial_attention.unsqueeze(0)).squeeze(0)

        # Dropout（PGL-SUM 模式）
        if self.Dropout_on and self.Positional_encoding_way == 'PGL_SUM':
            if self.Softmax_axis == 'T':
                temporal_attention = self.dropout(temporal_attention)
            elif self.Softmax_axis == 'D':
                spatial_attention = self.dropout(spatial_attention)
            elif self.Softmax_axis == 'TD':
                temporal_attention = self.dropout(temporal_attention)
                spatial_attention = self.dropout(spatial_attention)

        # ----- 4. Value embedding -----
        if self.key_value_emb is not None and self.key_value_emb.lower() in ['v', 'kv']:
            if self.model_name == 'GoogleNet_Attention':
                x_out = self.value_embedding(x)
            elif self.model_name == 'GoogleNet':
                x_out = x_att
            else:
                raise
        elif self.key_value_emb is None:
            if self.model_name == 'GoogleNet':
                x_out = x_att
            elif self.model_name == 'GoogleNet_Attention':
                x_out = x
            else:
                raise
        else:
            raise

        x_out_s = x_out.squeeze(0) if x_out.dim() == 3 else x_out  # (T, D)
        if self.temporal_encoding is not None:
            x_out_s = self.temporal_encoding(x_out_s)

        # ========== 只保留 GraphHead（+ 时间提示已在 GoogleNet_Att 内部）==========
        if self.graph_head is not None:
            with torch.cuda.amp.autocast(enabled=False):
                importance_logit = self.graph_head(x_out_s.float())
                att_weight = torch.sigmoid(importance_logit)
            att_weight = att_weight / (att_weight.sum() + 1e-6)

        # 不做任何采样，topk_idx 恒为 None
        topk_idx = None
        feat_sel = x_out_s   # 为了兼容旧字段名，仍然返回

        # ----- 5. 利用 softmax 结果对特征加权 -----
        if self.Softmax_axis == 'T':
            x_out = x_out_s * temporal_attention
        elif self.Softmax_axis == 'D':
            x_out = x_out_s * spatial_attention
        elif self.Softmax_axis == 'TD':
            T, D = x_out_s.shape
            adjust_frame = T / D
            adjust_dimension = D / T
            if self.Balance == 'T':
                x_out = x_out_s * temporal_attention * adjust_frame + x_out_s * spatial_attention
            elif self.Balance == 'D':
                x_out = x_out_s * temporal_attention + x_out_s * spatial_attention * adjust_dimension
            elif self.Balance == 'BD':
                if T > D:
                    x_out = x_out_s * temporal_attention + x_out_s * spatial_attention * adjust_dimension
                elif T < D:
                    x_out = x_out_s * temporal_attention * adjust_frame + x_out_s * spatial_attention
                else:
                    x_out = x_out_s * temporal_attention + x_out_s * spatial_attention
            elif self.Balance == 'BU':
                if T > D:
                    x_out = x_out_s * temporal_attention * adjust_frame + x_out_s * spatial_attention
                elif T < D:
                    x_out = x_out_s * temporal_attention + x_out_s * spatial_attention * adjust_dimension
                else:
                    x_out = x_out_s * temporal_attention + x_out_s * spatial_attention
            elif self.Balance is None:
                x_out = x_out_s * temporal_attention + x_out_s * spatial_attention
            else:
                raise
        elif self.Softmax_axis is None:
            x_out = x_out_s * x_att
        else:
            raise

        # Skip connection (CF)
        if self.Skip_connection == 'CF':
            if x_out.shape != x_att.shape:
                x_att = adjust(x_att.unsqueeze(0)).squeeze(0)
            x_out = x_out + x_att
            if self.Layernorm:
                x_out = self.layernorm2(x_out.unsqueeze(0).unsqueeze(0)).squeeze(0).squeeze(0)

        # Skip connection (IF)
        if self.Skip_connection == 'IF':
            x_out = x_out + x
            if self.Layernorm:
                x_out = self.layernorm3(x_out.unsqueeze(0).unsqueeze(0)).squeeze(0).squeeze(0)

        # Combine CLS token (Final)
        if self.CLS_on and self.CLS_mix == 'Final':
            x_out = adjust(x_out.unsqueeze(0)).squeeze(0)

        # ----- 6. 分类头 / 输出得分 -----
        if self.Classifier_on:
            pred = self.linear1(x_out)                 # (T, D)
            pred = self.linear2(pred).squeeze(-1)      # (T,)
        else:
            pred = x_out.mean(dim=1)                   # (T,)

        if self.graph_head is None:
            importance_logit = pred
            att_weight = torch.sigmoid(pred)
            att_weight = att_weight / (att_weight.sum() + 1e-6)
        feat_all = x_out  # (T, D)

        out = {
            "prediction": pred,
            "importance": att_weight,
            "importance_logit": importance_logit,
            "feat_all": feat_all,
            "feat_sel": feat_sel,
            "topk_idx": topk_idx,
        }
        return out
