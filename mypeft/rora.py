import torch
import torch.nn as nn
import math
from typing import Any, Dict, List, Optional, Union
from peft.tuners.lora.layer import Linear, check_adapters_to_merge, transpose
import os
from safetensors.torch import load_file
import re
import torch.nn.init as init
from torch import Tensor
class GroupSharedChebyKAN(nn.Module):
    """
    基于切比雪夫多项式 (Chebyshev Polynomials) 的组共享 KAN。
    使用递归公式 T_n(x) = 2x T_{n-1}(x) - T_{n-2}(x) 进行计算。
    
    输入形状: (m, groups, in_group_dim)
    """

    def __init__(
        self,
        m: int,
        groups: int,
        in_group_dim: int,
        degree: int = 20,  # 多项式的阶数，通常 3-5 就足够
        base_activation: nn.Module = nn.SiLU,
        enable_norm: bool = True,
        init_scale: float = 0.02,
    ) -> None:
        super().__init__()
        self.m = m
        self.groups = groups
        self.in_group_dim = in_group_dim
        self.degree = degree
        self.enable_norm = enable_norm
        self.init_scale = init_scale
        self.norm_eps = 1e-8
        self.base_activation = base_activation()

        # ================= 权重定义 =================
        # 1. Base Weight (类似于残差连接或线性部分)
        # 形状: (m, groups, 1) -> 广播到 in_group_dim
        self.base_weight = nn.Parameter(torch.empty(m, groups, 1))
        
        # 2. Polynomial Weight (多项式系数)
        # 形状: (m, groups, 1, degree + 1)
        # 维度 2 为 1，用于组内广播
        self.poly_weight = nn.Parameter(torch.empty(m, groups, 1, degree + 1))
        
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.base_weight, mean=0.0, std=self.init_scale)
        nn.init.normal_(self.poly_weight, mean=0.0, std=self.init_scale)

    def forward(self, x: Tensor) -> Tensor:
        # x: (m, groups, in_group_dim)
        if (
            x.dim() != 3
            or x.size(0) != self.m
            or x.size(1) != self.groups
            or x.size(2) != self.in_group_dim
        ):
            raise ValueError(f"Shape mismatch: {x.shape}")

        # --------------------------------------------------------
        # 1. 预处理 (归一化)
        # --------------------------------------------------------
        if self.enable_norm:
            mean = x.mean(dim=-1, keepdim=True)
            std = x.std(dim=-1, keepdim=True, unbiased=False) + self.norm_eps
            x_in = (x - mean) / std
        else:
            x_in = x

        # --------------------------------------------------------
        # 2. 切比雪夫多项式定义域映射 [-1, 1]
        # --------------------------------------------------------
        # 切比雪夫多项式只在 [-1, 1] 区间内正交且稳定。
        # 使用 tanh 将输入平滑映射到该区间。这是 ChebyKAN 的标准做法。
        x_norm = torch.tanh(x_in)

        # --------------------------------------------------------
        # 3. 递归计算切比雪夫基函数
        # --------------------------------------------------------
        # T_0(x) = 1
        # T_1(x) = x
        # T_n(x) = 2x * T_{n-1}(x) - T_{n-2}(x)
        
        # bases 用于存储 [T_0, T_1, ..., T_degree]
        # 初始形状列表，每个元素形状为 (m, groups, in_group_dim)
        bases = [torch.ones_like(x_norm), x_norm]

        for i in range(2, self.degree + 1):
            # 递归公式: T_n = 2 * x * T_{n-1} - T_{n-2}
            t_n = 2 * x_norm * bases[-1] - bases[-2]
            bases.append(t_n)
        
        # 堆叠基函数
        # bases_tensor: (m, groups, in_group_dim, degree + 1)
        bases_tensor = torch.stack(bases, dim=-1)

        # --------------------------------------------------------
        # 4. 计算输出
        # --------------------------------------------------------
        
        # (A) Base 部分 (SiLU)
        # (m, groups, 1) * (m, groups, in_group_dim)
        base_output = self.base_activation(x_in) * self.base_weight

        # (B) Polynomial 部分
        # bases_tensor: (m, groups, in_group_dim, degree + 1)
        # poly_weight:  (m, groups, 1,            degree + 1)
        # 广播机制自动处理 in_group_dim 维度
        poly_output = (bases_tensor * self.poly_weight).sum(dim=-1)

        combined = base_output + poly_output
        
        # 输出: (groups, m, in_group_dim) 保持原接口一致
        return combined.permute(1, 0, 2)

class GroupSharedRBFFastKAN(nn.Module):
    """
    基于 RBF (径向基函数) 的组共享 KAN 层。
    速度比 B-Spline 版本快 5-10 倍，显存占用更低。
    
    输入形状: (m, groups, in_group_dim)
    """

    def __init__(
        self,
        m: int,
        groups: int,
        in_group_dim: int,
        grid_size: int = 15,  # RBF 只要较少的网格点就能拟合得很好，建议 5-10 即可
        base_activation: nn.Module = nn.SiLU,
        grid_range: List[float] = [-3, 3],
        enable_norm: bool = True,
        init_scale: float = 0.02,
    ) -> None:
        super().__init__()
        self.m = m
        self.groups = groups
        self.in_group_dim = in_group_dim
        self.grid_size = grid_size
        self.enable_norm = enable_norm
        self.init_scale = init_scale
        self.norm_eps = 1e-8
        self.base_activation = base_activation()
        
        # ================= Grid 设定 =================
        # RBF 的中心点 (Centers)
        min_range, max_range = grid_range
        # 这里的 grid 就是高斯函数的中心 mu
        grid = torch.linspace(min_range, max_range, grid_size)
        self.register_buffer("grid", grid)
        
        # 计算高斯函数的宽度 (h)，根据网格间距自动设定
        self.h = (max_range - min_range) / (grid_size - 1)

        # ================= 权重定义 =================
        # Base weight: 线性/SiLU 分支
        self.base_weight = nn.Parameter(torch.empty(m, groups, 1))
        
        # RBF weight: 非线性分支
        # 形状: (m, groups, 1, grid_size)
        # 维度 2 为 1，用于对 in_group_dim 进行广播
        self.rbf_weight = nn.Parameter(torch.empty(m, groups, 1, grid_size))
        
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.base_weight, mean=0.0, std=self.init_scale)
        # RBF 权重初始化通常用较小的正态分布或均匀分布
        nn.init.normal_(self.rbf_weight, mean=0.0, std=self.init_scale)

    def forward(self, x: Tensor) -> Tensor:
        # x: (m, groups, in_group_dim)
        if (
            x.dim() != 3
            or x.size(0) != self.m
            or x.size(1) != self.groups
            or x.size(2) != self.in_group_dim
        ):
            raise ValueError(f"Shape mismatch: {x.shape}")

        # 1. 动态归一化 (Instance Norm)
        if self.enable_norm:
            mean = x.mean(dim=-1, keepdim=True)
            std = x.std(dim=-1, keepdim=True, unbiased=False) + self.norm_eps
            x_in = (x - mean) / std
        else:
            x_in = x

        # 2. Base 分支 (SiLU * Weight)
        # base_weight 广播: (m, groups, 1) -> (m, groups, in_group_dim)
        base_output = self.base_activation(x_in) * self.base_weight

        # 3. RBF 分支 (核心加速部分)
        # -----------------------------------------------------------
        # x_in: (m, groups, in_group_dim)
        # grid: (grid_size)
        
        # 扩展 x_in 以进行广播: (m, groups, in_group_dim, 1)
        x_expanded = x_in.unsqueeze(-1)
        
        # 扩展 grid 以匹配 x: (1, 1, 1, grid_size)
        grid_broadcast = self.grid.view(1, 1, 1, -1)
        
        # 计算高斯基函数: exp( - ((x - mu) / h)^2 )
        # 这一步是纯 Tensor 计算，极度适合 GPU 并行
        bases = torch.exp(-torch.pow((x_expanded - grid_broadcast) / self.h, 2))
        
        # 4. 加权求和
        # bases:      (m, groups, in_group_dim, grid_size)
        # rbf_weight: (m, groups, 1,            grid_size)
        # 广播乘法后在 grid_size 维度求和
        rbf_output = (bases * self.rbf_weight).sum(dim=-1)
        
        # 5. 合并
        combined = base_output + rbf_output
        
        # 输出: (groups, m, in_group_dim) 保持和你原代码一致的输出排列
        return combined.permute(1, 0, 2)

class GroupSharedSplineActivation(nn.Module):
    """
    组共享的可学习样条激活 (Group-Shared Spline Activation)。
    
    输入形状: (m, groups, in_group_dim)
    
    学习逻辑:
    - 学习 m * groups 个独立的非线性函数。
    - 对于特定的第 i 行 (rank) 和第 g 组 (group)：
      该组内的 in_group_dim 个元素共享同一个函数 f_{i,g}(x)。
    """

    def __init__(
        self,
        m: int,
        groups: int,
        in_group_dim: int, # 仅用于形状检查和广播逻辑
        grid_size: int = 20,
        spline_order: int = 3,
        scale_noise: float = 0.02,
        base_activation: nn.Module = nn.SiLU,
        grid_range: List[float] = [-3, 3],
        enable_norm: bool = True,
        init_scale: float = 0.02,
    ) -> None:
        super().__init__()
        self.m = m
        self.groups = groups
        self.in_group_dim = in_group_dim
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.scale_noise = scale_noise
        self.enable_norm = enable_norm
        self.init_scale = init_scale
        self.norm_eps = 1e-8
        self.base_activation = base_activation()
        
        # 网格设定
        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = (
            torch.arange(-spline_order, grid_size + spline_order + 1) * h + grid_range[0]
        )
        self.register_buffer("grid", grid)

        # ================= 改动核心 =================
        # 之前的逻辑 (Row Shared): (m, 1, 1) 
        #   -> 所有组共享同一个函数
        #
        # 现在的逻辑 (Group Shared): (m, groups, 1)
        #   -> 维度 0 (m): 独立
        #   -> 维度 1 (groups): 独立 (每个组有自己的函数)
        #   -> 维度 2 (1): 广播 (组内所有维度共享)
        
        base_shape = (m, groups, 1)
        spline_shape = (m, groups, 1, grid_size + spline_order)
        
        self.base_weight = nn.Parameter(torch.empty(base_shape))
        self.spline_weight = nn.Parameter(torch.empty(spline_shape))
        # ============================================

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.base_weight, mean=0.0, std=self.init_scale)
        nn.init.uniform_(
            self.spline_weight,
            -self.scale_noise,
            self.scale_noise,
        )

    def _b_splines(self, x: Tensor) -> Tensor:
        """
        计算B样条基函数。逻辑不变，支持任意形状。
        """
        x = x.unsqueeze(-1) 
        grid = self.grid.to(x.device)
        bases = ((x >= grid[:-1]) & (x < grid[1:])).float()

        for k in range(1, self.spline_order + 1):
            denom1 = grid[k:-1] - grid[: -k - 1]
            denom2 = grid[k + 1 :] - grid[1 : -k]
            denom1 = torch.where(denom1 == 0, torch.ones_like(denom1), denom1)
            denom2 = torch.where(denom2 == 0, torch.ones_like(denom2), denom2)

            term1 = ((x - grid[: -k - 1]) / denom1) * bases[..., :-1]
            term2 = ((grid[k + 1 :] - x) / denom2) * bases[..., 1:]
            bases = term1 + term2
        return bases

    def forward(self, x: Tensor) -> Tensor:
        # 输入: (m, groups, in_group_dim)
        if (
            x.dim() != 3
            or x.size(0) != self.m
            or x.size(1) != self.groups
            or x.size(2) != self.in_group_dim
        ):
            raise ValueError(
                f"Expected input shape ({self.m}, {self.groups}, {self.in_group_dim}), got {x.shape}."
            )

        # ========================================================
        # 核心修改：动态归一化 (Instance Normalization)
        # ========================================================
        if self.enable_norm:
            mean = x.mean(dim=-1, keepdim=True)
            std = x.std(dim=-1, keepdim=True, unbiased=False) + self.norm_eps
            x_in = (x - mean) / std
        else:
            x_in = x

        # 1. Base 部分
        # x:           (m, groups, in_group_dim)
        # base_weight: (m, groups, 1)
        # 广播机制: weight 的第2维(1) 会自动扩展匹配 x 的第2维(in_group_dim)
        base_output = self.base_activation(x_in) * self.base_weight

        # 2. Spline 部分
        # bases: (m, groups, in_group_dim, num_coeffs)
        bases = self._b_splines(x_in)
        
        # spline_weight: (m, groups, 1, num_coeffs)
        # 广播机制: weight 在维度2 (1) 上扩展，匹配 bases 的维度2 (in_group_dim)
        # 这意味着：同一个组内的不同特征，使用的是同一组样条系数
        spline_output = (bases * self.spline_weight).sum(dim=-1)

        combined = base_output + spline_output
        
        # 输出: (groups, m, in_group_dim)
        return combined.permute(1, 0, 2)

_RORA_DEBUG_CHANNEL: Optional[int] = None


def set_rora_debug_channel(index: Optional[int]) -> None:
    global _RORA_DEBUG_CHANNEL
    _RORA_DEBUG_CHANNEL = index


def get_rora_debug_channel() -> Optional[int]:
    return _RORA_DEBUG_CHANNEL


def clear_rora_debug_channel() -> None:
    set_rora_debug_channel(None)


# =================================================================================
# 步骤 2: 修改 _RoraA_WeightGenerator 以使用批处理
# =================================================================================

class _RoraA_WeightGenerator(nn.Module):
    def __init__(self, in_features: int, r: int, groups: int = 1, base_layer: Optional[nn.Module] = None):
        super().__init__()
        if in_features % groups != 0:
            raise ValueError("in_features must be divisible by groups.")
        self.groups = groups
        self.in_group_dim = in_features // groups
        self.r = r
        self.in_features = in_features

        self.latent_vec = nn.Parameter(torch.empty(in_features))
        init.kaiming_uniform_(self.latent_vec.unsqueeze(0), a=math.sqrt(5))
        self.latent_vec.data = self.latent_vec.data.squeeze(0)
        
        a_init_scale = 1.0 / math.sqrt(self.in_group_dim)
        # m = r functions, each group共享一套函数，归一化稳定输入，init_scale 控制输出幅度
        self.kan_generator = GroupSharedRBFFastKAN(
            m=r,
            groups=self.groups,
            in_group_dim=self.in_group_dim,
            grid_range=[-3, 3],
            enable_norm=True,
            init_scale=a_init_scale,
        )

        if base_layer is None:
            raise ValueError("base_layer must be provided to initialize weight generator.")

    def _expanded_latent(self) -> torch.Tensor:
        return self.latent_vec.unsqueeze(0).expand(self.r, -1)

    def get_anchor_vectors(self) -> torch.Tensor:
        return self._expanded_latent().detach()

    def forward(self) -> torch.Tensor:
        unique_inputs = self._expanded_latent()
        guided_batched = unique_inputs.view(self.r, self.groups, self.in_group_dim)
        output_batched = self.kan_generator(guided_batched)
        A = output_batched.permute(1, 0, 2).contiguous().view(self.r, self.groups * self.in_group_dim)
        return A


# =================================================================================
# 步骤 3: 修改 _RoraB_WeightGenerator 以使用批处理
# =================================================================================

class _RoraB_WeightGenerator(nn.Module):
    def __init__(self, out_features: int, r: int, groups: int = 1, base_layer: Optional[nn.Module] = None):
        super().__init__()
        if out_features % groups != 0:
            raise ValueError("out_features must be divisible by groups.")
        self.groups = groups
        self.out_group_dim = out_features // groups
        self.r = r
        self.out_features = out_features

        self.latent_vec = nn.Parameter(torch.zeros(out_features))
        
        self.kan_generator = GroupSharedRBFFastKAN(
            m=r,
            groups=self.groups,
            in_group_dim=self.out_group_dim,
            grid_range=[-3, 3],
            enable_norm=True,
            init_scale=0.0,
        )

        if base_layer is None:
            raise ValueError("base_layer must be provided to initialize weight generator.")

    def _expanded_latent(self) -> torch.Tensor:
        return self.latent_vec.unsqueeze(0).expand(self.r, -1)

    def forward(self) -> torch.Tensor:
        unique_inputs = self._expanded_latent()
        guided_batched = unique_inputs.view(self.r, self.groups, self.out_group_dim)
        output_batched = self.kan_generator(guided_batched)
        B = output_batched.permute(0, 2, 1).contiguous().view(self.groups * self.out_group_dim, self.r)
        return B

class RoraLinear(Linear):
    def __init__(self, rora_groups: int = 1, **kwargs) -> None:
        self.rora_groups = max(1, int(rora_groups))
        super().__init__(**kwargs)
        adapter_name = kwargs["adapter_name"]
        self.lora_A = nn.ModuleDict({})
        self.lora_B = nn.ModuleDict({})
        self.roralora_init(adapter_name)
    def roralora_init(self, adapter_name: str):
        if not hasattr(self, "adapter_layer_names"):
            self.adapter_layer_names = ()
        if "lora_A" not in self.adapter_layer_names:
            self.adapter_layer_names = self.adapter_layer_names + ("lora_A",)
        if "lora_B" not in self.adapter_layer_names:
            self.adapter_layer_names = self.adapter_layer_names + ("lora_B",)
        group_count = self.rora_groups
        lora_A_generator = _RoraA_WeightGenerator(
            in_features=self.in_features,
            r=self.r[adapter_name],
            groups=group_count,
            base_layer=self.base_layer,
        ).to(self.base_layer.weight.device)
        lora_B_generator = _RoraB_WeightGenerator(
            out_features=self.out_features,
            r=self.r[adapter_name],
            groups=group_count,
            base_layer=self.base_layer,
        ).to(self.base_layer.weight.device)
        self.lora_A[adapter_name] = lora_A_generator
        self.lora_B[adapter_name] = lora_B_generator
        anchor_name = f"lora_A_anchors_{adapter_name}"
        if not hasattr(self, anchor_name):
            anchors = lora_A_generator.get_anchor_vectors().clone().contiguous()
            self.register_buffer(anchor_name, anchors)

    def get_delta_weight(self, adapter: str) -> torch.Tensor:
        if adapter not in self.lora_A or adapter not in self.lora_B:
            raise ValueError(f"Adapter '{adapter}' 未初始化，无法计算 delta 权重。")
        if self.use_dora[adapter]:
            raise NotImplementedError("RoraLinear 暂不支持 DoRA merge。")

        lora_A_matrix = self.lora_A[adapter]()
        lora_B_matrix = self.lora_B[adapter]()
        delta_weight = lora_B_matrix @ lora_A_matrix
        delta_weight = transpose(delta_weight, self.fan_in_fan_out)
        delta_weight = delta_weight * self.scaling[adapter]
        return delta_weight.to(self.base_layer.weight.dtype)

    def merge(self, safe_merge: bool = False, adapter_names: Optional[List[str]] = None) -> None:
        adapter_names = check_adapters_to_merge(self, adapter_names)
        if not adapter_names:
            return

        for active_adapter in adapter_names:
            if active_adapter not in self.lora_A:
                continue
            delta_weight = self.get_delta_weight(active_adapter)
            base_layer = self.get_base_layer()
            if safe_merge:
                new_weight = base_layer.weight.data.clone() + delta_weight
                if not torch.isfinite(new_weight).all():
                    raise ValueError(f"合并适配器 {active_adapter} 产生 NaN。")
                base_layer.weight.data = new_weight
            else:
                base_layer.weight.data.add_(delta_weight)
            self.merged_adapters.append(active_adapter)

    def unmerge(self) -> None:
        if not self.merged:
            return
        while self.merged_adapters:
            active_adapter = self.merged_adapters.pop()
            if active_adapter not in self.lora_A:
                continue
            delta_weight = self.get_delta_weight(active_adapter)
            self.get_base_layer().weight.data.sub_(delta_weight)

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        self._check_forward_args(x, *args, **kwargs)
        adapter_names = kwargs.pop("adapter_names", None)

        if self.disable_adapters:
            if self.merged:
                self.unmerge()
            result = self.base_layer(x, *args, **kwargs)
            return result
        elif adapter_names is not None:
            result = self._mixed_batch_forward(x, *args, adapter_names=adapter_names, **kwargs)
            return result
        elif self.merged:
            result = self.base_layer(x, *args, **kwargs)
            return result
        else:
            result = self.base_layer(x, *args, **kwargs)
            torch_result_dtype = result.dtype

            for active_adapter in self.active_adapters:
                if active_adapter not in self.lora_A:
                    continue
                lora_A_generator = self.lora_A[active_adapter]
                lora_B_generator = self.lora_B[active_adapter]
                lora_A_matrix = lora_A_generator() # (r,in_dim)
                lora_B_matrix = lora_B_generator() # (out_dim,r)
                dropout = self.lora_dropout[active_adapter]
                scaling = self.scaling[active_adapter]
                x_in = x.to(self.base_layer.weight.dtype)
                dropout_x = dropout(x_in)
                # (batch, in_features) @ (in_features, r) -> (batch, r)
                lora_A_output = dropout_x @ lora_A_matrix.T.to(dropout_x.dtype)
                debug_channel = get_rora_debug_channel()
                if debug_channel is not None:
                    if debug_channel < 0 or debug_channel >= lora_A_output.shape[-1]:
                        raise ValueError(f"Invalid Rora debug channel index: {debug_channel}")
                    channel_mask = torch.zeros_like(lora_A_output)
                    channel_mask[:, debug_channel] = 1
                    lora_A_output = lora_A_output * channel_mask
                    b_mask = torch.zeros(
                        lora_B_matrix.shape[1],
                        device=lora_B_matrix.device,
                        dtype=lora_B_matrix.dtype,
                    )
                    b_mask[debug_channel] = 1
                    lora_B_matrix = lora_B_matrix * b_mask
                # (batch, r) @ (r, out_features) -> (batch, out_features)
                lora_output = lora_A_output @ lora_B_matrix.T.to(lora_A_output.dtype)
                lora_output = lora_output * scaling
                result = result + lora_output
        return result.to(torch_result_dtype)

    def compute_decorr_loss(self) -> Optional[torch.Tensor]:
        """
        Uses cosine similarity to penalize correlations between different rows of A.
        """
        losses = []
        eps = 1e-12
        for active_adapter in self.active_adapters:
            if active_adapter not in self.lora_A:
                continue
            lora_A_generator = self.lora_A[active_adapter]
            lora_B_generator = self.lora_B[active_adapter]

            # A 矩阵行间去相关
            lora_A_matrix = lora_A_generator()
            if lora_A_matrix.size(0) >= 2:
                norms = torch.norm(lora_A_matrix, dim=1, keepdim=True).clamp_min(eps)
                normalized = lora_A_matrix / norms
                cos_matrix = torch.matmul(normalized, normalized.transpose(0, 1))
                eye = torch.eye(
                    cos_matrix.size(0),
                    device=cos_matrix.device,
                    dtype=cos_matrix.dtype,
                )
                off_diag = cos_matrix * (1 - eye)
                losses.append(torch.mean(off_diag.pow(2)))
            
            # B 矩阵按秩分块（转置后每行对应 rank 分量）去相关
            lora_B_matrix = lora_B_generator()  # (out_dim, r)
            b_rows = lora_B_matrix.transpose(0, 1)  # (r, out_dim)
            if b_rows.size(0) >= 2:
                norms_b = torch.norm(b_rows, dim=1, keepdim=True).clamp_min(eps)
                normalized_b = b_rows / norms_b
                cos_matrix_b = torch.matmul(normalized_b, normalized_b.transpose(0, 1))
                eye_b = torch.eye(
                    cos_matrix_b.size(0),
                    device=cos_matrix_b.device,
                    dtype=cos_matrix_b.dtype,
                )
                off_diag_b = cos_matrix_b * (1 - eye_b)
                losses.append(torch.mean(off_diag_b.pow(2)))
        if not losses:
            return None
        return torch.stack(losses).mean()

    def compute_focal_decorr_loss(self, gamma: float = 2.0) -> Optional[torch.Tensor]:
        """
        Focal Cosine Loss: 对高相似度行对施加强烈惩罚，聚焦坍塌风险。
        """
        losses = []
        eps = 1e-12
        for active_adapter in self.active_adapters:
            if active_adapter not in self.lora_A:
                continue
            lora_A_matrix = self.lora_A[active_adapter]()
            r = lora_A_matrix.size(0)
            if r < 2:
                continue
            norms = torch.norm(lora_A_matrix, dim=1, keepdim=True).clamp_min(eps)
            normalized = lora_A_matrix / norms
            cos_matrix = torch.matmul(normalized, normalized.transpose(0, 1))
            eye = torch.eye(r, device=cos_matrix.device, dtype=torch.bool)
            off_diag_cos = cos_matrix[~eye]
            squared = off_diag_cos.pow(2)
            focal_loss = torch.mean(squared.pow(gamma))
            losses.append(focal_loss)
        if not losses:
            return None
        return torch.stack(losses).mean()

    def compute_anchor_loss(self) -> Optional[torch.Tensor]:
        """
        Principal Component Anchoring: 强制每行对齐唯一的 SVD 锚点。
        """
        losses = []
        eps = 1e-12
        for active_adapter in self.active_adapters:
            anchor_name = f"lora_A_anchors_{active_adapter}"
            if active_adapter not in self.lora_A or not hasattr(self, anchor_name):
                continue
            lora_A_matrix = self.lora_A[active_adapter]()
            anchors = getattr(self, anchor_name)
            rows_to_use = min(lora_A_matrix.size(0), anchors.size(0))
            if rows_to_use < 2:
                continue
            a_rows = lora_A_matrix[:rows_to_use]
            anchor_rows = anchors[:rows_to_use]
            a_norm = a_rows / torch.norm(a_rows, dim=1, keepdim=True).clamp_min(eps)
            similarity = torch.matmul(a_norm, anchor_rows.T)
            '''
            identity = torch.eye(rows_to_use, device=similarity.device, dtype=similarity.dtype)
            losses.append(torch.mean((similarity - identity).pow(2)))
            '''
                    # --- 核心修改在此 ---
        
            # 1. 提取 similarity 矩阵的对角线元素
            #    similarity[i, i] 表示 a_norm[i] 和 anchor[i] 的对齐程度
            diag_similarity = torch.diag(similarity)
            
            # 2. 创建我们的目标向量
            #    我们的目标是让所有对角线元素都为 1
            target_diagonal = torch.ones(rows_to_use, device=similarity.device, dtype=similarity.dtype)
            
            # 3. 计算对角线元素与目标(全1向量)之间的均方误差
            #    这等价于 torch.mean((diag_similarity - 1.0).pow(2))
            loss = torch.mean((diag_similarity - target_diagonal).pow(2))

            losses.append(loss)
        if not losses:
            return None
        return torch.stack(losses).mean()

def replace_rora_linear(
        model,
        adapter_name="default",
        init_lora_weights=True,
        groups: int = 1,
        ):
    """
    Args:
        init_lora_weights: the same as the input of LoraConfig, default: True.
    """
    for name, module in model.named_modules():
        if isinstance(module, Linear):
            # print(name)
            if adapter_name not in module._active_adapter:
                raise ValueError(f"PeftModel does not have '{adapter_name}' adapter.")

            r = module.r[adapter_name]
            lora_alpha = module.lora_alpha[adapter_name]
            lora_dropout = (
                module.lora_dropout[adapter_name].p
                if isinstance(module.lora_dropout[adapter_name], nn.Dropout)
                else 0
            )
            use_rslora = (module.scaling[adapter_name] == (lora_alpha / math.sqrt(r)))

            local_groups = max(1, int(groups))
            base_in = getattr(module.base_layer, "in_features", None)
            base_out = getattr(module.base_layer, "out_features", None)
            if base_in is not None and base_in % local_groups != 0:
                print(f"[Rora] Falling back to groups=1 for {name} due to in_features={base_in}.")
                local_groups = 1
            if base_out is not None and base_out % local_groups != 0:
                print(f"[Rora] Falling back to groups=1 for {name} due to out_features={base_out}.")
                local_groups = 1

            kwargs = {
                "base_layer": module.base_layer,
                "adapter_name": adapter_name,
                "r": r,
                "lora_alpha": lora_alpha,
                "lora_dropout": lora_dropout,
                "fan_in_fan_out": module.fan_in_fan_out,
                "is_target_conv_1d_layer": module.is_target_conv_1d_layer,
                "init_lora_weights": init_lora_weights,
                "use_rslora": use_rslora,
                "use_dora": module.use_dora[adapter_name],
                "lora_bias": module.lora_bias[adapter_name],
                "kwargs": module.kwargs,
            }
            roraLinear = RoraLinear(rora_groups=local_groups, **kwargs)
            parent = model
            submodules = name.split(".")
            for submodule in submodules[:-1]:
                parent = getattr(parent, submodule)
            setattr(parent, submodules[-1], roraLinear)


def collect_rora_latent_parameters(model):
    latents = []
    for module in model.modules():
        if isinstance(module, (_RoraA_WeightGenerator, _RoraB_WeightGenerator)):
            latents.append(module.latent_vec)
    return latents

def load_rora_model(model, path, adapter_name="default"):
    state_dict = load_file(os.path.join(path, "adapter_model.safetensors"))
    new_state_dict = {}
    for key, value in state_dict.items():
        new_key = re.sub(r"lora(.+?)\.", r"lora\1."+adapter_name+".", key)
        new_state_dict[new_key] = value
    model.load_state_dict(new_state_dict, strict=False)
