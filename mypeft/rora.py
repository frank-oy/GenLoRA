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

class GroupSharedRBFFastKAN(nn.Module):

    def __init__(
        self,
        m: int,
        groups: int,
        in_group_dim: int,
        grid_size: int = 15, 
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

        min_range, max_range = grid_range

        grid = torch.linspace(min_range, max_range, grid_size)
        self.register_buffer("grid", grid)

        self.h = (max_range - min_range) / (grid_size - 1)

        self.base_weight = nn.Parameter(torch.empty(m, groups, 1))

        self.rbf_weight = nn.Parameter(torch.empty(m, groups, 1, grid_size))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.base_weight, mean=0.0, std=self.init_scale)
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
        if self.enable_norm:
            mean = x.mean(dim=-1, keepdim=True)
            std = x.std(dim=-1, keepdim=True, unbiased=False) + self.norm_eps
            x_in = (x - mean) / std
        else:
            x_in = x
        base_output = self.base_activation(x_in) * self.base_weight
        x_expanded = x_in.unsqueeze(-1)
        
        grid_broadcast = self.grid.view(1, 1, 1, -1)

        bases = torch.exp(-torch.pow((x_expanded - grid_broadcast) / self.h, 2))
        
        rbf_output = (bases * self.rbf_weight).sum(dim=-1)

        combined = base_output + rbf_output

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


    def forward(self) -> torch.Tensor:
        unique_inputs = self._expanded_latent()
        guided_batched = unique_inputs.view(self.r, self.groups, self.in_group_dim)
        output_batched = self.kan_generator(guided_batched)
        A = output_batched.permute(1, 0, 2).contiguous().view(self.r, self.groups * self.in_group_dim)
        return A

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
