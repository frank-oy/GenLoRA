import os
import json
#os.environ['CUDA_VISIBLE_DEVICES'] = '3'
os.environ['WANDB_MODE'] = 'disabled'
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HUGGING_FACE_HUB_TOKEN'] = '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'
'''
CACHE_DIR = "/tmp/huggingface_cache"
os.environ['HF_HOME'] = CACHE_DIR
os.environ['HUGGINGFACE_HUB_CACHE'] = CACHE_DIR
os.environ['TRANSFORMERS_CACHE'] = CACHE_DIR
'''
# 这两行解决RTX 4000系列的问题
os.environ['NCCL_P2P_DISABLE'] = '1'
os.environ['NCCL_IB_DISABLE'] = '1'
os.environ.setdefault("MPLBACKEND", "Agg")
import yaml
import torch
import torch.nn as nn
import socket
import transformers
import math
from typing import Any, Dict, Optional, Tuple
from datetime import datetime
from torch.utils.data import DataLoader
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import Linear as PeftLoraLinear
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.trainer_pt_utils import get_parameter_names
from utils.logger import get_log
from utils.dev_parse import load_config, print_dict_paths
from utils.finetune_utils import get_data
from utils.evaluate_utils import  MATH_DATASETS, COMMONSENSE_DATASETS, evaluate_dataset
from utils.train_utils import set_global_seed, convert_target_modules, get_trainable_params_numbers, print_delta_time, convert_lora_params_dtype
from mypeft.krona import replace_krona_linear
from mypeft.melora import replace_melora_linear
from mypeft.hira import replace_hira_linear
from mypeft.rora import (
    replace_rora_linear,
    set_rora_debug_channel,
    clear_rora_debug_channel,
    collect_rora_latent_parameters,
    RoraLinear,
)
def grab_gpu(log, local_rank: int = 0) -> None:
    """
    尝试抢占GPU显存，防止后续训练时因其他程序占用而失败

    先尝试抢占44G，失败则尝试20G，抢占后立即释放（不清空缓存）

    Args:
        log: 日志记录器
        local_rank: 本地进程序号，只在 rank 0 执行抢占
    """
    if local_rank != 0:
        return

    try:
        # 尝试抢占 44GB
        try:
            log.info("尝试抢占 44GB GPU 显存...")
            # 计算需要的 tensor 大小：44GB / 4 bytes per float32
            gb_to_bytes = 44 * 1024 * 1024 * 1024  
            num_elements = gb_to_bytes // 4  # float32 占 4 bytes
            dummy_tensor = torch.empty((num_elements,), dtype=torch.float32, device='cuda')
            log.info(f"成功抢占 44GB 显存 (tensor size: {num_elements:,} elements)")
            del dummy_tensor
            log.info("已释放抢占的显存对象")
            return
        except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
            log.warning(f"抢占 44GB 失败: {str(e)[:100]}")

            # 尝试抢占 20GB
            try:
                log.info("尝试抢占 20GB GPU 显存...")
                # 计算需要的 tensor 大小：20GB / 4 bytes per float32
                gb_to_bytes = 20 * 1024 * 1024 * 1024  # 20GB in bytes
                num_elements = gb_to_bytes // 4  # float32 占 4 bytes
                dummy_tensor = torch.empty((num_elements,), dtype=torch.float32, device='cuda')
                log.info(f"成功抢占 20GB 显存 (tensor size: {num_elements:,} elements)")
                del dummy_tensor
                log.info("已释放抢占的显存对象")
                return
            except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
                log.warning(f"抢占 20GB 失败: {str(e)[:100]}")
                log.warning("显存抢占失败，将继续执行训练流程")
    except Exception as e:
        log.error(f"显存抢占过程出现意外错误: {e}")
        log.warning("将继续执行训练流程")

def _cfg_value(cfg, key, default=None):
    if cfg is None:
        return default
    if hasattr(cfg, key):
        return getattr(cfg, key)
    getter = getattr(cfg, "get", None)
    if callable(getter):
        return cfg.get(key, default)
    return default


def _flatten_latent_grads(latent_params):
    grads = []
    for param in latent_params:
        if param.grad is None:
            grads.append(torch.zeros(param.numel(), dtype=torch.float32))
        else:
            grads.append(param.grad.detach().float().cpu().view(-1))
    if not grads:
        return torch.zeros(0, dtype=torch.float32)
    return torch.cat(grads, dim=0)


def _strip_text_fields(sample):
    if not isinstance(sample, dict):
        return sample
    cleaned = {}
    for key, value in sample.items():
        if isinstance(value, str):
            continue
        if isinstance(value, (list, tuple)) and value and isinstance(value[0], str):
            continue
        cleaned[key] = value
    return cleaned


def _analyze_grad_cosines(grad_vectors, threshold, eps=1e-12):
    if len(grad_vectors) < 2:
        return float("nan"), [], []
    min_cos = 1.0
    negative_pairs = []
    valid_pairs = 0
    cos_samples = []
    for i in range(len(grad_vectors)):
        for j in range(i + 1, len(grad_vectors)):
            g1, g2 = grad_vectors[i], grad_vectors[j]
            norm_product = g1.norm().item() * g2.norm().item()
            if norm_product < eps:
                continue
            cos_val = torch.dot(g1, g2).item() / norm_product
            valid_pairs += 1
            min_cos = min(min_cos, cos_val)
            cos_samples.append(cos_val)
            if cos_val < threshold:
                negative_pairs.append((i, j, cos_val))
    if valid_pairs == 0:
        return float("nan"), [], []
    return min_cos, negative_pairs, cos_samples


def _plot_cosine_distribution(cos_values, save_path, bins=60):
    if not cos_values:
        return False
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return False
    cos_tensor = torch.tensor(cos_values, dtype=torch.float32)
    plt.figure(figsize=(8, 4.5))
    plt.hist(
        cos_tensor.cpu().numpy(),
        bins=bins,
        density=True,
        alpha=0.85,
        color="#1f77b4",
        edgecolor="black",
    )
    plt.xlabel("Cosine Similarity")
    plt.ylabel("Density")
    plt.title("Distribution of Rora Latent Gradient Cosines")
    plt.grid(alpha=0.2, linestyle="--")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    return True


def _export_grad_conflict_results(cos_values, trainer, logger, grad_cfg, threshold):
    output_dir = _cfg_value(
        grad_cfg,
        "output_dir",
        os.path.join(trainer.args.output_dir, "diagnostics"),
    )
    os.makedirs(output_dir, exist_ok=True)
    prefix = _cfg_value(grad_cfg, "artifact_prefix", "rora_grad_conflict")
    tensor = torch.tensor(cos_values, dtype=torch.float32)
    data_path = os.path.join(output_dir, f"{prefix}_cosines.pt")
    torch.save(tensor, data_path)
    stats = {
        "total_pairs": int(tensor.numel()),
        "negative_pairs": int((tensor < threshold).sum().item()),
        "conflict_ratio": float(((tensor < threshold).sum().float() / max(tensor.numel(), 1)).item()),
        "mean": float(tensor.mean().item()) if tensor.numel() > 0 else float("nan"),
        "std": float(tensor.std(unbiased=False).item()) if tensor.numel() > 0 else float("nan"),
        "min": float(tensor.min().item()) if tensor.numel() > 0 else float("nan"),
        "max": float(tensor.max().item()) if tensor.numel() > 0 else float("nan"),
        "threshold": float(threshold),
    }
    stats_path = os.path.join(output_dir, f"{prefix}_stats.json")
    plot_path = os.path.join(output_dir, f"{prefix}_hist.png")
    plotted = _plot_cosine_distribution(
        cos_values,
        plot_path,
        bins=_cfg_value(grad_cfg, "plot_bins", 60),
    )
    stats["histogram_path"] = plot_path if plotted else None
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    logger.info(f"[GradConflict] Saved cosine samples to {data_path}")
    logger.info(f"[GradConflict] Saved stats to {stats_path}")
    if not plotted:
        logger.warning("[GradConflict] Matplotlib not available; histogram skipped.")


def run_rora_grad_conflict_check(trainer, train_dataset, grad_cfg, logger, lora_rank):
    batch_size = _cfg_value(grad_cfg, "batch_size", trainer.args.per_device_train_batch_size)
    num_batches = _cfg_value(grad_cfg, "num_batches", 1)
    cosine_threshold = _cfg_value(grad_cfg, "cosine_threshold", 0.0)
    eps = _cfg_value(grad_cfg, "eps", 1e-12)
    latent_params = collect_rora_latent_parameters(trainer.model)
    if len(latent_params) == 0:
        logger.warning("Rora grad conflict check skipped: no latent parameters found.")
        return
    if train_dataset is None:
        logger.warning("Rora grad conflict check skipped: train dataset is None.")
        return
    logger.info(
        f"Running Rora grad conflict check with batch_size={batch_size}, batches={num_batches}, "
        f"rank={lora_rank}"
    )
    prev_mode = trainer.model.training
    trainer.model.train()
    diag_dataset = train_dataset
    if getattr(trainer.args, "remove_unused_columns", False) and hasattr(trainer, "_remove_unused_columns"):
        try:
            diag_dataset = trainer._remove_unused_columns(train_dataset, description="rora grad conflict")
        except Exception as exc:
            logger.warning(f"[GradConflict] Failed to remove unused columns: {exc}")
            diag_dataset = train_dataset
    base_collate_fn = trainer.data_collator
    def diag_collate(batch):
        return base_collate_fn([_strip_text_fields(sample) for sample in batch])
    data_loader = DataLoader(
        diag_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=diag_collate,
    )
    data_iter = iter(data_loader)
    all_cos_samples = []
    for batch_idx in range(num_batches):
        try:
            batch = next(data_iter)
        except StopIteration:
            if batch_idx == 0:
                logger.warning("Rora grad conflict check skipped: not enough data.")
            break
        inputs = trainer._prepare_inputs(batch)
        channel_grads = []
        for channel in range(lora_rank):
            set_rora_debug_channel(channel)
            trainer.model.zero_grad()
            outputs = trainer.model(**inputs)
            loss = outputs.loss
            loss.backward()
            channel_grads.append(_flatten_latent_grads(latent_params))
        clear_rora_debug_channel()
        trainer.model.zero_grad()
        min_cos, negative_pairs, cos_samples = _analyze_grad_cosines(channel_grads, cosine_threshold, eps)
        all_cos_samples.extend(cos_samples)
        if math.isnan(min_cos):
            logger.warning(f"[GradConflict][batch={batch_idx}] insufficient gradient signal.")
        else:
            conflict_ratio = None
            if cos_samples:
                conflict_ratio = sum(1 for value in cos_samples if value < cosine_threshold) / len(cos_samples)
            message = f"[GradConflict][batch={batch_idx}] min_cos={min_cos:.4f}, negative_pairs={len(negative_pairs)}"
            if conflict_ratio is not None:
                message += f", conflict_ratio={conflict_ratio:.2%}"
            logger.info(message)
            for i, j, value in negative_pairs:
                logger.info(f"[GradConflict] pair=({i},{j}) cosine={value:.4f}")
    trainer.model.train(prev_mode)
    clear_rora_debug_channel()
    if all_cos_samples:
        _export_grad_conflict_results(all_cos_samples, trainer, logger, grad_cfg, cosine_threshold)
    else:
        logger.warning("[GradConflict] No cosine samples collected; skipping artifact export.")


def _gram_off_diag_stats(gram_tensor: torch.Tensor) -> Dict[str, Any]:
    gram = gram_tensor.detach().float()
    size = gram.shape[0]
    stats = {
        "size": int(size),
        "trace": float(torch.trace(gram).item()) if size > 0 else float("nan"),
    }
    if size == 0:
        stats.update(
            {
                "mean_diag": float("nan"),
                "std_diag": float("nan"),
                "mean_abs_off_diag": float("nan"),
                "max_abs_off_diag": float("nan"),
                "l2_off_diag": float("nan"),
                "num_off_diag": 0,
            }
        )
        return stats
    diag = torch.diagonal(gram)
    stats["mean_diag"] = float(diag.mean().item())
    stats["std_diag"] = float(diag.std(unbiased=False).item()) if size > 1 else float("nan")
    if size <= 1:
        stats.update(
            {
                "mean_abs_off_diag": float("nan"),
                "max_abs_off_diag": float("nan"),
                "l2_off_diag": float("nan"),
                "num_off_diag": 0,
            }
        )
        return stats
    mask = ~torch.eye(size, dtype=torch.bool, device=gram.device)
    off_diag = gram.masked_select(mask)
    abs_off = off_diag.abs()
    stats.update(
        {
            "mean_abs_off_diag": float(abs_off.mean().item()),
            "max_abs_off_diag": float(abs_off.max().item()),
            "l2_off_diag": float(torch.norm(off_diag, p=2).item()),
            "num_off_diag": int(off_diag.numel()),
        }
    )
    return stats


def _cosine_gram_matrix(vectors: torch.Tensor, eps: float = 1e-12) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes cosine-similarity Gram matrix (direction only) alongside raw Gram for reference.
    """
    if vectors.ndim != 2:
        raise ValueError("Expected a 2D tensor of shape (num_vectors, dim).")
    raw_gram = torch.matmul(vectors, vectors.transpose(0, 1))
    diag = torch.diagonal(raw_gram)
    norms = torch.sqrt(torch.clamp(diag, min=eps))
    denom = norms.unsqueeze(1) * norms.unsqueeze(0)
    cosine = torch.zeros_like(raw_gram)
    valid_mask = denom > eps
    cosine[valid_mask] = raw_gram[valid_mask] / denom[valid_mask]
    if vectors.shape[0] > 0:
        cosine.fill_diagonal_(1.0)
    zero_mask = diag <= eps
    if zero_mask.any():
        cosine[zero_mask, :] = 0.0
        cosine[:, zero_mask] = 0.0
    return cosine, raw_gram


def _format_stat(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    return f"{value:.3e}"


def _save_matrix_heatmap(
    tensor: torch.Tensor,
    save_path: str,
    title: str,
    plt_module,
    cmap: str = "magma",
) -> bool:
    if plt_module is None:
        return False
    matrix = tensor.detach().cpu().numpy()
    fig, ax = plt_module.subplots(figsize=(4.0, 4.0))
    im = ax.imshow(matrix, cmap=cmap)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt_module.close(fig)
    return True


def _get_lora_matrices_for_ortho(module, adapter_name: str) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    if isinstance(module, RoraLinear):
        if adapter_name not in module.lora_A or adapter_name not in module.lora_B:
            return None, None
        lora_A_gen = module.lora_A[adapter_name]
        lora_B_gen = module.lora_B[adapter_name]
        A = lora_A_gen().detach().float()
        B = lora_B_gen().detach().float()
        return A, B
    if isinstance(module, PeftLoraLinear):
        if adapter_name not in module.lora_A or adapter_name not in module.lora_B:
            return None, None
        lora_A_layer = module.lora_A[adapter_name]
        lora_B_layer = module.lora_B[adapter_name]
        if not hasattr(lora_A_layer, "weight") or not hasattr(lora_B_layer, "weight"):
            return None, None
        A = lora_A_layer.weight.detach().float()
        B = lora_B_layer.weight.detach().float()
        return A, B
    return None, None


def run_rora_orthogonality_analysis(trainer, ortho_cfg, logger):
    model = trainer.model
    default_dir = os.path.join(trainer.args.output_dir, "diagnostics")
    output_dir = _cfg_value(ortho_cfg, "output_dir", default_dir)
    os.makedirs(output_dir, exist_ok=True)
    prefix = _cfg_value(ortho_cfg, "artifact_prefix", "rora_orthogonality")
    heatmap_dir = os.path.join(output_dir, f"{prefix}_heatmaps")
    tensor_dir = os.path.join(output_dir, f"{prefix}_grams")
    os.makedirs(heatmap_dir, exist_ok=True)
    os.makedirs(tensor_dir, exist_ok=True)
    cmap = _cfg_value(ortho_cfg, "heatmap_cmap", "magma")
    max_modules = _cfg_value(ortho_cfg, "max_modules", None)
    processed = 0
    try:
        import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel
    except Exception as exc:
        plt = None
        logger.warning(f"[Ortho] Matplotlib unavailable; heatmaps disabled ({exc}).")
    records = []
    with torch.no_grad():
        stop = False
        for module_name, module in model.named_modules():
            if not isinstance(module, (RoraLinear, PeftLoraLinear)):
                continue
            for adapter_name in module.lora_A.keys():
                entry = f"{module_name or 'root'}.{adapter_name}"
                safe_entry = entry.replace(".", "_").replace("/", "_")
                A, B = _get_lora_matrices_for_ortho(module, adapter_name)
                if A is None or B is None:
                    continue
                a_matrix_path = os.path.join(tensor_dir, f"{prefix}_{safe_entry}_A_matrix.pt")
                torch.save(A.cpu(), a_matrix_path)
                cos_A, raw_gram_A = _cosine_gram_matrix(A)
                a_cosine_path = os.path.join(tensor_dir, f"{prefix}_{safe_entry}_A_cosine.pt")
                torch.save(cos_A.cpu(), a_cosine_path)
                a_raw_path = os.path.join(tensor_dir, f"{prefix}_{safe_entry}_A_raw.pt")
                torch.save(raw_gram_A.cpu(), a_raw_path)
                A_stats = _gram_off_diag_stats(cos_A)
                a_heatmap_path = os.path.join(heatmap_dir, f"{prefix}_{safe_entry}_A.png")
                a_heatmap_saved = _save_matrix_heatmap(
                    cos_A, a_heatmap_path, f"A Cosine Gram - {entry}", plt, cmap
                )
                b_matrix_path = os.path.join(tensor_dir, f"{prefix}_{safe_entry}_B_matrix.pt")
                torch.save(B.cpu(), b_matrix_path)
                B_vectors = B.transpose(0, 1)  # shape: (r, out_features)
                cos_B, raw_gram_B = _cosine_gram_matrix(B_vectors)
                b_cosine_path = os.path.join(tensor_dir, f"{prefix}_{safe_entry}_B_cosine.pt")
                torch.save(cos_B.cpu(), b_cosine_path)
                b_raw_path = os.path.join(tensor_dir, f"{prefix}_{safe_entry}_B_raw.pt")
                torch.save(raw_gram_B.cpu(), b_raw_path)
                B_stats = _gram_off_diag_stats(cos_B)
                b_heatmap_path = os.path.join(heatmap_dir, f"{prefix}_{safe_entry}_B.png")
                b_heatmap_saved = _save_matrix_heatmap(
                    cos_B, b_heatmap_path, f"B Cosine Gram - {entry}", plt, cmap
                )
                logger.info(
                    "[Ortho] %s | A mean|off|=%s, B mean|off|=%s",
                    entry,
                    _format_stat(A_stats.get("mean_abs_off_diag")),
                    _format_stat(B_stats.get("mean_abs_off_diag")),
                )
                records.append(
                    {
                        "module": module_name,
                        "adapter": adapter_name,
                        "entry": entry,
                        "A": {
                            "stats": A_stats,
                            "heatmap_path": a_heatmap_path if a_heatmap_saved else None,
                            "cosine_path": a_cosine_path,
                            "raw_path": a_raw_path,
                            "matrix_path": a_matrix_path,
                        },
                        "B": {
                            "stats": B_stats,
                            "heatmap_path": b_heatmap_path if b_heatmap_saved else None,
                            "cosine_path": b_cosine_path,
                            "raw_path": b_raw_path,
                            "matrix_path": b_matrix_path,
                        },
                    }
                )
                processed += 1
                if max_modules is not None and processed >= max_modules:
                    stop = True
                    break
            if stop:
                break
    if processed == 0:
        logger.warning("[Ortho] No RoraLinear modules were analyzed.")
        return
    stats_path = os.path.join(output_dir, f"{prefix}_stats.json")
    with open(stats_path, "w") as file:
        json.dump(records, file, indent=2)
    logger.info("[Ortho] Saved orthogonality stats to %s", stats_path)

def grab_gpu(log) -> None:
    """
    尝试抢占GPU显存，防止后续训练时因其他程序占用而失败

    先尝试抢占44G，失败则尝试20G，抢占后立即释放（不清空缓存）

    Args:
        log: 日志记录器
    """
    # 移除了 local_rank 判断，现在只要调用该函数就会执行抢占
    try:
        # 尝试抢占 44GB
        try:
            log.info("尝试抢占 44GB GPU 显存...")
            # 计算需要的 tensor 大小：44GB / 4 bytes per float32
            gb_to_bytes = 44 * 1024 * 1024 * 1024  
            num_elements = gb_to_bytes // 4  # float32 占 4 bytes
            dummy_tensor = torch.empty((num_elements,), dtype=torch.float32, device='cuda')
            log.info(f"成功抢占 44GB 显存 (tensor size: {num_elements:,} elements)")
            del dummy_tensor
            log.info("已释放抢占的显存对象")
            return
        except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
            log.warning(f"抢占 44GB 失败: {str(e)[:100]}")

            # 尝试抢占 20GB
            try:
                log.info("尝试抢占 20GB GPU 显存...")
                # 计算需要的 tensor 大小：20GB / 4 bytes per float32
                gb_to_bytes = 20 * 1024 * 1024 * 1024  # 20GB in bytes
                num_elements = gb_to_bytes // 4  # float32 占 4 bytes
                dummy_tensor = torch.empty((num_elements,), dtype=torch.float32, device='cuda')
                log.info(f"成功抢占 20GB 显存 (tensor size: {num_elements:,} elements)")
                del dummy_tensor
                log.info("已释放抢占的显存对象")
                return
            except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
                log.warning(f"抢占 20GB 失败: {str(e)[:100]}")
                log.warning("显存抢占失败，将继续执行训练流程")
    except Exception as e:
        log.error(f"显存抢占过程出现意外错误: {e}")
        log.warning("将继续执行训练流程")

if __name__ == "__main__":
    
    config_dict, config = load_config("config/lora.yaml")
    logger = get_log(config.output_dir, "setting")

        # =========== 【在这里调用 grab_gpu】 ===========
    # 此时 logger 已准备好，且还没加载模型，是占坑的最佳时机
    grab_gpu(logger)
    # ============================================

    with open(os.path.join(config.output_dir, "config.yaml"), "w") as file:
        yaml.dump(config_dict, file, default_flow_style=False, sort_keys=False)
    
    ## prepare
    server_name = socket.gethostname()
    logger.info(f"server_name: {server_name}")
    print_dict_paths(config_dict, logger)
    train_config = config.train_config
    test_config = config.test_config
    lora_config = config.lora_config
    decorr_cfg = getattr(config, "decorrelation", None)
    focal_cfg = getattr(config, "focal_decorrelation", None)
    anchor_cfg = getattr(config, "anchor_orthogonalization", None)
    if _cfg_value(decorr_cfg, "enabled", False):
        logger.info(
            "Decorrelation regularization enabled with weight=%s",
            _cfg_value(decorr_cfg, "weight", 0.0),
        )
    if _cfg_value(focal_cfg, "enabled", False):
        logger.info(
            "Focal decorrelation enabled with weight=%s gamma=%s",
            _cfg_value(focal_cfg, "weight", 0.0),
            _cfg_value(focal_cfg, "gamma", 2.0),
        )
    if _cfg_value(anchor_cfg, "enabled", False):
        logger.info(
            "Anchor orthogonalization enabled with weight=%s",
            _cfg_value(anchor_cfg, "weight", 0.0),
        )
    lora_config.target_modules = convert_target_modules(lora_config.target_modules)
    set_global_seed(config.seed)
    ft_start_time = datetime.now()
    
    ## model
    model = AutoModelForCausalLM.from_pretrained(config.model, torch_dtype=torch.bfloat16, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(config.model)
    tokenizer.pad_token_id = (0)  # unk. we want this to be different from the eos token
    tokenizer.padding_side = "left"  # allow batched inference
    
    ## lora
    peft_config = LoraConfig(
        r=lora_config.rank,
        lora_alpha=lora_config.lora_alpha,
        target_modules=lora_config.target_modules,
        lora_dropout=lora_config.lora_dropout,
        use_dora=getattr(lora_config, "use_dora", False),
    )
    model = get_peft_model(model, peft_config, autocast_adapter_dtype=False)
    
    ## toplora
    if getattr(lora_config, "use_toplora", False):
        replace_toplora_linear(model)
    
    ## kora
    if getattr(lora_config, "use_kora", False):
        replace_kora_linear(model)
    ## krona
    if getattr(lora_config, "use_krona", False):
        krona_cfg = getattr(lora_config, "krona_config", {})
        krona_cfg = krona_cfg.to_dict() if hasattr(krona_cfg, "to_dict") else krona_cfg
        replace_krona_linear(model, config=krona_cfg)
    ## melora
    if getattr(lora_config, "use_melora", False):
        melora_cfg = getattr(lora_config, "melora_config", {})
        melora_cfg = melora_cfg.to_dict() if hasattr(melora_cfg, "to_dict") else melora_cfg
        replace_melora_linear(model, config=melora_cfg)
    ## hira
    if getattr(lora_config, "use_hira", False):
        hira_cfg = getattr(lora_config, "hira_config", {})
        hira_cfg = hira_cfg.to_dict() if hasattr(hira_cfg, "to_dict") else hira_cfg
        replace_hira_linear(model, config=hira_cfg)
    ## rora
    if getattr(lora_config, "use_rora", False):
        replace_rora_linear(model, groups=getattr(lora_config, "rora_groups", 1))

    convert_lora_params_dtype(model, dtype=lora_config.dtype)
    logger.info(model)
    rate = get_trainable_params_numbers(model, path=os.path.join(config.output_dir, "num_params.json"))
    logger.info(rate)

    ## print trainable names
    logger.info("### Trainable Parameters:")
    for name, parameter in model.named_parameters():
        if parameter.requires_grad is True:
            logger.info(f"{name}: {parameter.dtype}")

    ## finetune
    if config.finetune:
        train_data, val_data = get_data(
            config.data_path, 
            train_config.val_set_size, 
            tokenizer, 
            train_config.max_length, 
            train_config.train_on_inputs
            )
        training_args = transformers.TrainingArguments(
            warmup_steps=100,
            save_only_model=True,
            per_device_train_batch_size=train_config.micro_batch_size,
            gradient_accumulation_steps=train_config.batch_size//train_config.micro_batch_size,
            gradient_checkpointing=train_config.use_gradient_checkpointing,
            num_train_epochs=train_config.num_epochs,
            learning_rate=train_config.lr,
            weight_decay=train_config.weight_decay,
            bf16=True,
            logging_steps=10,
            eval_strategy="steps" if train_config.val_set_size > 0 else "no",
            save_strategy="steps",
            eval_steps=train_config.eval_step if train_config.val_set_size > 0 else None,
            save_steps=train_config.save_step,
            output_dir=os.path.join(config.output_dir, "finetuned_result"),
            save_total_limit=1,
            load_best_model_at_end=True if train_config.val_set_size > 0 else False,
            report_to=None,
            seed=config.seed,
            )
        trainer = transformers.Trainer(
                    model=model,
                    train_dataset=train_data,
                    eval_dataset=val_data,
                    args=training_args,
                    data_collator=transformers.DataCollatorForSeq2Seq(
                        tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
                    ),
                )
        
        trainer.train()
        model.save_pretrained(os.path.join(config.output_dir, "finetuned_result"))
        print_delta_time(ft_start_time, logger)

    ## evaluate
    if config.evaluate:
        model.eval()
        if test_config.merge:  # some methods do not support merge
            model = model.merge_and_unload()
        # torch.cuda.empty_cache()
        
        test_datasets = MATH_DATASETS if "math" in config.data_path else COMMONSENSE_DATASETS
        if test_config.test_dataset_ids != "":
            test_datasets = [test_datasets[int(i)] for i in test_config.test_dataset_ids]
        
        set_global_seed(config.seed)
        eval_start_time = datetime.now()
        for test_dataset in test_datasets:
            accuracy = evaluate_dataset(model, tokenizer, test_dataset, test_config.test_batch_size, os.path.join(config.output_dir, "evaluated_result"))
            if accuracy < 0.01:
                logger.info("stop evaluate due to poor accuracy.")
                break
        print_delta_time(eval_start_time, logger)
