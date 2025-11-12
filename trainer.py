import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.transforms as transforms
import torch.distributed as dist
from PIL import Image
import cv2
import re
import random
import json

import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback
from pytorch_lightning.utilities import rank_zero_only
from pytorch_lightning.utilities.rank_zero import rank_zero_info

# Import pmg components
from pmg.models import InferenceModel, SDPipeline, load_llama_model, create_inference_model, load_lora_weights
from pmg.modules.callbacks import PrintManager, PrintLevel
from pmg.modules.cache import PMGCacher, NoOpCacher
from pmg.modules.config_manager import ConfigManager
from pmg.modules.keywords_processor import KeywordsProcessor

# Import pmg_cr components for loss calculation
from pmg.utils.train_utils import safe_convert_to_tensor, safe_convert_embeddings_dict, calculate_gradient_norms
from pmg.utils.model_utils import open_image

# Metrics
import lpips
from torchmetrics import StructuralSimilarityIndexMeasure as SSIM

# CLIP for image selection
try:
    from transformers import CLIPProcessor, CLIPModel
    CLIP_AVAILABLE = True
except ImportError:
    CLIP_AVAILABLE = False
    print("Warning: transformers not available, CLIP selection will be disabled")


class PMGCombinedTrainer(pl.LightningModule):
    """
    Combined PMG trainer that uses pmg_cr inference/diffusion models
    with pmg_pt training infrastructure
    """

    def __init__(self, config_manager: ConfigManager, train_reader=None, eval_reader=None, test_reader=None, print_level=PrintLevel.INFO, cacher=None):
        super().__init__()

        # Initialize print manager
        self.printer = PrintManager(print_level)
        self.config_manager = config_manager
        self.model_config = config_manager.model
        self.training_config = config_manager.training
        self.data_config = config_manager.data
        self.distributed_config = config_manager.distributed
        self.logging_config = config_manager.logging

        # Setup distributed training stability
        # self._setup_distributed_training_stability()

        # 关键内存优化 - 禁用自动优化以减少Lightning开销
        self.automatic_optimization = True  # 保持开启但监控

        # Save hyperparameters
        self.save_hyperparameters(ignore=['train_reader', 'eval_reader', 'test_reader', 'config_manager'])

        # Store dataset readers
        self.train_reader = train_reader
        self.eval_reader = eval_reader
        self.test_reader = test_reader

        # Store external cacher if provided
        self.external_cacher = cacher

        # Precision control
        precision_mode = self.model_config.precision
        if precision_mode == 'float32':
            self.model_dtype = torch.float32
        elif precision_mode == 'float16':
            self.model_dtype = torch.float16
        elif precision_mode == 'bfloat16':
            self.model_dtype = torch.bfloat16
        else:
            self.printer.print_warning(f"Unsupported precision mode {precision_mode}, using default bfloat16")
            self.model_dtype = torch.bfloat16

        # Extract parameters from config
        self.num_image_prompt = self.model_config.num_image_prompt
        self.num_prefix_prompt = self.model_config.num_prefix_prompt
        self.num_inference_steps = self.model_config.num_inference_steps
        self.uncond_prob = self.training_config.uncond_prob
        self.generated_size = self.model_config.generated_size

        # Contrastive learning parameters
        self.negative_sample_weight = self.training_config.negative_sample_weight
        self.style_strength = 0.3 # Not in config, keeping default

        # Initialize models (will be configured in configure_model)
        self.llama_model = None
        self.llama_tokenizer = None
        self.inference_model = None
        self.sd_pipeline = None
        self.cacher = None

        # Auxillary classes
        self.kw_processor = None
        self.transform = None

        # Initialize metrics
        self.lpips_metric = None
        self.ssim_metric = None

        # CLIP model for image selection (only in test mode)
        self.clip_model = None
        self.clip_processor = None

        # Training state
        self.training_step_count = 0
        self.validation_step_count = 0

    def _setup_distributed_training_stability(self):
        """Setup distributed training stability fixes"""
        if self.distributed_config.devices > 1:
            # Set deterministic training for better stability
            if hasattr(torch, 'use_deterministic_algorithms'):
                torch.use_deterministic_algorithms(True, warn_only=True)

            # Initialize distributed training early if needed
            if not dist.is_initialized() and torch.cuda.is_available():
                try:
                    # This will be handled by Lightning, but we prepare for it
                    self.printer.print_info("Preparing for distributed training...")
                except Exception as e:
                    self.printer.print_warning(f"Distributed training setup warning: {e}")

    def configure_model(self):
        """Configure models - called once device is available"""
        if self.llama_model is not None:
            return  # Already configured

        self.printer.print_info("Configuring models...")

        # 强制清理任何现有的GPU内存
        torch.cuda.empty_cache()

        # Load LLaMA model
        self.llama_model, self.llama_tokenizer = load_llama_model(
            self.model_config.llama_model_path, self.model_dtype
        )
        self.printer.print_success("Successfully loaded LLaMA model.")

        # Create inference model
        self.inference_model = create_inference_model(
            self.llama_model,
            self.num_image_prompt,
            self.num_prefix_prompt,
            self.model_dtype
        )
        self.printer.print_success("Successfully loaded inference model.")

        # Load SD pipeline
        self.sd_pipeline = SDPipeline.from_pretrained(
            self.model_dtype,
            model_id=self.model_config.sd_model_id,
            height=self.generated_size[0],
            width=self.generated_size[1]
        )
        self.printer.print_success("Successfully loaded SD pipeline.")

        # Load LoRA weights if specified in config
        if self.model_config.lora_path:
            self.printer.print_info(f"Loading LoRA weights from: {self.model_config.lora_path}")
            try:
                load_lora_weights(
                    self.sd_pipeline,
                    self.model_config.lora_path,
                    self.model_config.lora_multiplier,
                    self.device,
                    self.model_dtype
                )
                self.printer.print_success("Successfully loaded LoRA weights.")
            except Exception as e:
                self.printer.print_error(f"Failed to load LoRA weights: {e}")

        # Initialize cacher based on dataset type
        # Use external cacher if provided, otherwise create new one
        if self.external_cacher is not None:
            self.printer.print_info("使用外部传入的缓存器")
            self.cacher = self.external_cacher
        elif hasattr(self.data_config, 'constructed_data_path') and self.data_config.constructed_data_path:
            self.printer.print_info("检测到构造数据集，禁用缓存系统")
            self.cacher = NoOpCacher(self.data_config.cache_dir, self.printer, use_memory_first=True)
        else:
            self.printer.print_info("使用标准缓存系统")
            self.cacher = PMGCacher(self.data_config.cache_dir, self.printer, use_memory_first=True)

        self.cacher.set_scene(self.data_config.scene)

        # Initialize auxillary classes
        self.kw_processor = KeywordsProcessor(
            config=self.config_manager,
            printer=self.printer,
            seed=self.config_manager.environment.seed
        )

        self.transform = transforms.Compose([
            transforms.Resize(self.generated_size),
            transforms.ToTensor()
        ])

        self.transform_norm = transforms.Compose([
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])

        # Move models to device with memory optimization
        self.llama_model = self.llama_model.to(self.device)
        self.inference_model = self.inference_model.to(self.device)
        self.sd_pipeline = self.sd_pipeline.to(self.device)

        # 预热缓存 - 检查缓存目录并报告状态
        self._warm_up_cache(self.data_config.cache_dir)

        # Initialize metrics lazily - only when needed
        self.lpips_metric = None
        self.ssim_metric = None

        # Ensure parameter dtype consistency
        self._ensure_parameter_dtype_consistency()

        self.printer.print_success("Models configured successfully")

    def _initialize_metrics_if_needed(self):
        """Initialize metrics only when needed to save memory"""
        if self.lpips_metric is None:
            import lpips
            self.lpips_metric = lpips.LPIPS(net='vgg').to(self.device)
            self.printer.print_debug("Initialized LPIPS metric")

        if self.ssim_metric is None:
            from torchmetrics import StructuralSimilarityIndexMeasure as SSIM
            self.ssim_metric = SSIM(data_range=2.0).to(self.device)  # data_range=2.0 for [-1,1] range
            self.printer.print_debug("Initialized SSIM metric")

    def _initialize_clip_model_if_needed(self):
        """Initialize CLIP model only when needed for test mode"""
        if self.model_config.use_clip_selection and CLIP_AVAILABLE and self.clip_model is None:
            try:
                self.printer.print_info(f"Loading CLIP model: {self.model_config.clip_model_name}")
                self.clip_processor = CLIPProcessor.from_pretrained(self.model_config.clip_model_name)
                self.clip_model = CLIPModel.from_pretrained(self.model_config.clip_model_name).to(self.device)
                self.clip_model.eval()
                self.printer.print_success("CLIP model loaded successfully")
            except Exception as e:
                self.printer.print_warning(f"Failed to load CLIP model: {e}")
                self.model_config.use_clip_selection = False

    def _calculate_clip_score(self, generated_image, target_image):
        """Calculate CLIP similarity score between generated image and target image"""
        if not self.model_config.use_clip_selection or self.clip_model is None:
            return 0.0

        try:
            # Prepare inputs for both images
            inputs = self.clip_processor(images=[generated_image, target_image], return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            # Calculate image features
            with torch.no_grad():
                image_features = self.clip_model.get_image_features(**inputs)
                # Normalize features
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)

                # Calculate cosine similarity between generated and target image
                similarity_score = torch.cosine_similarity(
                    image_features[0:1],  # generated image features
                    image_features[1:2],  # target image features
                    dim=-1
                ).item()

            return similarity_score
        except Exception as e:
            self.printer.print_warning(f"Failed to calculate CLIP score: {e}")
            return 0.0

    def _log_candidate_images_to_tensorboard(self, candidate_images_list, clip_scores, batch_idx):
        """简化版TensorBoard图片记录"""
        try:
            # 检查logger是否可用
            if not hasattr(self, 'logger') or self.logger is None:
                return
            if not hasattr(self.logger, 'experiment'):
                return

            # 转换图片为tensor的辅助函数
            def to_tensor(img):
                if isinstance(img, torch.Tensor):
                    tensor = img.squeeze(0).cpu()
                    if tensor.dim() == 3 and tensor.shape[0] == 3:
                        return torch.clamp(tensor, 0, 1)
                elif hasattr(img, 'convert'):
                    return transforms.ToTensor()(img.convert('RGB'))
                return None

            # 保存每张生成的图片到单独栏目
            for i, candidate_img in enumerate(candidate_images_list):
                tensor = to_tensor(candidate_img)
                if tensor is not None:
                    self.logger.experiment.add_image(
                        f'generated_images/candidate_{batch_idx}_{clip_scores[i]:.4f}',
                        tensor,
                        global_step=self.global_step
                    )
        except Exception as e:
            self.printer.print_warning(f"TensorBoard记录失败: {e}")

    def _warm_up_cache(self, cache_dir):
        """预热缓存，检查现有缓存状态"""
        import os

        if not os.path.exists(cache_dir):
            self.printer.print_info(f"Cache directory does not exist: {cache_dir}")
            return

        # 检查缓存统计
        keywords_dir = os.path.join(cache_dir, "keywords")
        embeddings_dir = os.path.join(cache_dir, "embeddings")
        metadata_dir = os.path.join(cache_dir, "metadata")

        keywords_count = len(os.listdir(keywords_dir)) if os.path.exists(keywords_dir) else 0
        embeddings_count = len(os.listdir(embeddings_dir)) if os.path.exists(embeddings_dir) else 0
        metadata_count = len(os.listdir(metadata_dir)) if os.path.exists(metadata_dir) else 0

        self.printer.print_debug(f"Cache status - Keywords: {keywords_count}, Embeddings: {embeddings_count}, Metadata: {metadata_count}")

        if keywords_count > 0:
            self.printer.print_success(f"Found {keywords_count} cached keyword files, will prioritize cache usage")
        else:
            self.printer.print_debug("No cached keywords found, will generate and cache new ones")

    def _get_combined_embedding(self, soft_emb, hard_emb, target_emb, mode="train"):
        """Combines soft, hard, and target embeddings based on style_strength."""
        # 类型检查和调试信息
        if not isinstance(hard_emb, torch.Tensor):
            self.printer.print_error(f"hard_emb is not a tensor, got {type(hard_emb)}: {hard_emb}")
            raise TypeError(f"hard_emb must be a tensor, got {type(hard_emb)}")

        if not isinstance(target_emb, torch.Tensor):
            self.printer.print_error(f"target_emb is not a tensor, got {type(target_emb)}: {target_emb}")
            raise TypeError(f"target_emb must be a tensor, got {type(target_emb)}")

        if not isinstance(soft_emb, torch.Tensor):
            self.printer.print_error(f"soft_emb is not a tensor, got {type(soft_emb)}: {soft_emb}")
            raise TypeError(f"soft_emb must be a tensor, got {type(soft_emb)}")

        if mode == "train":
            combined_emb = self.style_strength * hard_emb + (1 - self.style_strength) * target_emb
            # combined_emb = hard_emb
        else:
            combined_emb = self.style_strength * hard_emb + (1 - self.style_strength) * target_emb
        # final_emb = torch.cat([combined_emb, soft_emb], dim=1)
        final_emb = combined_emb
        return final_emb

    def _ensure_parameter_dtype_consistency(self):
        """Ensure all model parameters have consistent dtype"""
        target_dtype = self.model_dtype

        # Check and fix inference model parameters
        for name, param in self.inference_model.named_parameters():
            if param.dtype != target_dtype:
                param.data = param.data.to(target_dtype)
                self.printer.print_warning(f"Fixed {name} dtype: {param.dtype} -> {target_dtype}")

    def training_step(self, batch, batch_idx):
        """Training step with contrastive learning"""
        if self.llama_model is None:
            self.configure_model()

        # Memory cleanup strategy following pmg_pt approach
        # Use gradient accumulation to reduce memory pressure
        # Only clear cache very occasionally to avoid fragmentation
        if batch_idx % 100 == 0:  # Even less frequent cleanup like pmg_pt
            torch.cuda.empty_cache()

        # Extract batch data
        if 'positive' in batch:
            # Dynamic negative sampling format
            positive_batch = batch['positive']
            negative_batches = batch.get('negatives', [])
        else:
            raise ValueError(f"Batch format {type(batch)} not supported.")

        # Prepare input tokens and other data
        tokens, token_len, pixel_values, embeddings, _ = self._prepare_batch_data(positive_batch)
        hard_emb, target_emb, caption_emb = embeddings

        # Forward pass through inference model
        soft_emb = self.inference_model.forward(
            self.llama_model,
            tokens,
            token_len,
            self.llama_tokenizer
        )

        # Combine embeddings
        final_emb = self._get_combined_embedding(soft_emb, hard_emb, target_emb)

        # Calculate positive loss
        positive_loss = self.sd_pipeline.forward(final_emb, pixel_values)

        # Calculate negative loss if available
        negative_loss = 0.0
        if negative_batches: # maybe not at once
            for neg_batch in negative_batches:
                neg_target_image_path = neg_batch.get('target_image_path')
                neg_target_image = open_image(neg_target_image_path)
                neg_pixel_values = self.transform(neg_target_image).unsqueeze(0).to(self.device)
                neg_hard_emb = target_emb
                neg_soft_emb = soft_emb

                # # 使用新的缓存函数获取负样本的target embedding
                # neg_target_item_id = neg_batch.get('target_item_id', neg_batch.get('target_item', {}).get('id'))
                # neg_result = self.get_target_item_embedding(
                #     target_item_id=neg_target_item_id,
                #     target_item=neg_batch['target_item'],
                #     use_cache=True
                # )
                if "genres" not in neg_batch["target_item"] or "keywords" not in neg_batch["target_item"]:
                    neg_prompt = neg_batch["target_item"]["title"]
                else:
                    neg_prompt = ' '.join(neg_batch["target_item"]["genres"] + neg_batch["target_item"]["keywords"])
                neg_target_emb = self.get_embedding_from_prompt(neg_prompt)

                # if neg_result is None:
                #     self.printer.print_warning(f"Failed to get negative target embedding for item: {neg_target_item_id}")
                #     continue

                # neg_target_emb, neg_item_kw, neg_caption = neg_result
                neg_target_emb = safe_convert_to_tensor(neg_target_emb, self.device, "neg_target_emb")

                neg_final_emb = self._get_combined_embedding(neg_soft_emb, neg_hard_emb, neg_target_emb)
                negative_loss += self.sd_pipeline.forward(neg_final_emb, neg_pixel_values) # Note: use original pixel_values

        # Avoid division by zero
        if len(negative_batches) > 0:
            negative_loss /= len(negative_batches)

        # Combined loss with contrastive learning
        if negative_loss > 0:
            final_loss = positive_loss - negative_loss * self.negative_sample_weight
            final_loss = positive_loss + torch.relu(self.training_config.margin - negative_loss) * self.negative_sample_weight
        else:
            final_loss = positive_loss

        # Calculate gradient norms for monitoring
        total_grad_norm, param_count, grad_norms = calculate_gradient_norms(self.inference_model)

        # PyTorch Lightning logging - 供ModelCheckpoint监控使用
        batch_size = 1
        self.log('train_loss', final_loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, batch_size=batch_size, sync_dist=True)
        self.log('train_positive_loss', positive_loss, on_step=True, on_epoch=True, prog_bar=False, logger=True, batch_size=batch_size, sync_dist=True)
        self.log('train_negative_loss', negative_loss, on_step=True, on_epoch=True, prog_bar=False, logger=True, batch_size=batch_size, sync_dist=True)

        # Log gradient norms
        self.log('train_grad_norm', total_grad_norm, on_step=True, on_epoch=True, prog_bar=False, logger=True, batch_size=batch_size)

        # Log training metrics using PyTorch Lightning logger
        if self.logger:
            self.logger.experiment.add_scalar('train/step_loss', final_loss.item(), self.global_step)
            self.logger.experiment.add_scalar('train/positive_loss', positive_loss.item(), self.global_step)
            if negative_loss > 0:
                self.logger.experiment.add_scalar('train/negative_loss', negative_loss, self.global_step)

            # Log gradient norms to TensorBoard
            self.logger.experiment.add_scalar('train/grad_norm_total', total_grad_norm, self.global_step)
            for component, norm in grad_norms.items():
                self.logger.experiment.add_scalar(f'train/grad_norm_{component}', norm, self.global_step)

            # Log gradient norm statistics
            if param_count > 0:
                avg_grad_norm = total_grad_norm / param_count
                self.logger.experiment.add_scalar('train/grad_norm_avg', avg_grad_norm, self.global_step)

            self.logger.experiment.flush()  # 确保数据立即写入
        else:
            self.printer.print_warning("TensorBoard logger not available for training step logging")

        # Check gradient norm health
        self._check_gradient_health(total_grad_norm, grad_norms)

        # 使用printer控制打印输出 - 减少频繁输出
        # if self.training_step_count % 10 == 0:  # 每10步打印一次
        #     grad_info = f", grad_norm={total_grad_norm:.4f}" if total_grad_norm > 0 else ""
        #     self.printer.print_info(f"Training step {self.training_step_count}: loss={final_loss.item():.4f}, pos_loss={positive_loss.item():.4f}{grad_info}")

        #     # 每50步打印详细的梯度范数信息
        #     if self.training_step_count % 50 == 0 and grad_norms:
        #         grad_details = ", ".join([f"{k}={v:.4f}" for k, v in grad_norms.items()])
        #         self.printer.print_info(f"Gradient norms - {grad_details}")

        self.training_step_count += 1

        return final_loss

    def _generate_image(self, final_emb, target_image=None, batch_idx=None, mode='train'):
        """生成图像的专用方法，支持多图生成和CLIP选择"""
        with torch.no_grad():
            # 在测试模式下且启用CLIP选择时，生成多张候选图片
            if mode == 'test' and self.model_config.use_clip_selection and self.model_config.test_num_candidates > 1 and target_image is not None:
                self._initialize_clip_model_if_needed()

                best_image = None
                best_score = -1.0
                candidate_images_list = []
                clip_scores = []
                self.printer.print_info(f"Generating {self.model_config.test_num_candidates} candidate images for CLIP selection")

                base_seed = self.config_manager.environment.seed
                for i in range(self.model_config.test_num_candidates):
                    # 使用固定种子加索引生成不同但可重现的图片
                    generator = torch.Generator(device=self.device).manual_seed(base_seed + i * 1000)
                    candidate_images = self.sd_pipeline.generate(
                        final_emb,
                        num_inference_steps=self.num_inference_steps,
                        guidance_scale=7.5,
                        show_processbar=False,
                        generator=generator
                    )

                    # SDPipeline.generate()返回的是PIL Image列表，需要处理每个图像
                    if isinstance(candidate_images, list):
                        # 如果是列表，取第一个图像（因为我们每次生成一个候选）
                        candidate_pil = candidate_images[0]
                    elif isinstance(candidate_images, torch.Tensor):
                        # 转换tensor到PIL图像
                        candidate_pil = transforms.ToPILImage()(candidate_images.squeeze(0).cpu())
                    else:
                        candidate_pil = candidate_images

                    candidate_images_list.append(candidate_pil)

                    # 计算与目标图像的CLIP分数
                    if self.clip_model is not None:
                        # 转换目标图像为PIL格式
                        if isinstance(target_image, torch.Tensor):
                            target_pil = transforms.ToPILImage()(target_image.squeeze(0).cpu())
                        else:
                            target_pil = target_image

                        clip_score = self._calculate_clip_score(candidate_pil, target_pil)
                        clip_scores.append(clip_score)

                        if clip_score > best_score:
                            best_score = clip_score
                            best_image = candidate_pil

                        self.printer.print_debug(f"Candidate {i+1}: CLIP score = {clip_score:.4f}")
                    else:
                        clip_scores.append(0.0)
                        if best_image is None:
                            best_image = candidate_pil

                # 保存所有候选图片到TensorBoard
                self._log_candidate_images_to_tensorboard(candidate_images_list, clip_scores, batch_idx)

                if best_image is not None:
                    self.printer.print_info(f"Selected best image with CLIP score: {best_score:.4f}")
                    return [best_image]
                else:
                    # 如果没有找到最佳图片，生成一张标准图片
                    generator = torch.Generator(device=self.device).manual_seed(base_seed)
                    return self.sd_pipeline.generate(
                        final_emb,
                        num_inference_steps=self.num_inference_steps,
                        guidance_scale=7.5,
                        show_processbar=False,
                        generator=generator
                    )

            else:
                # 标准单图生成模式
                base_seed = self.config_manager.environment.seed
                generator = torch.Generator(device=self.device).manual_seed(base_seed)
                generated_images = self.sd_pipeline.generate(
                    final_emb,
                    num_inference_steps=self.num_inference_steps,
                    guidance_scale=7.5,
                    show_processbar=False,
                    generator=generator
                )
                return generated_images

    def _evaluate_metrics(self, generated_images, pixel_values, history_movie_ids, batch_idx, mode='val', meta=None):
        """评估指标的专用方法，计算与目标图像和历史图像的指标"""
        if not generated_images:
            return None

        if not meta:
            return None

        # Convert generated image to tensor and normalize to [-1, 1] to match target_tensor
        generated_tensor = self.transform(generated_images[0]).unsqueeze(0).to(self.device)
        target_tensor = pixel_values
        style_kw, item_kw, caption, _  = meta

        # Initialize metrics only when needed
        self._initialize_metrics_if_needed()

        # Calculate metrics with target image (both tensors now in [-1,1] range)
        target_ssim_score = self.ssim_metric(generated_tensor, target_tensor)
        target_lpips_score = self.lpips_metric(generated_tensor, target_tensor)

        # Calculate metrics with history images if available
        history_ssim_scores = []
        history_lpips_scores = []

        try:
            for history_movie_id in  history_movie_ids:
                history_image_path = os.path.join(self.data_config.image_dir, f"{history_movie_id}.jpg")
                if not os.path.exists(history_image_path):
                    continue
                # Get history images from dataset
                history_image = open_image(history_image_path)
                # Convert history image to tensor
                history_tensor = self.transform(history_image).unsqueeze(0).to(self.device)

                # Calculate metrics (both tensors already in [-1,1] range)
                history_ssim = self.ssim_metric(generated_tensor, history_tensor)
                history_lpips = self.lpips_metric(generated_tensor, history_tensor)

                history_ssim_scores.append(history_ssim.item())
                history_lpips_scores.append(history_lpips.item())

                # Clean up tensors
                del history_tensor, history_ssim, history_lpips

        except Exception as e:
            self.printer.print_warning(f"Failed to calculate history metrics: {e}")

        # Calculate average history metrics
        avg_history_ssim = np.mean(history_ssim_scores) if history_ssim_scores else None
        avg_history_lpips = np.mean(history_lpips_scores) if history_lpips_scores else None

        # TensorBoard logging using PyTorch Lightning logger - 使用global_step保持一致性
        if self.logger:
            # 计算当前步数：对于验证和测试，使用epoch和batch_idx的组合确保唯一性
            current_step = self.global_step

            self.logger.experiment.add_scalar(f'{mode}/target_ssim', target_ssim_score.item(), current_step)
            self.logger.experiment.add_scalar(f'{mode}/target_lpips', target_lpips_score.item(), current_step)

            if avg_history_ssim is not None:
                self.logger.experiment.add_scalar(f'{mode}/history_avg_ssim', avg_history_ssim, current_step)
                self.logger.experiment.add_scalar(f'{mode}/history_avg_lpips', avg_history_lpips, current_step)

            # Log concatenated images and text for validation and test modes
            if mode in ['val', 'test'] and self.global_rank == 0 and style_kw and item_kw and caption:
                # Concatenate generated and target images horizontally
                concatenated_image = torch.cat([generated_tensor[0], target_tensor[0]], dim=2)  # Concatenate along width (dim=2)
                self.logger.experiment.add_image(f'{mode}/generated_vs_target_batch_{batch_idx}', concatenated_image, current_step)

                text_summary = f"Caption: {caption}\n\nStyle Keywords: {', '.join(style_kw)}\n\nItem Keywords: {', '.join(item_kw)}"
                self.logger.experiment.add_text(f'{mode}/keywords_batch_{batch_idx}', text_summary, current_step)
                self.logger.experiment.flush()  # 确保图片和关键词数据立即写入

            self.logger.experiment.flush()  # 确保验证指标和图片数据立即写入
        else:
            self.printer.print_warning(f"TensorBoard logger not available for {mode} step logging")

        # 使用printer控制打印输出
        history_info = f", Hist_SSIM={avg_history_ssim:.4f}, Hist_LPIPS={avg_history_lpips:.4f}" if avg_history_ssim is not None else ""
        self.printer.print_info(f"{mode.capitalize()} batch {batch_idx}: Target_SSIM={target_ssim_score.item():.4f}, Target_LPIPS={target_lpips_score.item():.4f}{history_info}")

        return {
            'target_ssim': target_ssim_score,
            'target_lpips': target_lpips_score,
            'history_avg_ssim': avg_history_ssim,
            'history_avg_lpips': avg_history_lpips,
            'history_ssim_scores': history_ssim_scores,
            'history_lpips_scores': history_lpips_scores,
            'generated_image': generated_images[0]
        }

    def validation_step(self, batch, batch_idx):
        """Validation step - 极简模式避免内存爆炸"""
        if self.llama_model is None:
            self.configure_model()

        self.sd_pipeline.eval()

        # Prepare batch data
        tokens, token_len, pixel_values, embeddings, metadata = self._prepare_batch_data(batch)
        hard_emb, target_emb, caption_emb = embeddings

        # Forward pass
        with torch.no_grad():
            soft_emb = self.inference_model.forward(
                self.llama_model,
                tokens,
                token_len,
                self.llama_tokenizer
            )

        # Combine embeddings
        final_emb = self._get_combined_embedding(soft_emb, hard_emb, target_emb, mode="val")

        # 使用通用的生成和评估方法
        generated_images = self._generate_image(final_emb)

        # 获取历史电影ID用于计算历史指标
        # Handle dynamic negative sampling structure
        batch_size = 1
        if isinstance(batch, dict) and 'positive' in batch:
            history_movie_ids = batch['positive'].get('history_movie_ids', [])
        else:
            history_movie_ids = batch.get('history_movie_ids', [])
        result = self._evaluate_metrics(generated_images, pixel_values, history_movie_ids, batch_idx, "val", metadata)

        if result:
            self.log('val_target_ssim', result['target_ssim'], on_step=False, on_epoch=True, prog_bar=True, logger=True, batch_size=batch_size, sync_dist=True)
            self.log('val_target_lpips', result['target_lpips'], on_step=False, on_epoch=True, prog_bar=True, logger=True, batch_size=batch_size, sync_dist=True)
            if result['history_avg_ssim'] is not None:
                self.log('val_history_avg_ssim', result['history_avg_ssim'], on_step=False, on_epoch=True, prog_bar=False, logger=True, batch_size=batch_size, sync_dist=True)
                self.log('val_history_avg_lpips', result['history_avg_lpips'], on_step=False, on_epoch=True, prog_bar=False, logger=True, batch_size=batch_size, sync_dist=True)

        # 更新验证步骤计数
        self.validation_step_count += 1

        return result

    def test_step(self, batch, batch_idx):
        """Test step"""
        if self.llama_model is None:
            self.configure_model()

        self.sd_pipeline.eval()

        # Prepare batch data
        tokens, token_len, pixel_values, embeddings, metadata = self._prepare_batch_data(batch)
        hard_emb, target_emb, caption_emb = embeddings

        # Forward pass
        with torch.no_grad():
            soft_emb = self.inference_model.forward(
                self.llama_model,
                tokens,
                token_len,
                self.llama_tokenizer
            )

        # Combine embeddings
        final_emb = self._get_combined_embedding(soft_emb, hard_emb, target_emb, mode="test")

        # 使用通用的生成和评估方法，传递目标图像和模式
        generated_images = self._generate_image(final_emb, target_image=pixel_values, batch_idx=batch_idx, mode='test')

        # 获取历史电影ID用于计算历史指标
        # Handle dynamic negative sampling structure
        batch_size=1
        if isinstance(batch, dict) and 'positive' in batch:
            history_movie_ids = batch['positive'].get('history_movie_ids', [])
        else:
            history_movie_ids = batch.get('history_movie_ids', [])
        result = self._evaluate_metrics(generated_images, pixel_values, history_movie_ids, batch_idx, "test", metadata)

        if result:
            self.log('test_target_ssim', result['target_ssim'], on_step=False, on_epoch=True, prog_bar=True, logger=True, batch_size=batch_size, sync_dist=True)
            self.log('test_target_lpips', result['target_lpips'], on_step=False, on_epoch=True, prog_bar=True, logger=True, batch_size=batch_size, sync_dist=True)
            if result['history_avg_ssim'] is not None:
                self.log('test_history_avg_ssim', result['history_avg_ssim'], on_step=False, on_epoch=True, prog_bar=False, logger=True, batch_size=batch_size, sync_dist=True)
                self.log('test_history_avg_lpips', result['history_avg_lpips'], on_step=False, on_epoch=True, prog_bar=False, logger=True, batch_size=batch_size, sync_dist=True)

        return result

    def on_test_start(self):
        """Called at the start of testing"""
        self.printer.print_info("Starting test phase...")
        self.printer.print_info(f"Test configuration: num_candidates={self.model_config.test_num_candidates}, use_clip_selection={self.model_config.use_clip_selection}")

        # 初始化CLIP模型（如果需要）
        if self.model_config.use_clip_selection:
            self._initialize_clip_model_if_needed()

        # 初始化指标
        self._initialize_metrics_if_needed()

    def on_test_epoch_end(self):
        """Called at the end of test epoch to log aggregated metrics to TensorBoard"""
        # Get aggregated test metrics from Lightning's automatic logging
        if self.logger and hasattr(self.logger, 'experiment'):
            # Get all logged metrics from the trainer
            all_metrics = self.trainer.logged_metrics if hasattr(self.trainer, 'logged_metrics') else {}

            # Also try to get metrics from callback_metrics which contains epoch-level aggregated metrics
            callback_metrics = self.trainer.callback_metrics if hasattr(self.trainer, 'callback_metrics') else {}

            # Combine both metric sources
            combined_metrics = {**all_metrics, **callback_metrics}

            self.printer.print_debug(f"Available metrics for test epoch logging: {list(combined_metrics.keys())}")

            # Log epoch-level test metrics to TensorBoard
            test_metrics = {
                'test_target_ssim': combined_metrics.get('test_target_ssim'),
                'test_target_lpips': combined_metrics.get('test_target_lpips'),
                'test_history_avg_ssim': combined_metrics.get('test_history_avg_ssim'),
                'test_history_avg_lpips': combined_metrics.get('test_history_avg_lpips')
            }

            # Only log metrics that exist and are not None
            metrics_logged = 0
            for metric_name, metric_value in test_metrics.items():
                if metric_value is not None:
                    # Convert tensor to float if needed
                    if hasattr(metric_value, 'item'):
                        metric_value = metric_value.item()

                    self.logger.experiment.add_scalar(f'test_epoch/{metric_name}', metric_value, self.current_epoch)
                    self.printer.print_info(f"Test epoch metric - {metric_name}: {metric_value:.4f}")
                    metrics_logged += 1

            if metrics_logged > 0:
                self.logger.experiment.flush()
                self.printer.print_success(f"Test epoch {self.current_epoch}: {metrics_logged} metrics logged to TensorBoard")
            else:
                self.printer.print_warning(f"No test metrics found to log for epoch {self.current_epoch}")
                self.printer.print_debug(f"Available metrics: {list(combined_metrics.keys())}")
        else:
            self.printer.print_warning("TensorBoard logger not available for test epoch logging")

    def _prepare_batch_data(self, batch):
        """Prepare batch data for model input with caching"""
        # This follows the pmg_cr data preparation approach
        # Handle dynamic negative sampling structure
        if isinstance(batch, dict) and 'positive' in batch:
            # Dynamic negative sampling enabled - extract positive sample
            actual_batch = batch['positive']
        else:
            # Fixed negative sampling or single sample
            actual_batch = batch

        # Extract user history and movie info
        user_id = actual_batch.get('user_id') # Get user_id from batch
        user_history_ids = actual_batch.get('history_movie_ids', [])
        target_item = actual_batch.get('target_item', {})
        target_image_path = actual_batch.get('target_image_path', '')

        # Get full movie info for history items from their IDs
        user_history_items = []
        # Handle DataLoader case - access the underlying dataset
        dataset = self.train_reader.dataset if self.train_reader else self.test_reader.dataset
        # Handle Subset case - access the underlying dataset
        if hasattr(dataset, 'dataset'):
            dataset = dataset.dataset

        if hasattr(dataset, 'get_item_info_by_ids'):
            user_history_items = dataset.get_item_info_by_ids(user_history_ids)
        else:
            self.printer.print_warning(f"Dataset type {type(dataset)} does not have get_item_info_by_ids method. Cannot fetch history details.")

        # 1. 尝试从缓存获取关键词和caption
        cached_keywords = self.cacher.load_keywords(user_id)
        if cached_keywords and None not in cached_keywords:
            style_kw, item_kw, caption = cached_keywords
            style_kw = style_kw[:self.training_config.style_keyword_num]
            item_kw = item_kw[:self.training_config.target_keyword_num]
            self.printer.print_debug(f"Using cached keywords for user {user_id}")
        else:
            # 生成新的关键词和caption
            self.printer.print_debug(f"Generating new keywords for user {user_id}")

            style_kw = self.kw_processor.generate_style_keywords(
                user_history_items=user_history_items,
                llama_model=self.llama_model,
                llama_tokenizer=self.llama_tokenizer,
                device=self.device
            )
            caption, item_kw, success = self.kw_processor.generate_target_keywords(
                target_item=target_item,
                llama_model=self.llama_model,
                llama_tokenizer=self.llama_tokenizer,
                device=self.device
            )

            self.printer.print_debug(f"Generated style keywords: {style_kw}")
            self.printer.print_debug(f"Generated target keywords: {item_kw}")
            self.printer.print_debug(f"Generated caption: {caption}")
            # 缓存生成的关键词
            if success:
                self.cacher.update_keywords(user_id, style_kw, item_kw, caption)

        # 2. 尝试从缓存获取embeddings
        cached_embeddings = self.cacher.load_embeddings(user_id)
        if cached_embeddings is not None and isinstance(cached_embeddings, dict) and all(v is not None for v in cached_embeddings.values()):
            # 使用缓存的embeddings，确保类型安全转换
            try:
                converted_embeddings = safe_convert_embeddings_dict(cached_embeddings, self.device)
                hard_emb = converted_embeddings['hard_emb']
                target_emb = converted_embeddings['target_emb']
                caption_emb = converted_embeddings['caption_emb']
                self.printer.print_info(f"Using cached embeddings for user {user_id}")
            except Exception as e:
                self.printer.print_error(f"Failed to load cached embeddings for user {user_id}: {e}")
                # 如果缓存加载失败，继续生成新的embeddings
                cached_embeddings = None
        else:
            cached_embeddings = None

        if cached_embeddings is None:
            # 生成新的embeddings
            self.printer.print_debug(f"Generating new embeddings for user {user_id}")
            # style_kw = ["((pixar style))", "((high quality animation))", "Animation", "Comedy", "Family", "Adventure"] + style_kw
            hard_emb = self.get_embedding_from_prompt(' '.join(style_kw))
            target_emb = self.get_embedding_from_prompt(' '.join(item_kw))
            caption_emb = self.get_embedding_from_prompt(caption)

            # 缓存生成的embeddings
            self.cacher.save_embeddings(
                    user_id,
                    {
                        "hard_emb": hard_emb.detach().cpu().numpy(),
                        "target_emb": target_emb.detach().cpu().numpy(),
                        "caption_emb": caption_emb.detach().cpu().numpy()
                    }
            )

        # 3. Create token of SOFT prompt for inference model
        soft_prompt = self.kw_processor.get_soft_prompt(
            user_history_items=user_history_items,
            target_item=target_item
        )

        product_token = self.llama_tokenizer.encode(soft_prompt, add_special_tokens=False)
        actual_token_len = len(product_token)

        max_len = 512  # Apply max length constraint, Can be made configurable
        num_image_prompt = self.model_config.num_image_prompt

        if max_len < len(product_token) + num_image_prompt:
            product_token = product_token[:max_len - num_image_prompt]
            actual_token_len = len(product_token)

        # Pad to max_len using pad_token_id
        pad_token_id = self.llama_tokenizer.pad_token_id if self.llama_tokenizer.pad_token_id is not None else self.llama_tokenizer.eos_token_id
        product_token += [pad_token_id] * (max_len - len(product_token))

        tokens = torch.tensor(product_token).unsqueeze(0).to(self.device)  # Add batch dimension
        token_len = torch.tensor([actual_token_len]).to(self.device)  # Use actual length

        # 4. Load and process target image
        target_image = open_image(target_image_path)
        pixel_values = self.transform(target_image).unsqueeze(0).to(self.device)  # Add batch dimension

        return tokens, token_len, pixel_values, (hard_emb, target_emb, caption_emb), (style_kw, item_kw, caption, target_image)

    def get_embedding_from_prompt(self, prompt, num_encoded_tokens=None):
        num_encoded_tokens = self.model_config.num_encoded_tokens if num_encoded_tokens is None else num_encoded_tokens
        prompt = "Apparel image, " + prompt if self.data_config.scene == 'POG' else prompt
        emb = self.sd_pipeline.textEncode(prompt, num_tokens=num_encoded_tokens)
        return emb

    def get_target_item_embedding(self, target_item_id, target_item=None, use_cache=True):
        """
        获取目标项目的embedding，支持缓存功能

        Args:
            target_item_id: 目标项目ID，用作缓存键
            target_item: 目标项目数据，如果为None则只从缓存获取
            use_cache: 是否使用缓存，默认为True

        Returns:
            tuple: (target_embedding, item_keywords, caption) 或 None
        """
        if not target_item_id:
            self.printer.print_warning("Target item ID is required")
            return None

        cache_type = f"target_items/{self.data_config.scene}" if self.data_config.scene else "target_items"
        cache_key = str(target_item_id)

        # 尝试从缓存加载
        if use_cache and self.cacher:
            cached_data = self.cacher.load_data(cache_type, cache_key)
            if cached_data and 'data' in cached_data:
                data = cached_data['data']
                target_embedding = data.get('target_embedding')
                item_keywords = data.get('item_keywords', [])
                caption = data.get('caption', '')

                if target_embedding is not None:
                    self.printer.print_debug(f"Loaded target item embedding from cache: {target_item_id}")
                    target_embedding = safe_convert_to_tensor(target_embedding, self.device, f"target_embedding {target_item_id}")
                    return target_embedding, item_keywords, caption

        # 如果缓存中没有且没有提供target_item数据，返回None
        if target_item is None:
            self.printer.print_debug(f"No cached data and no target_item provided for: {target_item_id}")
            return None

        # 生成新的embedding
        try:
            # 获取目标项目的关键词
            caption, item_kw, success = self.kw_processor.generate_target_keywords(
                target_item=target_item,
                llama_model=self.llama_model,
                llama_tokenizer=self.llama_tokenizer,
                device=self.device
            )

            if not item_kw: # or not success
                self.printer.print_warning(f"Failed to get keywords for target item: {target_item_id}")
                return None

            # 生成embedding
            target_embedding = self.get_embedding_from_prompt(' '.join(item_kw))

            # 保存到缓存
            if use_cache and self.cacher:
                cache_data = {
                    'target_embedding': target_embedding.detach().cpu().numpy(),
                    'item_keywords': item_kw,
                    'caption': caption
                }

                success = self.cacher.save_data(cache_type, cache_key, cache_data, file_extension='.npz')
                if success:
                    self.printer.print_debug(f"Cached target item embedding: {target_item_id}")
                else:
                    self.printer.print_warning(f"Failed to cache target item embedding: {target_item_id}")

            return target_embedding, item_kw, caption

        except Exception as e:
            self.printer.print_error(f"Error generating target item embedding for {target_item_id}: {e}")
            return None

    def state_dict(self, *args, **kwargs):
        """
        Override to save only the inference_model's state_dict to keep checkpoints small.
        The state of frozen models like LLaMA and the SD pipeline are not included.
        """
        # Get the full state dict from the parent class
        full_state_dict = super().state_dict(*args, **kwargs)

        # Filter for keys belonging to the inference_model
        # This is the only part of the model with trainable parameters.
        filtered_state_dict = {
            key: value for key, value in full_state_dict.items()
            if key.startswith('inference_model.')
        }

        self.printer.print_debug(f"Saving filtered state_dict with {len(filtered_state_dict)} keys.")
        return filtered_state_dict

    def load_state_dict(self, state_dict, strict: bool = True):
        """
        Override to load the state_dict for the inference_model.
        We use strict=False to allow loading our filtered state_dict, which intentionally
        omits parameters for the frozen LLaMA and SD models.
        """
        self.printer.print_info("Loading custom state_dict...")

        # Ensure model is initialized before loading state
        if self.inference_model is None:
            self.printer.print_debug("Model not configured. Configuring before loading state_dict.")
            self.configure_model()

        # Load the state dict. `strict=False` is crucial here.
        # It tells PyTorch to not throw an error if the state_dict is missing
        # keys for parts of the model (i.e., our frozen LLaMA and SD models).
        # It will still throw an error if state_dict has keys that don't exist
        # in the model, which is the desired behavior.
        super().load_state_dict(state_dict, strict=False)

    def on_save_checkpoint(self, checkpoint):
        """
        Called when Lightning saves a checkpoint.
        We only save the inference_model parameters and training state.
        """
        # Only keep inference_model state_dict in the checkpoint
        if 'state_dict' in checkpoint:
            filtered_state_dict = {
                key: value for key, value in checkpoint['state_dict'].items()
                if key.startswith('inference_model.')
            }
            checkpoint['state_dict'] = filtered_state_dict
            self.printer.print_debug(f"Filtered checkpoint state_dict to {len(filtered_state_dict)} keys")

        # Add custom metadata
        checkpoint['model_config'] = {
            'num_image_prompt': self.num_image_prompt,
            'num_prefix_prompt': self.num_prefix_prompt,
            'model_dtype': str(self.model_dtype),
            'generated_size': self.generated_size
        }

        return checkpoint

    def on_load_checkpoint(self, checkpoint):
        """
        Called when Lightning loads a checkpoint.
        Ensure model is configured before loading state.
        """
        # Ensure model is configured before loading
        if self.inference_model is None:
            self.printer.print_info("Configuring model before loading checkpoint...")
            self.configure_model()

        # Verify model config compatibility if available
        if 'model_config' in checkpoint:
            saved_config = checkpoint['model_config']
            if saved_config.get('num_image_prompt') != self.num_image_prompt:
                self.printer.print_warning(f"Model config mismatch: num_image_prompt {saved_config.get('num_image_prompt')} vs {self.num_image_prompt}")
            if saved_config.get('num_prefix_prompt') != self.num_prefix_prompt:
                self.printer.print_warning(f"Model config mismatch: num_prefix_prompt {saved_config.get('num_prefix_prompt')} vs {self.num_prefix_prompt}")

        return checkpoint


    def configure_optimizers(self):
        """配置优化器和学习率调度器"""
        # 导入工具函数
        try:
            from pmg.utils.train_utils import setup_optimizer_and_scheduler

            # 估算训练步数
            if hasattr(self, 'trainer') and self.trainer.datamodule:
                train_dataloader = self.trainer.datamodule.train_dataloader()
                num_training_steps = len(train_dataloader) * self.trainer.max_epochs
            else:
                train_dataloader = self.train_reader
                self.printer.print_info(f"Estimating training steps from {len(train_dataloader)} batches.")

            # 使用新的优化器和调度器设置
            optimizer, scheduler, _ = setup_optimizer_and_scheduler(
                self.inference_model,
                train_dataloader,
                self.training_config,
            )

            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "step",  # 使用step级别的调度
                    "frequency": 1
                }
            }

        except ImportError:
            # 回退到原有实现
            optimizer = torch.optim.AdamW(
                self.inference_model.parameters(),
                lr=float(self.training_config.learning_rate),
                weight_decay=float(getattr(self.training_config, 'weight_decay', 0.01))
            )

            # 根据配置选择调度器
            scheduler_type = getattr(self.training_config, 'scheduler', 'step')
            if scheduler_type == 'cosine':
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=50,
                    eta_min=getattr(self.training_config, 'min_lr', 1e-7)
                )
            else:
                scheduler = torch.optim.lr_scheduler.StepLR(
                    optimizer,
                    step_size=50,
                    gamma=0.5
                )

            return {
                'optimizer': optimizer,
                'lr_scheduler': {
                    'scheduler': scheduler,
                    'interval': 'epoch',
                    'frequency': 1
                }
            }

    def on_train_epoch_start(self):
        """Called when a new training epoch starts."""
        # 设置训练数据集的epoch，用于控制动态负采样的随机性
        if hasattr(self, 'train_reader') and self.train_reader is not None:
            from pmg.datasets import set_train_dataset_epoch
            current_epoch = self.current_epoch
            set_train_dataset_epoch(self.train_reader, current_epoch)
            self.printer.print_info(f"设置训练数据集epoch为 {current_epoch}，负样本将重新采样")

    def _check_gradient_health(self, total_grad_norm, grad_norms):
        """检查梯度范数是否在合理范围内"""
        # 定义合理的梯度范数范围
        GRAD_NORM_WARNING_THRESHOLD = 10.0  # 梯度爆炸警告阈值
        GRAD_NORM_CRITICAL_THRESHOLD = 100.0  # 梯度爆炸严重阈值
        GRAD_NORM_VANISHING_THRESHOLD = 1e-6  # 梯度消失警告阈值

        # 检查总体梯度范数
        if total_grad_norm > GRAD_NORM_CRITICAL_THRESHOLD:
            self.printer.print_error(f"严重梯度爆炸检测! 总梯度范数: {total_grad_norm:.6f} > {GRAD_NORM_CRITICAL_THRESHOLD}")
            self.printer.print_error("建议: 降低学习率或增加梯度裁剪")
        elif total_grad_norm > GRAD_NORM_WARNING_THRESHOLD:
            self.printer.print_warning(f"梯度范数较大: {total_grad_norm:.6f} > {GRAD_NORM_WARNING_THRESHOLD}")
            self.printer.print_warning("建议: 监控训练稳定性，考虑调整学习率")
        elif total_grad_norm < GRAD_NORM_VANISHING_THRESHOLD:
            self.printer.print_warning(f"梯度消失检测: {total_grad_norm:.6f} < {GRAD_NORM_VANISHING_THRESHOLD}")
            self.printer.print_warning("建议: 检查学习率是否过小或模型是否已收敛")

        # 检查各组件的梯度范数
        for component, norm in grad_norms.items():
            if norm > GRAD_NORM_WARNING_THRESHOLD:
                self.printer.print_warning(f"{component} 梯度范数较大: {norm:.6f}")
            elif norm < GRAD_NORM_VANISHING_THRESHOLD:
                self.printer.print_warning(f"{component} 梯度消失: {norm:.6f}")

        # 记录梯度健康状态到TensorBoard
        if self.logger:
            # 计算梯度健康指标
            is_gradient_healthy = (GRAD_NORM_VANISHING_THRESHOLD < total_grad_norm < GRAD_NORM_WARNING_THRESHOLD)
            gradient_health_score = 1.0 if is_gradient_healthy else 0.0

            self.logger.experiment.add_scalar('train/gradient_health', gradient_health_score, self.global_step)
            self.logger.experiment.add_scalar('train/grad_norm_ratio_to_warning',
                                             total_grad_norm / GRAD_NORM_WARNING_THRESHOLD, self.global_step)