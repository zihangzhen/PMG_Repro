import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler, AutoencoderKL, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer
from PIL import Image
from tqdm.auto import tqdm
from diffusers.models.attention_processor import LoRAAttnProcessor
from safetensors.torch import load_file
from collections import defaultdict


def load_lora_weights(pipeline, checkpoint_path, multiplier, device, dtype):
    """Load LoRA weights from checkpoint"""
    LORA_PREFIX_UNET = "lora_unet"
    LORA_PREFIX_TEXT_ENCODER = "lora_te"

    # Convert device to string if it's a torch.device object
    device_str = str(device) if hasattr(device, '__str__') else device

    # Load LoRA weight from .safetensors
    state_dict = load_file(checkpoint_path, device=device_str)

    updates = defaultdict(dict)
    for key, value in state_dict.items():
        layer, elem = key.split('.', 1)
        updates[layer][elem] = value

    # Directly update weight in diffusers model
    for layer, elems in updates.items():
        if "text" in layer:
            layer_infos = layer.split(LORA_PREFIX_TEXT_ENCODER + "_")[-1].split("_")
            curr_layer = pipeline.text_encoder
        else:
            layer_infos = layer.split(LORA_PREFIX_UNET + "_")[-1].split("_")
            curr_layer = pipeline.unet

        # Find the target layer
        temp_name = layer_infos.pop(0)
        while len(layer_infos) > -1:
            try:
                curr_layer = curr_layer.__getattr__(temp_name)
                if len(layer_infos) > 0:
                    temp_name = layer_infos.pop(0)
                elif len(layer_infos) == 0:
                    break
            except Exception:
                if len(temp_name) > 0:
                    temp_name += "_" + layer_infos.pop(0)
                else:
                    temp_name = layer_infos.pop(0)

        # Get elements for this layer and move to target device
        target_device = curr_layer.weight.device
        weight_up = elems['lora_up.weight'].to(device=target_device, dtype=dtype)
        weight_down = elems['lora_down.weight'].to(device=target_device, dtype=dtype)
        alpha = elems['alpha']
        if alpha:
            alpha = alpha.item() / weight_up.shape[1]
        else:
            alpha = 1.0

        # Update weight
        if len(weight_up.shape) == 4:
            curr_layer.weight.data += multiplier * alpha * torch.mm(weight_up.squeeze(3).squeeze(2), weight_down.squeeze(3).squeeze(2)).unsqueeze(2).unsqueeze(3)
        else:
            curr_layer.weight.data += multiplier * alpha * torch.mm(weight_up, weight_down)

    return pipeline


class SDPipeline(torch.nn.Module):
    """Custom Stable Diffusion Pipeline with PMG-specific modifications"""

    def __init__(self, tokenizer, text_encoder, noise_scheduler, vae, unet, weight_dtype, height=512, width=512):
        super().__init__()
        self.height = height
        self.width = width
        self.weight_dtype = weight_dtype
        self.tokenizer = tokenizer
        self.text_encoder = text_encoder
        self.noise_scheduler = noise_scheduler
        self.vae = vae
        self.unet = unet

        # Freeze core components during training
        self.text_encoder.requires_grad_(False)
        self.vae.requires_grad_(False)
        self.unet.requires_grad_(False)

    @classmethod
    def from_pretrained(cls, weight_dtype, model_id="runwayml/stable-diffusion-v1-5", height=512, width=512):
        """Load from pretrained model and create SDPipeline instance"""
        tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
        text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder").to(weight_dtype)
        noise_scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")
        vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae").to(weight_dtype)
        unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet").to(weight_dtype)

        return cls(tokenizer, text_encoder, noise_scheduler, vae, unet, weight_dtype, height, width)

    def forward(self, embs, pixel_values):
        """Forward pass for training - compute diffusion loss"""
        # Convert images to latent space
        embs = embs.to(self.weight_dtype)
        latents = self.vae.encode(pixel_values.to(self.weight_dtype)).latent_dist.sample().detach()
        latents = latents * self.vae.config.scaling_factor

        # Sample noise and timesteps
        noise = torch.randn_like(latents, dtype=self.weight_dtype)
        bsz = latents.shape[0]
        timesteps = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (bsz,), device=latents.device)
        timesteps = timesteps.long()

        # Add noise to latents
        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps).to(self.weight_dtype)

        # Predict noise
        model_pred = self.unet(noisy_latents, timesteps, encoder_hidden_states=embs).sample

        # Compute target based on prediction type
        if self.noise_scheduler.config.prediction_type == "epsilon":
            target = noise
        elif self.noise_scheduler.config.prediction_type == "v_prediction":
            target = self.noise_scheduler.get_velocity(latents, noise, timesteps)

        # Compute loss
        loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")
        return loss

    def textEncode(self, text=None, tokens=None, num_tokens=None, return_tokens=False, **kw):
        """Encode text to embeddings"""
        if tokens is None:
            if num_tokens is None:
                tokens = self.tokenizer(text,
                                        padding="longest",
                                        return_tensors="pt",
                                        **kw).input_ids
            else:
                tokens = self.tokenizer(text,
                                        truncation=True,
                                        padding="max_length",
                                        max_length=num_tokens,
                                        return_tensors="pt",
                                        **kw).input_ids

        if return_tokens:
            return tokens

        tokens = tokens.to(self.text_encoder.device)
        hidden_states = self.text_encoder(tokens)
        return hidden_states.last_hidden_state

    def generate(self, prompt_embeds, nega_embs=None, negative_prompt="", generator=torch.manual_seed(0),
                 show_processbar=False, num_inference_steps=50, guidance_scale=6, height=None, width=None):
        """Generate images from embeddings"""
        embs = prompt_embeds.to(self.weight_dtype)
        batch_size = embs.shape[0]

        # Get target device from UNet
        target_device = next(self.unet.parameters()).device

        # Handle negative embeddings
        if nega_embs is None:
            nega_tokens = self.tokenizer([negative_prompt] * batch_size,
                                    return_tensors="pt",
                                    truncation=True,
                                    padding="max_length",
                                    add_special_tokens=True,
                                    max_length=embs.shape[1]).input_ids.to(target_device)
            nega_embs = self.text_encoder(nega_tokens)[0]

        # Ensure all embeddings are on the same device
        nega_embs = nega_embs.to(target_device)
        embs = embs.to(target_device)
        text_embeddings = torch.cat([nega_embs, embs])

        # Use provided height/width or class attributes as fallback
        height = height or self.height
        width = width or self.width

        # Create initial noise on correct device
        shape = (
            batch_size,
            self.unet.config.in_channels,
            height // 8,
            width // 8,
        )
        latents = torch.randn(shape, generator=generator, device=target_device, dtype=self.weight_dtype)

        # Set scheduler
        self.noise_scheduler.set_timesteps(num_inference_steps, device=target_device)

        # Generation loop
        for i, t in enumerate(tqdm(self.noise_scheduler.timesteps, desc="Generating", disable=not show_processbar)):
            # Expand latents and ensure on correct device
            latent_model_input = torch.cat([latents] * 2)
            latent_model_input = self.noise_scheduler.scale_model_input(latent_model_input, t)

            # Ensure timestep is on correct device
            t = t.to(target_device) if hasattr(t, 'to') else torch.tensor(t, device=target_device)

            # Predict noise
            noise_pred = self.unet(latent_model_input, t, encoder_hidden_states=text_embeddings).sample

            # Perform guidance
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

            # Compute previous noisy sample
            latents = self.noise_scheduler.step(noise_pred, t, latents).prev_sample

        # Decode final image
        latents = 1 / 0.18215 * latents
        image = self.vae.decode(latents.to(self.vae.device)).sample

        # Post-process
        image = (image / 2 + 0.5).clamp(0, 1)
        image = image.detach().cpu().float().permute(0, 2, 3, 1).numpy()
        image = (image * 255).round().astype("uint8")

        return [Image.fromarray(image[i]) for i in range(image.shape[0])]

    def addLora(self, rank):
        """Add LoRA attention processors to UNet"""
        lora_attn_procs = {}
        for name in self.unet.attn_processors.keys():
            cross_attention_dim = None if name.endswith("attn1.processor") else self.unet.config.cross_attention_dim
            if name.startswith("mid_block"):
                hidden_size = self.unet.config.block_out_channels[-1]
            elif name.startswith("up_blocks"):
                block_id = int(name[len("up_blocks.")])
                hidden_size = list(reversed(self.unet.config.block_out_channels))[block_id]
            elif name.startswith("down_blocks"):
                block_id = int(name[len("down_blocks.")])
                hidden_size = self.unet.config.block_out_channels[block_id]

            lora_attn_procs[name] = LoRAAttnProcessor(
                hidden_size=hidden_size,
                cross_attention_dim=cross_attention_dim,
                rank=rank,
            )

        self.unet.set_attn_processor(lora_attn_procs)

    def __call__(self, *args, **kwargs):
        return self.generate(*args, **kwargs)