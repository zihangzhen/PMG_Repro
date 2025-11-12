import torch
import torch.nn as nn
from transformers import LlamaForCausalLM, LlamaTokenizer


class PrefixEncoder(nn.Module):
    """Prefix encoder for generating prefix key-value pairs"""

    def __init__(self, num_hidden_layers, hidden_size, pre_seq_len, prefix_projection=False, prefix_hidden_size=4096):
        super().__init__()
        self.prefix_projection = prefix_projection
        if self.prefix_projection:
            # Use two-layer MLP for prefix encoding
            self.embedding = nn.Embedding(pre_seq_len, hidden_size)
            self.trans = nn.Sequential(
                nn.Linear(hidden_size, prefix_hidden_size),
                nn.Tanh(),
                nn.Linear(prefix_hidden_size, num_hidden_layers * 2 * hidden_size)
            )
        else:
            self.embedding = nn.Embedding(pre_seq_len, num_hidden_layers * 2 * hidden_size)

    def forward(self, prefix: torch.Tensor):
        if self.prefix_projection:
            prefix_tokens = self.embedding(prefix)
            past_key_values = self.trans(prefix_tokens)
        else:
            past_key_values = self.embedding(prefix)
        return past_key_values


class InferenceModel(nn.Module):
    """Inference model that maps LLaMA output to Stable Diffusion hidden state space"""

    def __init__(self, layer_num, num_image_prompt, num_prefix_prompt, emb_dim, sd_hidden_state_dim):
        super().__init__()
        self.layer_num = layer_num
        self.num_image_prompt = num_image_prompt
        self.num_prefix_prompt = num_prefix_prompt
        self.emb_dim = emb_dim

        # Mapping layer: map LLaMA embeddings to SD hidden state dimension
        self.mapping_layer = nn.Linear(emb_dim, sd_hidden_state_dim)

        # Trainable image prompts
        self.trainable_prompt = nn.Parameter(torch.randn((1, num_image_prompt, emb_dim), requires_grad=True))

        # Prefix tokens and encoder
        self.prefix_tokens = torch.arange(num_prefix_prompt).long()
        self.prefix_encoder = PrefixEncoder(layer_num, 4096, num_prefix_prompt)

    def forward(self, llama_model, token, token_len, tokenizer):
        """
        Forward pass

        Args:
            llama_model: LLaMA model
            token: Input token sequence
            token_len: Token length for each sample
            tokenizer: Tokenizer

        Returns:
            encoder_hidden_states: Encoded hidden states
        """
        bsz = token.shape[0]

        # Create attention mask
        attention_mask = token != tokenizer.pad_token_id

        # Get token embeddings
        emb = llama_model.model.embed_tokens(token)

        # Insert trainable image prompts at specified positions
        for i in range(bsz):
            l = token_len[i].item()
            emb[i, l:l+self.num_image_prompt] = self.trainable_prompt
            attention_mask[i, l:l+self.num_image_prompt] = 1

        # Extend attention mask to include prefix prompts
        attention_mask = torch.concat([
            torch.ones((bsz, self.num_prefix_prompt), device=attention_mask.device),
            attention_mask
        ], dim=1)

        # Generate prefix key-value pairs
        num_head = llama_model.model.layers[0].self_attn.num_heads
        prefix_tokens = self.prefix_tokens.unsqueeze(0).expand(bsz, -1).to(token.device)
        past_key_values = self.prefix_encoder(prefix_tokens)  # [bsz, num_prefix_prompt, layer_num * 2 * hidden_size]

        # Reshape past_key_values to match transformer format
        past_key_values = past_key_values.view(
            bsz, self.num_prefix_prompt, self.layer_num, 2, num_head, -1
        )  # [bsz, num_prefix_prompt, layer_num, 2, num_head, head_dim]

        past_key_values = past_key_values.permute(2, 3, 0, 4, 1, 5)  # [layer_num, 2, bsz, num_head, num_prefix_prompt, head_dim]

        # Convert single tensor to tuple of key-value pair tuples
        past_key_values = tuple(
            (
                past_key_values[i, 0],
                past_key_values[i, 1]
            )
            for i in range(self.layer_num)
        )

        # Forward pass through LLaMA model
        outputs = llama_model.model.forward(
            inputs_embeds=emb,
            output_hidden_states=True,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
        )

        # Extract hidden states corresponding to image prompts
        encoder_hidden_states = []
        for i in range(bsz):
            l = token_len[i].item()
            encoder_hidden_states.append(outputs.last_hidden_state[i, l:l+self.num_image_prompt])

        # Map to SD hidden state dimension
        encoder_hidden_states = self.mapping_layer(torch.stack(encoder_hidden_states))

        return encoder_hidden_states


def load_llama_model(model_path, weight_dtype):
    """Load LLaMA model and tokenizer"""
    tokenizer = LlamaTokenizer.from_pretrained(model_path)
    tokenizer.pad_token = tokenizer.eos_token

    model = LlamaForCausalLM.from_pretrained(model_path).to(weight_dtype)
    model.requires_grad_(False)

    return model, tokenizer


def create_inference_model(llama_model, num_image_prompt, num_prefix_prompt, weight_dtype):
    """Create inference model"""
    layer_num = len(llama_model.model.layers)
    emb_dim = 4096  # LLaMA embedding dimension
    sd_hidden_state_dim = 768  # Stable Diffusion hidden state dimension

    model = InferenceModel(
        layer_num=layer_num,
        num_image_prompt=num_image_prompt,
        num_prefix_prompt=num_prefix_prompt,
        emb_dim=emb_dim,
        sd_hidden_state_dim=sd_hidden_state_dim
    )

    model.to(dtype=weight_dtype)

    return model