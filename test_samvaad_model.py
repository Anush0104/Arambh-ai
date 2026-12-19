import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# 1. LOAD CHECKPOINT
# ==========================================

CHECKPOINT_PATH = Path("gpt_samvaad_checkpoint_v4.pth")
TOKENIZER_PATH = Path("samvaad_tokenizer.json")

if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(f"GPT checkpoint not found: {CHECKPOINT_PATH}")

if not TOKENIZER_PATH.exists():
    raise FileNotFoundError(f"Tokenizer file not found: {TOKENIZER_PATH}")

device = "cuda" if torch.cuda.is_available() else "cpu"

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=False
)

config = checkpoint["config"]

block_size = config["block_size"]
n_embd = config["n_embd"]
n_head = config["n_head"]
n_layer = config["n_layer"]
dropout = config["dropout"]
vocab_size = config["vocab_size"]

print("Checkpoint loaded!")
print("Device:", device)
print("Best validation loss:", checkpoint["best_val_loss"])
print("Model configuration:", config)


# ==========================================
# 2. LOAD TOKENIZER
# ==========================================

with TOKENIZER_PATH.open("r", encoding="utf-8") as f:
    tokenizer_data = json.load(f)

merges = []

for item in tokenizer_data["merges"]:
    left, right = item["pair"]
    new_token = item["new_token"]
    merges.append(((left, right), new_token))

# Verify the complete merge rules, not just the number of merges.
checkpoint_merges = [
    ((item["pair"][0], item["pair"][1]), item["new_token"])
    for item in checkpoint["merges"]
]

if merges != checkpoint_merges:
    raise ValueError(
        "Checkpoint and tokenizer merge rules do not match!"
    )

if tokenizer_data["vocab_size"] != vocab_size:
    raise ValueError(
        "Checkpoint and tokenizer vocabulary sizes do not match!"
    )

bpe_vocab = {
    i: bytes([i])
    for i in range(256)
}

for pair, new_token in merges:
    left, right = pair

    if left not in bpe_vocab or right not in bpe_vocab:
        raise ValueError("Invalid BPE merge dependency.")

    bpe_vocab[new_token] = (
        bpe_vocab[left] + bpe_vocab[right]
    )

if len(bpe_vocab) != vocab_size:
    raise ValueError(
        f"Tokenizer vocabulary size mismatch: expected {vocab_size}, "
        f"reconstructed {len(bpe_vocab)}"
    )


def encode(text):
    """Encode text into byte-level BPE token IDs."""
    tokens = list(text.encode("utf-8"))

    for pair, new_token in merges:
        result = []
        i = 0

        while i < len(tokens):
            if (
                i + 1 < len(tokens)
                and tokens[i] == pair[0]
                and tokens[i + 1] == pair[1]
            ):
                result.append(new_token)
                i += 2
            else:
                result.append(tokens[i])
                i += 1

        tokens = result

    return tokens


def decode(tokens):
    """Decode token IDs, replacing invalid UTF-8 sequences visibly."""
    raw_bytes = b"".join(
        bpe_vocab[token]
        for token in tokens
    )

    return raw_bytes.decode("utf-8", errors="replace")


print("\nTokenizer loaded successfully!")
print("Merge rules verified:", len(merges))
print("Vocabulary size verified:", len(bpe_vocab))


# ==========================================
# 3. MODEL ARCHITECTURE
# ==========================================

class Head(nn.Module):

    def __init__(self, head_size):
        super().__init__()

        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        self.dropout = dropout

    def forward(self, x):
        key = self.key(x)
        query = self.query(x)
        value = self.value(x)

        return F.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True
        )


class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads, head_size):
        super().__init__()

        self.heads = nn.ModuleList([
            Head(head_size)
            for _ in range(num_heads)
        ])

        self.proj = nn.Linear(num_heads * head_size, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat(
            [head(x) for head in self.heads],
            dim=-1
        )

        return self.dropout(self.proj(out))


class FeedForward(nn.Module):

    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):

    def __init__(self):
        super().__init__()

        head_size = n_embd // n_head

        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward()

        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPTLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.token_embedding_table = nn.Embedding(
            vocab_size, n_embd
        )

        self.position_embedding_table = nn.Embedding(
            block_size, n_embd
        )

        self.blocks = nn.Sequential(*[
            Block() for _ in range(n_layer)
        ])

        self.ln_f = nn.LayerNorm(n_embd)

        self.lm_head = nn.Linear(
            n_embd, vocab_size, bias=False
        )

        self.apply(self._init_weights)

        # Weight tying: input embeddings and output projection share weights.
        self.lm_head.weight = self.token_embedding_table.weight

        for name, parameter in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(
                    parameter,
                    mean=0.0,
                    std=0.02 / math.sqrt(2 * n_layer)
                )

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx):
        _, T = idx.shape

        if T > block_size:
            raise ValueError("Input exceeds block_size.")

        token_embeddings = self.token_embedding_table(idx)

        positions = torch.arange(T, device=idx.device)

        position_embeddings = self.position_embedding_table(
            positions
        )

        x = token_embeddings + position_embeddings
        x = self.blocks(x)
        x = self.ln_f(x)

        return self.lm_head(x)

    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens,
        temperature=0.8,
        top_k=40
    ):
        if temperature <= 0:
            raise ValueError("temperature must be greater than zero.")

        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]

            logits = self(idx_cond)
            logits = logits[:, -1, :]
            logits = logits / temperature

            if top_k is not None:
                values, _ = torch.topk(
                    logits,
                    min(top_k, logits.size(-1))
                )

                threshold = values[:, [-1]]

                logits = logits.masked_fill(
                    logits < threshold,
                    float("-inf")
                )

            probabilities = F.softmax(logits, dim=-1)

            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            idx = torch.cat((idx, next_token), dim=1)

        return idx


# ==========================================
# 4. LOAD TRAINED MODEL
# ==========================================

model = GPTLanguageModel().to(device)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("\nModel loaded successfully!")
print("Training skipped. Existing checkpoint reused.")


# ==========================================
# 5. GENERATE RESPONSES AND CHECK UTF-8
# ==========================================

def check_utf8(raw_bytes):
    """Report whether generated bytes form valid UTF-8."""
    try:
        raw_bytes.decode("utf-8", errors="strict")
        print("Strict UTF-8 valid: YES")
        print("UTF-8 issue: None")

    except UnicodeDecodeError as error:
        print("Strict UTF-8 valid: NO")
        print("UTF-8 issue:", error.reason)
        print("Error byte position:", error.start)

        if (
            error.reason == "unexpected end of data"
            and error.end == len(raw_bytes)
        ):
            print("Diagnosis: Output may have ended mid-character.")
        else:
            print("Diagnosis: Invalid UTF-8 sequence detected.")


prompts = [
    "User: Hello, how are you?\nAssistant: ",
    "User: नमस्ते, आप कैसे हैं?\nAssistant: ",
    "User: Python क्या है?\nAssistant: "
]

print("\nGENERATED RESPONSES")
print("=" * 55)

for prompt in prompts:
    context_tokens = encode(prompt)

    context = torch.tensor(
        [context_tokens],
        dtype=torch.long,
        device=device
    )

    if context.size(1) > block_size:
        raise ValueError(
            f"Prompt exceeds model context length ({block_size} tokens)."
        )

    generated = model.generate(
        context,
        max_new_tokens=60,
        temperature=0.8,
        top_k=40
    )

    generated_ids = generated[0].tolist()

    # Inspect only newly generated tokens, not the prompt.
    continuation_ids = generated_ids[len(context_tokens):]

    continuation_bytes = b"".join(
        bpe_vocab[token]
        for token in continuation_ids
    )

    output = decode(generated_ids)

    print("\nPrompt:", prompt)
    print("-" * 55)
    print(output)

    print("\nGeneration diagnostics:")
    print("Generated tokens:", len(continuation_ids))
    print(
        "Replacement characters in decoded output:",
        output.count("\ufffd")
    )

    check_utf8(continuation_bytes)
    print("-" * 55)

print("\nCheckpoint testing completed!")
