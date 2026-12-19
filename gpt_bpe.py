import json
import math
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# 1. CONFIGURATION
# ==========================================

torch.manual_seed(1337)
random.seed(1337)

batch_size = 2
block_size = 64

# A longer but still small CPU-friendly experiment.
max_iters = 300
eval_interval = 50
eval_iters = 5

learning_rate = 3e-4
min_learning_rate = 3e-5
warmup_iters = 10

weight_decay = 0.1
grad_clip = 1.0

n_embd = 64
n_head = 2
n_layer = 1
dropout = 0.1

MAX_TRAIN_CONVERSATIONS = 300
MAX_VAL_CONVERSATIONS = 75
DATA_SAMPLE_SEED = 2026

TOKENIZER_PATH = Path("samvaad_tokenizer.json")
TRAIN_PATH = Path("data/samvaad_train.jsonl")
VAL_PATH = Path("data/samvaad_val.jsonl")

CHECKPOINT_PATH = Path("gpt_samvaad_checkpoint_v5.pth")

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)


# ==========================================
# 2. LOAD SAMVAAD TOKENIZER
# ==========================================

if not TOKENIZER_PATH.exists():
    raise FileNotFoundError(f"Tokenizer not found: {TOKENIZER_PATH}")

with TOKENIZER_PATH.open("r", encoding="utf-8") as f:
    tokenizer_data = json.load(f)

merge_rules = tokenizer_data["merges"]
vocab_size = tokenizer_data["vocab_size"]

merges = []

for item in merge_rules:
    left, right = item["pair"]
    new_token = item["new_token"]
    merges.append(((left, right), new_token))

print("\nSamvaad tokenizer loaded!")
print("Merge rules:", len(merges))
print("Vocabulary size:", vocab_size)


# ==========================================
# 3. RECONSTRUCT BPE VOCABULARY
# ==========================================

bpe_vocab = {
    i: bytes([i])
    for i in range(256)
}

for pair, new_token in merges:
    left, right = pair

    if left not in bpe_vocab or right not in bpe_vocab:
        raise ValueError("Invalid BPE merge dependency.")

    bpe_vocab[new_token] = bpe_vocab[left] + bpe_vocab[right]

if len(bpe_vocab) != vocab_size:
    raise ValueError(
        f"Vocabulary mismatch: expected {vocab_size}, "
        f"reconstructed {len(bpe_vocab)}"
    )


# ==========================================
# 4. ENCODING AND DECODING
# ==========================================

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


def tokens_to_bytes(tokens):
    """Convert token IDs back to their original byte sequence."""
    return b"".join(bpe_vocab[token] for token in tokens)


def decode(tokens):
    """Decode tokens for display; invalid UTF-8 is visibly replaced."""
    return tokens_to_bytes(tokens).decode("utf-8", errors="replace")


# ==========================================
# 5. UTF-8-AWARE WINDOW BOUNDARIES
# ==========================================

def find_valid_window_starts(tokens, window_length):
    """
    Return token positions where a complete training window:
      - starts at a UTF-8 character boundary, and
      - ends at a UTF-8 character boundary.

    window_length is block_size + 1 because x and y are shifted by one.
    This prevents random windows from beginning or ending halfway through
    a UTF-8 character whenever a suitable BPE token boundary exists.
    """
    raw_bytes = tokens_to_bytes(tokens)

    # Every UTF-8 character begins with a byte that is not a continuation
    # byte (10xxxxxx). Offset 0 and the final offset are also boundaries.
    valid_byte_offsets = {0, len(raw_bytes)}

    for byte_position, byte_value in enumerate(raw_bytes):
        if (byte_value & 0b11000000) != 0b10000000:
            valid_byte_offsets.add(byte_position)

    # Map token positions to the byte offset at which each token begins.
    token_boundary_offsets = [0]
    running_offset = 0

    for token in tokens:
        running_offset += len(bpe_vocab[token])
        token_boundary_offsets.append(running_offset)

    # A window uses tokens[start : start + window_length].
    # Its ending boundary is token position start + window_length.
    valid_starts = []

    for start in range(0, len(tokens) - window_length + 1):
        end_position = start + window_length

        start_is_valid = (
            token_boundary_offsets[start] in valid_byte_offsets
        )
        end_is_valid = (
            token_boundary_offsets[end_position] in valid_byte_offsets
        )

        if start_is_valid and end_is_valid:
            valid_starts.append(start)

    return valid_starts


# ==========================================
# 6. LOAD AND TOKENIZE CONVERSATIONS
# ==========================================

def load_conversations(path, limit, sample_seed):
    """Select a reproducible random sample and tokenize those conversations."""
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    raw_conversations = []
    malformed = 0

    # Read the full split before sampling, so selection is not limited to
    # the first rows of the JSONL file.
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            try:
                conversation = json.loads(line)

                if (
                    isinstance(conversation, dict)
                    and isinstance(conversation.get("messages"), list)
                ):
                    raw_conversations.append(conversation)
                else:
                    malformed += 1

            except json.JSONDecodeError:
                malformed += 1

    rng = random.Random(sample_seed)
    selected_count = min(limit, len(raw_conversations))
    selected = rng.sample(raw_conversations, selected_count)

    conversations = []
    skipped = malformed
    conversations_without_valid_windows = 0

    for conversation in selected:
        try:
            token_ids = []
            assistant_mask = []

            for message in conversation["messages"]:
                if not isinstance(message, dict):
                    continue

                role = message.get("role")
                content = message.get("content")

                if role not in ("user", "assistant"):
                    continue

                if not isinstance(content, str) or not content.strip():
                    continue

                speaker = "User: " if role == "user" else "Assistant: "

                prefix_tokens = encode(speaker)
                content_tokens = encode(content.strip())
                newline_tokens = encode("\n")

                token_ids.extend(prefix_tokens)
                assistant_mask.extend([False] * len(prefix_tokens))

                token_ids.extend(content_tokens)
                assistant_mask.extend(
                    [role == "assistant"] * len(content_tokens)
                )

                token_ids.extend(newline_tokens)
                assistant_mask.extend([False] * len(newline_tokens))

            if len(token_ids) <= block_size + 1:
                skipped += 1
                continue

            if max(token_ids) >= vocab_size or min(token_ids) < 0:
                raise ValueError("Token ID is outside tokenizer vocabulary.")

            valid_starts = find_valid_window_starts(
                token_ids,
                block_size + 1
            )

            if not valid_starts:
                conversations_without_valid_windows += 1
                skipped += 1
                continue

            conversations.append({
                "tokens": token_ids,
                "mask": assistant_mask,
                "valid_starts": valid_starts
            })

        except (KeyError, TypeError):
            skipped += 1

    print("Available valid conversations:", len(raw_conversations))
    print("Randomly selected for tokenization:", selected_count)
    print("Conversations loaded:", len(conversations))
    print("Conversations skipped:", skipped)
    print(
        "Without a UTF-8-aligned window:",
        conversations_without_valid_windows
    )
    print("Sample seed:", sample_seed)

    return conversations


print("\nLoading Samvaad training data...")

train_conversations = load_conversations(
    TRAIN_PATH,
    MAX_TRAIN_CONVERSATIONS,
    DATA_SAMPLE_SEED
)

print("\nLoading Samvaad validation data...")

val_conversations = load_conversations(
    VAL_PATH,
    MAX_VAL_CONVERSATIONS,
    DATA_SAMPLE_SEED + 1
)

if not train_conversations or not val_conversations:
    raise ValueError("Training or validation data is empty.")

print("\nDataset preparation completed!")


# ==========================================
# 7. ASSISTANT-ONLY, UTF-8-AWARE BATCHES
# ==========================================

def get_batch(split):
    source = (
        train_conversations
        if split == "train"
        else val_conversations
    )

    x_batch = []
    y_batch = []
    mask_batch = []

    attempts = 0

    while len(x_batch) < batch_size:
        attempts += 1

        if attempts > batch_size * 200:
            raise RuntimeError(
                "Could not find enough valid assistant-target windows. "
                "Try increasing the conversation sample size."
            )

        conversation = random.choice(source)

        tokens = conversation["tokens"]
        assistant_mask = conversation["mask"]
        valid_starts = conversation["valid_starts"]

        start = random.choice(valid_starts)
        end = start + block_size + 1

        x = tokens[start:end - 1]
        y = tokens[start + 1:end]

        # The target mask is shifted with y, not x.
        target_mask = assistant_mask[start + 1:end]

        if len(x) != block_size or len(y) != block_size:
            continue

        if not any(target_mask):
            continue

        x_batch.append(x)
        y_batch.append(y)
        mask_batch.append(target_mask)

    x = torch.tensor(x_batch, dtype=torch.long, device=device)
    y = torch.tensor(y_batch, dtype=torch.long, device=device)
    mask = torch.tensor(mask_batch, dtype=torch.bool, device=device)

    return x, y, mask


# ==========================================
# 8. TRANSFORMER ARCHITECTURE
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


# ==========================================
# 9. GPT LANGUAGE MODEL
# ==========================================

class GPTLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)

        self.blocks = nn.Sequential(*[
            Block()
            for _ in range(n_layer)
        ])

        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

        self.apply(self._init_weights)

        # Share the token embedding and output projection weights.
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
        _, sequence_length = idx.shape

        if sequence_length > block_size:
            raise ValueError("Input exceeds block_size.")

        token_embeddings = self.token_embedding_table(idx)

        positions = torch.arange(sequence_length, device=idx.device)
        position_embeddings = self.position_embedding_table(positions)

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
            raise ValueError("Temperature must be greater than zero.")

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
# 10. ASSISTANT-ONLY LOSS
# ==========================================

def calculate_loss(logits, targets, mask):
    losses = F.cross_entropy(
        logits.reshape(-1, vocab_size),
        targets.reshape(-1),
        reduction="none"
    )

    losses = losses.view_as(targets)
    masked_losses = losses * mask.float()

    return masked_losses.sum() / mask.sum().clamp_min(1)


# ==========================================
# 11. INITIALIZE MODEL AND OPTIMIZER
# ==========================================

model = GPTLanguageModel().to(device)

total_params = sum(
    parameter.numel()
    for parameter in model.parameters()
)

print("\nModel initialized!")
print(f"Parameters: {total_params / 1e6:.3f} Million")

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate,
    weight_decay=weight_decay
)


# ==========================================
# 12. LEARNING-RATE SCHEDULER
# ==========================================

def get_lr(iteration):
    if iteration < warmup_iters:
        return learning_rate * (iteration + 1) / warmup_iters

    if iteration >= max_iters:
        return min_learning_rate

    ratio = (
        iteration - warmup_iters
    ) / (
        max_iters - warmup_iters
    )

    coefficient = 0.5 * (1.0 + math.cos(math.pi * ratio))

    return min_learning_rate + coefficient * (
        learning_rate - min_learning_rate
    )


# ==========================================
# 13. EVALUATION
# ==========================================

@torch.no_grad()
def estimate_loss():
    model.eval()
    results = {}

    for split in ("train", "val"):
        losses = []

        for _ in range(eval_iters):
            x, y, mask = get_batch(split)
            logits = model(x)
            loss = calculate_loss(logits, y, mask)
            losses.append(loss.item())

        results[split] = sum(losses) / len(losses)

    model.train()
    return results


# ==========================================
# 14. SAVE CHECKPOINT SAFELY
# ==========================================

def save_checkpoint(validation_loss):
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": {
            "block_size": block_size,
            "n_embd": n_embd,
            "n_head": n_head,
            "n_layer": n_layer,
            "dropout": dropout,
            "vocab_size": vocab_size
        },
        "best_val_loss": validation_loss,
        "merges": merge_rules,
        "experiment": "Samvaad GPT v5 - UTF-8-aware training windows"
    }

    temporary_path = CHECKPOINT_PATH.with_suffix(".tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(CHECKPOINT_PATH)


# ==========================================
# 15. TRAINING
# ==========================================

print("\nStarting Samvaad GPT v5 training...")
print("Assistant-only loss masking: ENABLED")
print("UTF-8-aware training windows: ENABLED")
print("Training conversations:", len(train_conversations))
print("Validation conversations:", len(val_conversations))
print("Training iterations:", max_iters)
print("Checkpoint:", CHECKPOINT_PATH)

best_val_loss = float("inf")

for iteration in range(max_iters):
    current_lr = get_lr(iteration)

    for group in optimizer.param_groups:
        group["lr"] = current_lr

    if (
        iteration % eval_interval == 0
        or iteration == max_iters - 1
    ):
        losses = estimate_loss()

        print(
            f"Step {iteration}: "
            f"Train loss {losses['train']:.4f}, "
            f"Val loss {losses['val']:.4f}, "
            f"LR {current_lr:.6f}"
        )

        if losses["val"] < best_val_loss:
            best_val_loss = losses["val"]
            save_checkpoint(best_val_loss)
            print("Best v5 checkpoint saved!")

    x, y, mask = get_batch("train")
    logits = model(x)
    loss = calculate_loss(logits, y, mask)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        grad_clip
    )

    optimizer.step()


# ==========================================
# 16. LOAD BEST V5 CHECKPOINT
# ==========================================

print("\nTraining completed!")

if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(
        "No v5 checkpoint was saved. Check the training output."
    )

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Best v5 checkpoint loaded!")
print("Best validation loss:", checkpoint["best_val_loss"])


# ==========================================
# 17. GENERATE AND DIAGNOSE SAMPLE RESPONSES
# ==========================================

print("\nTesting generated responses...")

prompts = [
    "User: Hello, how are you?\nAssistant: ",
    "User: नमस्ते, आप कैसे हैं?\nAssistant: ",
    "User: Python क्या है?\nAssistant: "
]

for prompt in prompts:
    prompt_tokens = encode(prompt)

    context = torch.tensor(
        [prompt_tokens],
        dtype=torch.long,
        device=device
    )

    generated = model.generate(
        context,
        max_new_tokens=60,
        temperature=0.8,
        top_k=40
    )

    generated_tokens = generated[0].tolist()
    continuation_tokens = generated_tokens[len(prompt_tokens):]

    continuation_bytes = tokens_to_bytes(continuation_tokens)

    print("\nPrompt:", prompt)
    print("-" * 55)
    print(decode(generated_tokens))

    try:
        continuation_bytes.decode("utf-8", errors="strict")
        print("Generated continuation UTF-8 valid: YES")

    except UnicodeDecodeError as error:
        print("Generated continuation UTF-8 valid: NO")
        print("UTF-8 issue:", error.reason)
        print("Error byte position:", error.start)

        if (
            error.reason == "unexpected end of data"
            and error.end == len(continuation_bytes)
        ):
            print(
                "Diagnosis: Generation may have stopped in the middle "
                "of a multi-byte character."
            )
        else:
            print("Diagnosis: Invalid UTF-8 sequence generated.")


print("\nSamvaad GPT v5 experiment completed!")
print("Previous v4 checkpoint was not modified.")
