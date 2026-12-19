
import json
import torch
import torch.nn as nn
from torch.nn import functional as F

# ==========================================
# 1. CONFIGURATION
# ==========================================

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", device)

# ==========================================
# 2. LOAD CHECKPOINT
# ==========================================

checkpoint = torch.load(
    "gpt_bpe_checkpoint.pth",
    map_location=device,
    weights_only=True
)

config = checkpoint["config"]

block_size = config["block_size"]
n_embd = config["n_embd"]
n_head = config["n_head"]
n_layer = config["n_layer"]
dropout = config["dropout"]
vocab_size = config["vocab_size"]

print("Checkpoint loaded successfully!")
print("Vocabulary size:", vocab_size)

# ==========================================
# 3. LOAD BPE TOKENIZER
# ==========================================

merge_rules = checkpoint["merges"]

merges = {}

for pair, new_token in merge_rules:
    merges[tuple(pair)] = new_token


def merge_pair(tokens, pair, new_token):
    result = []
    i = 0

    while i < len(tokens):
        if (
            i < len(tokens) - 1
            and tokens[i] == pair[0]
            and tokens[i + 1] == pair[1]
        ):
            result.append(new_token)
            i += 2
        else:
            result.append(tokens[i])
            i += 1

    return result


def encode(text):
    tokens = list(text.encode("utf-8"))

    for pair, new_token in merges.items():
        tokens = merge_pair(tokens, pair, new_token)

    return tokens


def build_vocab():
    vocab = {
        i: bytes([i])
        for i in range(256)
    }

    for pair, new_token in merges.items():
        vocab[new_token] = (
            vocab[pair[0]] + vocab[pair[1]]
        )

    return vocab


bpe_vocab = build_vocab()


def decode(tokens):
    byte_data = b"".join(
        bpe_vocab[token]
        for token in tokens
    )

    return byte_data.decode(
        "utf-8",
        errors="replace"
    )


print("BPE tokenizer loaded successfully!")

# ==========================================
# 4. TRANSFORMER ARCHITECTURE
# ==========================================

class Head(nn.Module):

    def __init__(self, head_size):
        super().__init__()

        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size))
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape

        key = self.key(x)
        query = self.query(x)

        weights = (
            query @ key.transpose(-2, -1)
        ) * (key.shape[-1] ** -0.5)

        weights = weights.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        weights = F.softmax(weights, dim=-1)
        weights = self.dropout(weights)

        value = self.value(x)

        return weights @ value


class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads, head_size):
        super().__init__()

        self.heads = nn.ModuleList([
            Head(head_size)
            for _ in range(num_heads)
        ])

        self.proj = nn.Linear(
            num_heads * head_size,
            n_embd
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat(
            [head(x) for head in self.heads],
            dim=-1
        )

        out = self.proj(out)
        return self.dropout(out)


class FeedForward(nn.Module):

    def __init__(self, n_embd):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):

    def __init__(self, n_embd, n_head):
        super().__init__()

        head_size = n_embd // n_head

        self.sa = MultiHeadAttention(
            n_head,
            head_size
        )

        self.ffwd = FeedForward(n_embd)

        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


# ==========================================
# 5. GPT LANGUAGE MODEL
# ==========================================

class GPTLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.token_embedding_table = nn.Embedding(
            vocab_size,
            n_embd
        )

        self.position_embedding_table = nn.Embedding(
            block_size,
            n_embd
        )

        self.blocks = nn.Sequential(*[
            Block(n_embd, n_head)
            for _ in range(n_layer)
        ])

        self.ln_f = nn.LayerNorm(n_embd)

        self.lm_head = nn.Linear(
            n_embd,
            vocab_size
        )

    def forward(self, idx):
        B, T = idx.shape

        token_embeddings = self.token_embedding_table(idx)

        position_embeddings = self.position_embedding_table(
            torch.arange(T, device=idx.device)
        )

        x = token_embeddings + position_embeddings

        x = self.blocks(x)
        x = self.ln_f(x)

        logits = self.lm_head(x)

        return logits

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0):
        for _ in range(max_new_tokens):

            idx_cond = idx[:, -block_size:]

            logits = self(idx_cond)

            logits = logits[:, -1, :]

            logits = logits / max(temperature, 0.01)

            probs = F.softmax(logits, dim=-1)

            idx_next = torch.multinomial(
                probs,
                num_samples=1
            )

            idx = torch.cat(
                (idx, idx_next),
                dim=1
            )

        return idx


# ==========================================
# 6. LOAD TRAINED MODEL
# ==========================================

model = GPTLanguageModel().to(device)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Trained GPT model loaded successfully!")

# ==========================================
# 7. TEXT GENERATION
# ==========================================

print("\n========== NANO GPT TEXT GENERATOR ==========")

while True:

    prompt = input("\nEnter your prompt (or type exit): ")

    if prompt.lower().strip() == "exit":
        print("Exiting Nano GPT...")
        break

    if not prompt.strip():
        print("Please enter a prompt.")
        continue

    input_tokens = encode(prompt)

    if len(input_tokens) == 0:
        print("Prompt could not be tokenized.")
        continue

    context = torch.tensor(
        [input_tokens],
        dtype=torch.long,
        device=device
    )

    with torch.no_grad():
        generated_tokens = model.generate(
            context,
            max_new_tokens=150,
            temperature=0.8
        )

    generated_text = decode(
        generated_tokens[0].tolist()
    )

    print("\n========== GENERATED OUTPUT ==========")
    print(generated_text)
    print("======================================")
