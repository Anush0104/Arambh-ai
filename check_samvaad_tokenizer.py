
import json
from pathlib import Path


# ==========================================
# 1. LOAD SAMVAAD TOKENIZER
# ==========================================

TOKENIZER_PATH = Path("samvaad_tokenizer.json")

with open(TOKENIZER_PATH, "r", encoding="utf-8") as f:
    tokenizer = json.load(f)

merges = tokenizer["merges"]

vocab = {
    i: bytes([i])
    for i in range(256)
}

# Reconstruct vocabulary from learned merges
for merge in merges:
    left, right = merge["pair"]
    new_token = merge["new_token"]

    vocab[new_token] = vocab[left] + vocab[right]


# ==========================================
# 2. ENCODING
# ==========================================

def encode(text):
    tokens = list(text.encode("utf-8"))

    for merge in merges:
        left, right = merge["pair"]
        new_token = merge["new_token"]

        result = []
        i = 0

        while i < len(tokens):
            if (
                i + 1 < len(tokens)
                and tokens[i] == left
                and tokens[i + 1] == right
            ):
                result.append(new_token)
                i += 2
            else:
                result.append(tokens[i])
                i += 1

        tokens = result

    return tokens


# ==========================================
# 3. DECODING
# ==========================================

def decode(tokens):
    raw_bytes = b"".join(vocab[token] for token in tokens)
    return raw_bytes.decode("utf-8")


# ==========================================
# 4. LOAD CONVERSATIONS
# ==========================================

def load_conversations(path, limit=100):
    conversations = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            conversations.append(json.loads(line))

            if len(conversations) >= limit:
                break

    return conversations


# ==========================================
# 5. EVALUATE DATASET
# ==========================================

def evaluate(path, label, limit=100):

    conversations = load_conversations(path, limit)

    total_bytes = 0
    total_tokens = 0
    passed = 0
    failed = 0

    language_stats = {
        "Hindi (Devanagari)": [0, 0],
        "English/Latin": [0, 0],
        "Mixed Hindi-English": [0, 0],
        "Other": [0, 0]
    }

    print(f"\n--- {label} ---")

    for conversation in conversations:

        messages = conversation["messages"]

        text = "\n".join(
            message["role"] + ": " + message["content"]
            for message in messages
        )

        tokens = encode(text)

        byte_count = len(text.encode("utf-8"))
        token_count = len(tokens)

        total_bytes += byte_count
        total_tokens += token_count

        if decode(tokens) == text:
            passed += 1
        else:
            failed += 1

        # Rough language classification
        devanagari = sum(
            "\u0900" <= char <= "\u097f"
            for char in text
        )

        latin = sum(
            char.isascii() and char.isalpha()
            for char in text
        )

        if devanagari > 0 and latin > 0:
            category = "Mixed Hindi-English"
        elif devanagari > 0:
            category = "Hindi (Devanagari)"
        elif latin > 0:
            category = "English/Latin"
        else:
            category = "Other"

        language_stats[category][0] += byte_count
        language_stats[category][1] += token_count

    reduction = (
        (1 - total_tokens / total_bytes) * 100
        if total_bytes else 0
    )

    print("Conversations tested:", len(conversations))
    print("UTF-8 bytes:", total_bytes)
    print("BPE tokens:", total_tokens)
    print(
        "Average bytes per token:",
        round(total_bytes / total_tokens, 2)
        if total_tokens else 0
    )
    print("Token reduction:", round(reduction, 2), "%")
    print("Round-trip passed:", passed, "/", len(conversations))
    print("Round-trip failed:", failed)

    print("\nLanguage-wise token statistics:")

    for language, stats in language_stats.items():

        byte_count, token_count = stats

        if byte_count == 0:
            continue

        reduction = (1 - token_count / byte_count) * 100

        print(f"\n{language}")
        print("UTF-8 bytes:", byte_count)
        print("BPE tokens:", token_count)
        print("Bytes per token:", round(byte_count / token_count, 2))
        print("Token reduction:", round(reduction, 2), "%")


# ==========================================
# 6. RUN EVALUATION
# ==========================================

print("=" * 45)
print("SAMVAAD TOKENIZER EVALUATION")
print("=" * 45)

print("Tokenizer file:", TOKENIZER_PATH)
print("Vocabulary size:", tokenizer["vocab_size"])
print("Merge rules:", len(merges))

evaluate(
    "data/samvaad_train.jsonl",
    "TRAINING DATA",
    limit=100
)

evaluate(
    "data/samvaad_val.jsonl",
    "VALIDATION DATA",
    limit=100
)
