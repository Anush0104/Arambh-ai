
import json
from pathlib import Path


# ==========================================
# CONFIGURATION
# ==========================================

TRAIN_PATH = Path("data/samvaad_train.jsonl")
VAL_PATH = Path("data/samvaad_val.jsonl")
TOKENIZER_PATH = Path("samvaad_tokenizer.json")

OUTPUT_TRAIN = Path("data/gpt_train.json")
OUTPUT_VAL = Path("data/gpt_val.json")

MAX_TRAIN_CONVERSATIONS = 500
MAX_VAL_CONVERSATIONS = 100


# ==========================================
# LOAD TOKENIZER
# ==========================================

print("Loading Samvaad tokenizer...")

with TOKENIZER_PATH.open("r", encoding="utf-8") as f:
    tokenizer = json.load(f)

merges = tokenizer["merges"]

vocab = {
    i: bytes([i])
    for i in range(256)
}

for merge in merges:
    left, right = merge["pair"]
    new_token = merge["new_token"]
    vocab[new_token] = vocab[left] + vocab[right]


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
# LOAD AND FORMAT CONVERSATIONS
# ==========================================

def prepare_file(input_path, output_path, limit, label):

    print(f"\nPreparing {label}...")

    if not input_path.exists():
        raise FileNotFoundError(f"Missing file: {input_path}")

    prepared = []
    skipped = 0

    with input_path.open("r", encoding="utf-8") as f:

        for line in f:

            if len(prepared) >= limit:
                break

            if not line.strip():
                skipped += 1
                continue

            try:
                conversation = json.loads(line)
                messages = conversation["messages"]

                if not isinstance(messages, list) or not messages:
                    skipped += 1
                    continue

                parts = []

                for message in messages:

                    role = message.get("role")
                    content = message.get("content")

                    if role not in ("user", "assistant"):
                        continue

                    if not isinstance(content, str) or not content.strip():
                        continue

                    speaker = (
                        "User" if role == "user"
                        else "Assistant"
                    )

                    parts.append(f"{speaker}: {content.strip()}")

                if not parts:
                    skipped += 1
                    continue

                text = "\n".join(parts)

                token_ids = encode(text)

                if not token_ids:
                    skipped += 1
                    continue

                prepared.append({
                    "text": text,
                    "tokens": token_ids
                })

            except (json.JSONDecodeError, KeyError, TypeError):
                skipped += 1

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(prepared, f, ensure_ascii=False)

    total_tokens = sum(len(item["tokens"]) for item in prepared)

    print("Conversations prepared:", len(prepared))
    print("Invalid/empty conversations skipped:", skipped)
    print("Total tokens:", total_tokens)
    print("Average tokens per conversation:",
          round(total_tokens / len(prepared), 2)
          if prepared else 0)
    print("Saved:", output_path)

    return prepared


# ==========================================
# RUN PREPARATION
# ==========================================

print("\n====================================")
print("SAMVAAD GPT DATA PREPARATION")
print("====================================")

print("Tokenizer vocabulary:", tokenizer["vocab_size"])

train_data = prepare_file(
    TRAIN_PATH,
    OUTPUT_TRAIN,
    MAX_TRAIN_CONVERSATIONS,
    "TRAINING DATA"
)

val_data = prepare_file(
    VAL_PATH,
    OUTPUT_VAL,
    MAX_VAL_CONVERSATIONS,
    "VALIDATION DATA"
)

print("\n====================================")
print("PREPARATION COMPLETED")
print("====================================")

print("Training conversations:", len(train_data))
print("Validation conversations:", len(val_data))

if train_data:
    print("\nSample formatted conversation:")
    print(train_data[0]["text"][:700])

print("\nNext: GPT training pipeline.")
