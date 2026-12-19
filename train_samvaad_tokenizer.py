
import json
from collections import Counter
from pathlib import Path


# =====================================
# CONFIGURATION
# =====================================

INPUT_FILE = Path("data/samvaad_train.jsonl")
OUTPUT_FILE = Path("samvaad_tokenizer.json")

MAX_MERGES = 2000
MIN_FREQUENCY = 2


# =====================================
# LOAD TRAINING CONVERSATIONS
# =====================================

print("Loading Samvaad training data...")

texts = []

with INPUT_FILE.open("r", encoding="utf-8") as file:
    for line in file:
        conversation = json.loads(line)

        for message in conversation["messages"]:
            if message["role"] in ["user", "assistant"]:
                texts.append(
                    message["role"] + ": " + message["content"]
                )

corpus = "\n".join(texts)

print("Total messages:", len(texts))
print("Corpus characters:", len(corpus))

# Convert text into UTF-8 byte tokens
tokens = list(corpus.encode("utf-8"))

print("UTF-8 bytes:", len(tokens))
print("Initial vocabulary size: 256")


# =====================================
# TRAIN BYTE-LEVEL BPE
# =====================================

merges = []
vocab = {
    i: bytes([i])
    for i in range(256)
}

print("\nStarting BPE training...")

for step in range(MAX_MERGES):

    # Count adjacent token pairs
    pair_counts = Counter(
        zip(tokens, tokens[1:])
    )

    if not pair_counts:
        break

    best_pair, frequency = pair_counts.most_common(1)[0]

    # Stop if frequency is too low
    if frequency < MIN_FREQUENCY:
        print("Minimum frequency reached.")
        break

    left, right = best_pair

    new_token = len(vocab)

    # Create merged token
    vocab[new_token] = vocab[left] + vocab[right]

    # Replace occurrences of the best pair
    new_tokens = []
    i = 0

    while i < len(tokens):

        if (
            i + 1 < len(tokens)
            and tokens[i] == left
            and tokens[i + 1] == right
        ):
            new_tokens.append(new_token)
            i += 2

        else:
            new_tokens.append(tokens[i])
            i += 1

    tokens = new_tokens

    merges.append({
        "pair": [left, right],
        "new_token": new_token,
        "frequency": frequency
    })

    if (step + 1) % 100 == 0:
        print(
            f"Merges: {step + 1}/{MAX_MERGES} | "
            f"Frequency: {frequency} | "
            f"Remaining tokens: {len(tokens)}"
        )


# =====================================
# SAVE TOKENIZER
# =====================================

tokenizer_data = {
    "type": "byte_level_bpe",
    "description": "Samvaad-Hi multilingual tokenizer",
    "base_vocab_size": 256,
    "num_merges": len(merges),
    "vocab_size": len(vocab),
    "merges": merges
}

with OUTPUT_FILE.open("w", encoding="utf-8") as file:
    json.dump(
        tokenizer_data,
        file,
        ensure_ascii=False,
        indent=2
    )


# =====================================
# FINAL REPORT
# =====================================

print("\n" + "=" * 45)
print("TOKENIZER TRAINING COMPLETED")
print("=" * 45)

print("Initial vocabulary: 256")
print("Merges learned:", len(merges))
print("Final vocabulary size:", len(vocab))
print("Remaining corpus tokens:", len(tokens))
print("Saved file:", OUTPUT_FILE)
