
import json

# ==========================================
# Nano-ChatGPT: BPE Tokenizer
# ==========================================

# 1. Read training data
with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()

print("Dataset loaded successfully!")
print("Dataset length:", len(text))


# 2. Convert text into UTF-8 bytes
tokens = list(text.encode("utf-8"))

print("\nInitial tokens:", tokens[:30])
print("Initial vocabulary size:", len(set(tokens)))


# 3. Count consecutive token pairs
def get_pair_counts(tokens):
    pair_counts = {}

    for pair in zip(tokens, tokens[1:]):
        pair_counts[pair] = pair_counts.get(pair, 0) + 1

    return pair_counts


# 4. Merge the most frequent pair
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


# 5. Train BPE
def train_bpe(text, num_merges=500):
    tokens = list(text.encode("utf-8"))
    merges = {}

    for i in range(num_merges):
        pair_counts = get_pair_counts(tokens)

        if not pair_counts:
            break

        best_pair = max(pair_counts, key=pair_counts.get)
        new_token = 256 + i

        tokens = merge_pair(tokens, best_pair, new_token)
        merges[best_pair] = new_token

        if i % 100 == 0:
            print(f"Merge {i}: {best_pair} -> {new_token}")

    return merges


# 6. Encoding
def encode(text, merges):
    tokens = list(text.encode("utf-8"))

    for pair, new_token in merges.items():
        tokens = merge_pair(tokens, pair, new_token)

    return tokens


# 7. Decoding
def decode(tokens, merges):
    vocab = {i: bytes([i]) for i in range(256)}

    for pair, new_token in merges.items():
        vocab[new_token] = vocab[pair[0]] + vocab[pair[1]]

    byte_data = b"".join(vocab[token] for token in tokens)

    return byte_data.decode("utf-8", errors="replace")


# 8. Save tokenizer
def save_tokenizer(merges, filename="bpe_tokenizer.json"):
    tokenizer_data = {
        "num_merges": len(merges),
        "merges": [
            [list(pair), new_token]
            for pair, new_token in merges.items()
        ]
    }

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(tokenizer_data, f, indent=4)

    print("\nBPE tokenizer saved successfully!")


# 9. Load tokenizer
def load_tokenizer(filename="bpe_tokenizer.json"):
    with open(filename, "r", encoding="utf-8") as f:
        tokenizer_data = json.load(f)

    merges = {}

    for pair, new_token in tokenizer_data["merges"]:
        merges[tuple(pair)] = new_token

    print("BPE tokenizer loaded successfully!")

    return merges


# 10. Main execution
if __name__ == "__main__":

    print("\nStarting BPE training...")

    merges = train_bpe(text, num_merges=500)

    print("\nBPE training completed!")
    print("Total merges:", len(merges))
    print("Vocabulary size:", 256 + len(merges))

    # Test original tokenizer
    sample_text = "Hello, my name is Nano GPT!"

    original_tokens = encode(sample_text, merges)
    original_decoded = decode(original_tokens, merges)

    print("\nOriginal text:", sample_text)
    print("Encoded tokens:", original_tokens)
    print("Decoded text:", original_decoded)

    assert original_decoded == sample_text

    print("\nTokenizer test passed!")

    # Save tokenizer
    save_tokenizer(merges)

    # Load tokenizer
    loaded_merges = load_tokenizer()

    print("Loaded merge rules:", len(loaded_merges))

    # Test loaded tokenizer
    loaded_tokens = encode(sample_text, loaded_merges)
    loaded_decoded = decode(loaded_tokens, loaded_merges)

    assert original_tokens == loaded_tokens
    assert loaded_decoded == sample_text

    print("\nLoaded tokenizer test passed!")
