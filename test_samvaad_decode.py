
import json
from pathlib import Path

TOKENIZER_PATH = Path("samvaad_tokenizer.json")

# Load tokenizer
with TOKENIZER_PATH.open("r", encoding="utf-8") as f:
    tokenizer_data = json.load(f)

# Reconstruct merge rules
merges = []

for item in tokenizer_data["merges"]:
    left, right = item["pair"]
    new_token = item["new_token"]
    merges.append(((left, right), new_token))

# Reconstruct byte vocabulary
bpe_vocab = {
    i: bytes([i])
    for i in range(256)
}

for pair, new_token in merges:
    left, right = pair

    bpe_vocab[new_token] = (
        bpe_vocab[left] + bpe_vocab[right]
    )

# Encoding
def encode(text):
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

# Decoding
def decode(tokens):
    raw_bytes = b"".join(bpe_vocab[token] for token in tokens)
    return raw_bytes.decode("utf-8", errors="strict")


# Test sentences
sentences = [
    "Hello, how are you?",
    "नमस्ते, आप कैसे हैं?",
    "Mera naam Anushka hai.",
    "Python क्या है?",
    "Aaj hum apna AI chatbot bana rahe hain."
]

print("\nSAMVAAD TOKENIZER ROUND-TRIP TEST")
print("=" * 45)

all_passed = True

for sentence in sentences:
    tokens = encode(sentence)
    decoded = decode(tokens)

    passed = decoded == sentence
    all_passed = all_passed and passed

    print("\nOriginal:", sentence)
    print("Decoded :", decoded)
    print("Tokens  :", len(tokens))
    print("Status  :", "PASS" if passed else "FAIL")

print("\n" + "=" * 45)
print("FINAL RESULT:", "ALL PASSED" if all_passed else "SOME FAILED")
