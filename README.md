# Arambh AI 🚀
### Building a GPT-Style Language Model from Scratch

Arambh AI is an ongoing AI/LLM project focused on understanding and building the fundamentals of Large Language Models and RAG from scratch using Python and PyTorch.

## What We Have Built

- Implemented a Bigram Language Model using PyTorch.
- Built a GPT-style Transformer architecture from scratch.
- Implemented token embeddings and positional embeddings.
- Developed multi-head self-attention and feed-forward networks.
- Implemented Layer Normalization, residual connections and GELU activation.
- Created a custom Byte-Level BPE tokenizer.
- Experimented with English, Hindi and Hinglish tokenization.
- Integrated the Samvaad-Hi conversational dataset.
- Developed data preprocessing and training pipelines.
- Implemented assistant-only loss masking.
- Used gradient clipping and learning-rate scheduling.
- Implemented model evaluation, checkpoint saving and autoregressive text generation.

## Technologies & Libraries Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Building and training neural networks |
| PyArrow | Reading and inspecting Parquet datasets |
| JSON | Dataset and tokenizer configuration |
| Byte-Level BPE | Custom text tokenization |
| VS Code | Development environment |
| Google Colab | Initial experimentation |

## Dataset

We used the **Samvaad-Hi** conversational dataset by Sarvam AI.

Dataset: https://huggingface.co/datasets/sarvamai/samvaad-hi-v1

For our training experiments, we prepared:
- 9,000 training conversations
- 1,000 validation conversations

We also trained a custom Byte-Level BPE tokenizer with:
- 2,000 merge rules
- Vocabulary size of 2,256 tokens

## Current Project Status

**Work in Progress**

We have successfully implemented and trained a small GPT-style language model using a subset of conversational data.

Our latest training experiment (v5) achieved a validation loss of approximately 7.10.

The model is still experimental. Generated responses are not consistently meaningful, and multilingual UTF-8 generation is currently being investigated.

This project is an exploration of LLM architecture and training, not yet a production-ready conversational assistant.

## Future Roadmap

- Improve UTF-8-constrained text generation.
- Experiment with model architecture and training parameters.
- Improve training data quality and model response generation.
- Implement instruction fine-tuning.
- Explore Retrieval-Augmented Generation (RAG).
- Build a Python inference pipeline.
- Develop a FastAPI backend.
- Create a React-based chat interface.
- Implement multi-turn conversational memory.
- Test and evaluate the complete application.
