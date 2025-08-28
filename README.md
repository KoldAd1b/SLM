# Small Language Model from Scratch

## Overview

This project demonstrates the complete implementation of a Small Language Model (SLM) built entirely from first principles. The implementation includes a 60-million parameter transformer model capable of generating creative and coherent text, featuring custom attention mechanisms, positional encodings, and advanced training techniques including mixed precision, gradient accumulation, and learning rate scheduling.

## Technical Specifications

- **Architecture**: Transformer-based language model
- **Parameters**: ~60 million
- **Layers**: 6 transformer blocks
- **Attention heads**: 6 heads per layer
- **Embedding dimension**: 384
- **Context length**: 128 tokens
- **Vocabulary size**: 50,257 tokens (GPT-2 tokenizer)

## Dataset

The model is trained on the **TinyStories** dataset, a synthetic collection of short stories containing vocabulary that 3-4 year olds typically understand. This dataset was generated using GPT-3.5 and GPT-4, making it perfect for training smaller models while maintaining narrative coherence.

**Why TinyStories?**

- Manageable vocabulary size reduces model complexity
- Coherent narratives help the model learn story patterns
- Appropriate scale (~2M examples) for experimentation
- Clean, pre-processed data

## Implementation Details

### 1. Data Preprocessing

- **Tokenization**: Uses tiktoken (GPT-2 tokenizer) for efficient text-to-token conversion
- **Storage**: Pre-tokenized data stored as memory-mapped binary files (`train.bin`, `validation.bin`)
- **Memory efficiency**: Disk-based storage allows handling datasets larger than available RAM

### 2. Model Architecture

Built from scratch components:

- **LayerNorm**: Custom normalization for stable training
- **CausalSelfAttention**: Multi-head attention with causal masking and Flash Attention support
- **MLP**: Position-wise feed-forward network with GELU activation
- **TransformerBlock**: Combines attention and MLP with residual connections
- **Weight tying**: Shared embeddings between input and output layers

### 3. Training Configuration

- **Optimizer**: AdamW with weight decay (0.1) and beta2=0.95
- **Learning rate**: 1e-4 with linear warmup (1000 steps) and cosine annealing
- **Batch size**: 32 with gradient accumulation (32 steps)
- **Training steps**: 20,000 iterations
- **Mixed precision**: bfloat16/float16 for faster training
- **Gradient clipping**: Max norm 0.5 for stability

## Installation and Requirements

```bash
pip install datasets tiktoken torch numpy matplotlib tqdm
```

## Usage

### Training the Model

1. **Load and preprocess data** (automatically handles TinyStories dataset):

```python
from datasets import load_dataset
ds = load_dataset("roneneldan/TinyStories")
# Preprocessing creates train.bin and validation.bin files
```

2. **Initialize and train the model**:

```python
# Model configuration
config = GPTConfig(
    vocab_size=50257,
    block_size=128,
    n_layer=6,
    n_head=6,
    n_embd=384,
    dropout=0.1,
    bias=True
)

model = GPT(config)
# Training loop runs for 20,000 iterations
```

### Text Generation

```python
# Load trained model
model = GPT(config)
model.load_state_dict(torch.load('best_model_params.pt'))

# Generate text
sentence = "Once upon a time there was a pumpkin."
context = torch.tensor(enc.encode_ordinary(sentence)).unsqueeze(0)
generated = model.generate(context, max_new_tokens=200)
print(enc.decode(generated.squeeze().tolist()))
```

## Training Results

- **Initial loss**: ~9.4 (random initialization)
- **Final loss**: ~2.4 (significant improvement)
- **Training stability**: Smooth convergence without collapse
- **Validation tracking**: Consistent improvement on held-out data

### Loss Progression

The model achieved stable training with both training and validation losses decreasing from 9.4 to 2.4 over 20,000 iterations, demonstrating effective learning without overfitting.

## Example Generated Text

**Prompt**: "Once upon a time there was a pumpkin."

**Generated**: "Once upon a time there was a pumpkin. It was very special. The pumpkin wanted to paint with its family. So one day, a family decided to make it you all the time. They worked hard to remove something..."

**Prompt**: "A little girl went to the woods"

**Generated**: "A little girl went to the woods and he was looking at the animals and he saw a little boy with a big smile on its face. He knew she would never bring medicine before..."

## Key Technical Learnings

### Architecture Insights

- **From-scratch implementation**: Deep understanding of transformer mechanics
- **Attention mechanisms**: Custom implementation of multi-head causal self-attention
- **Residual connections**: Critical for training stability in deep networks

### Training Optimization

- **Mixed precision training**: Significant speedup with minimal accuracy loss
- **Learning rate scheduling**: Linear warmup + cosine annealing for stable convergence
- **Gradient accumulation**: Simulate larger batch sizes on limited hardware

## Technical Stack

- **PyTorch**: Deep learning framework
- **tiktoken**: Tokenization (GPT-2 tokenizer)
- **datasets**: HuggingFace datasets library
- **numpy**: Numerical computing
- **matplotlib**: Visualization
- **tqdm**: Progress tracking

## Acknowledgments

- Built on the TinyStories dataset by Ronen Eldan
- Uses techniques from "Attention Is All You Need" and subsequent transformer research
