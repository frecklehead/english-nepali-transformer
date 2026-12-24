# English → Nepali Transformer

A PyTorch implementation of an encoder–decoder Transformer for translating English sentences into Nepali. Follow the complete training loop in [transformer.py](transformer.py) or explore the [notebook](Transformer.ipynb).

## Inside the model

```mermaid
flowchart LR
  A[English tokens] --> B[Encoder]
  B -->|Cross-attention| C[Decoder]
  D[Previous Nepali tokens] --> C
  C --> E[Next token]
  E --> D
```

The script uses four layers, eight attention heads and 256-dimensional representations. It builds separate vocabularies for the two languages, pads each batch and ignores padding in the loss. At inference, it picks the highest-scoring next token at each step.

## Train on parallel text

Place two UTF-8 files next to `transformer.py`. Line numbers must match across files. For example, the first two rows could be

| train.en | train.ne |
| --- | --- |
| Hello | नमस्ते |
| How are you? | तपाईंलाई कस्तो छ? |

These are sample training pairs. Use a larger aligned corpus to learn meaningful translations.

```sh
python -m pip install torch
python transformer.py
```

The script prints the loss for each of ten epochs, then translates “Hello”. That example checks the generation path. The repository does not include a pretrained checkpoint or a held-out translation score.
