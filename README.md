# About this project
Recent frontier models — Apple's Inkling, Google's Gemma 4, and newer Gemini variants — have shown that you don't need a separate vision encoder (like CLIP or SigLIP) to understand images. These models process images, speech, and text natively in a unified token space, using the same transformer backbone for everything. This project replicates that insight at small scale: replace the vision encoder with a randomly-initialized linear projection and teach a language model to "see."


# What I built

A 130M-parameter encoder-free VLM consisting of:

- Vision frontend: A Conv2d(3→768) that chops images into 16×16 patches and linearly projects them into GPT-2's token space. A small residual MLP (LayerNorm → GELU → Linear) sits on top for richer features. All randomly initialized — no pretrained vision model.

* Backbone: GPT-2 Small (124M), pretrained on WebText, fine-tuned end-to-end. This provides syntax, vocabulary, and reasoning — so the model only needs to learn visual-textual alignment, not language from scratch.

+ Custom attention mask: Image patches attend bidirectionally among themselves. Text tokens see the full image but generate causally. Image tokens don't attend to text — they're purely visual.



# How I Trained It

Component	Detail
Data	COCO 2014 — 82,783 captioned images (74k train / 4k val / 4k test)
Differential LRs	Vision layers: 5e-4
Schedule	Linear warmup (3%) → Cosine decay
Batch	Effective size 32 (4 × 8 gradient accumulation)
Hardware	1× A100 40GB (Google Colab Pro+)
Augmentation	Random flip + ColorJitter



# Results

Arch: Conv2d only
Data: 10k
Best VAL Loss: 2.7801

Arch: Conv2d + MLP
Data: 82k
Best VAL Loss: 2.7801




---

## Why GPT-2 Init?

10 000 COCO captions are **far too few** to learn English from scratch. A randomly initialised 124M-parameter language model would produce gibberish. By starting from `gpt2` (pretrained on WebText -- 8 million documents), the backbone already understands syntax, semantics, and common-sense knowledge. Fine-tuning only needs to teach it to *attend to image tokens and produce relevant descriptions*.

---

## Architecture

```
+-----------------------------------------------------------+
|                     EncoderFreeVLM                         |
+-----------------------------------------------------------+
|                                                           |
|  Image (224x224x3)          Text ("a cat on a couch")     |
|       |                           |                       |
|       v                           v                       |
|  Conv2d(3->768, k16, s16)    GPT2Tokenizer                |
|       |                           |                       |
|       v                           v                       |
|  14x14 grid = 196 patches    token ids (T,)               |
|       |                           |                       |
|       v                           v                       |
|  + Learnable PosEmbed        GPT-2 wte (embedding)        |
|  (1, 196, 768)               -> (T, 768)                  |
|       |                           |                       |
|       +-----------++--------------+                       |
|                   v                                       |
|          Concatenate [196+T, 768]                         |
|                   |                                       |
|                   v                                       |
|       + GPT-2 wpe (position embed)                        |
|                   |                                       |
|                   v                                       |
|     Custom 4D Attention Mask                              |
|     +--------------------------+                          |
|     |  Img<->Img : full        |                          |
|     |  Txt->Img : full         |                          |
|     |  Txt->Txt : causal       |                          |
|     |  Img->Txt : BLOCKED      |                          |
|     +--------------------------+                          |
|                   |                                       |
|                   v                                       |
|     GPT-2 Transformer (12L, 12H, d=768)                   |
|                   |                                       |
|                   v                                       |
|            LM Head -> logits                              |
|                   |                                       |
|                   v                                       |
|     Loss: CrossEntropy on TEXT positions ONLY             |
|                                                           |
+-----------------------------------------------------------+
```

### Attention Mask (the key design choice)

| From / To     | Image tokens (0-195) | Text tokens (196-T) |
|---------------|----------------------|---------------------|
| **Image**     | bidirectional        | blocked             |
| **Text**      | full access          | causal (lower-tri)  |

- Image patches exchange information freely among themselves.
- Every text token "sees" the entire image.
- Text generation remains autoregressive.
- Image tokens cannot attend to text -- they are purely visual.

---

## File Structure

```
.
├── model.py          # EncoderFreeVLM class (patch embed + GPT-2 backbone)
├── utils.py          # Data loading, collation, caching, sanity check
├── train.py          # Main training script with argparse CLI
└── README.md         # This file
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install torch torchvision transformers datasets pillow tensorboard
```

### 2. Sanity check (verify loss decreases, no NaN)

```bash
python train.py --sanity_only --batch_size 4
```

Expected: loss drops from ~8-10 to ~2-4 over 50 steps with no NaN.

### 3. Full training

```bash
python train.py \
    --epochs 5 \
    --batch_size 8 \
    --grad_accum_steps 8 \
    --patch_lr 3e-4 \
    --backbone_lr 1e-4 \
    --checkpoint_dir ./checkpoints \
    --log_dir ./logs
```

---

## Google Colab Pro+ Guide

1. **Mount Google Drive:**
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```

2. **Clone & install:**
   ```bash
   git clone <your-repo> /content/encoder-free-vlm
   cd /content/encoder-free-vlm
   pip install torch torchvision transformers datasets pillow tensorboard
   ```

3. **Run training with Drive checkpointing:**
   ```bash
   python train.py \
       --epochs 5 \
       --batch_size 8 \
       --grad_accum_steps 8 \
       --checkpoint_dir /content/drive/MyDrive/checkpoints \
       --cache_dir /content/drive/MyDrive/cache \
       --log_dir /content/drive/MyDrive/logs
   ```

4. **Cost estimation** (A100 40GB, ~$3.50/hr):
   - ~10k samples / effective batch 64 ~ 157 steps/epoch
   - 5 epochs ~ 785 optimizer steps
   - Estimated time: ~0.5-1 hours

5. **After epoch 1:** The dataset gets cached to Google Drive. Subsequent runs load cached tensors instantly.

---

## Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--patch_lr` | 3e-4 | LR for patch embedding + image positional embedding |
| `--backbone_lr` | 1e-4 | LR for GPT-2 backbone (lower prevents catastrophic forgetting) |
| `--batch_size` | 8 | Per-step batch size |
| `--grad_accum_steps` | 8 | Gradient accumulation (effective BS = 64) |
| `--epochs` | 5 | Number of training epochs |
| `--max_grad_norm` | 1.0 | Gradient clipping threshold |
| `--warmup_ratio` | 0.03 | Fraction of steps for linear LR warmup |
| `--weight_decay` | 0.01 | AdamW weight decay |

---

## Key Design Decisions

1. **`Conv2d` as patch embedder** -- A single stride-16 convolution simultaneously splits the image into 16x16 patches AND projects each to 768 dimensions. No separate patchify + Linear layer needed.

2. **Per-block manual forward** -- We bypass `GPT2Model.forward()` and iterate through `gpt2.transformer.h` manually. This lets us inject a **custom 4D attention mask** without the built-in causal mask overriding it.

3. **Differential learning rates** -- The randomly-initialised vision frontend needs a higher LR (3e-4) to converge, while the pretrained GPT-2 backbone uses a lower LR (1e-4) to avoid catastrophic forgetting.

4. **Loss only on text** -- Image token logits are excluded from the cross-entropy loss. The model learns to *describe* images, not to reconstruct them.
