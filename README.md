# NeuroStream

A patch transformer for streaming multichannel brain-signal data, built around PyTorch's fused
scaled-dot-product attention on a Tesla T4. It classifies 16-second windows of 19-channel, 256 Hz signal into five
patterns (normal activity, sharp spike, slow wave, motion artifact, seizure-like burst) and shows which patches the
model weighs most.

## Model

* **Patch embedding:** a strided 1D convolution turns each channel-stacked window into a sequence of patch tokens.
* **Encoder:** pre-norm transformer blocks whose attention runs through `scaled_dot_product_attention`. The T4
  (sm_75) has no FlashAttention kernel, so PyTorch dispatches the memory-efficient tiled kernel instead.
* **Training:** classification loss plus a temporal contrastive loss on patch features, mixed precision, cosine
  learning-rate schedule. 6.5M parameters.

## Results

**Classification.** Trained on a synthetic signal generator (seed 42) and evaluated on a fresh one (seed 999):
200 of 200 windows correct. This measures whether the model separates the five generated patterns, not whether it
understands real EEG.

**Attention kernel vs explicit attention** (same architecture, 4 blocks, fp16, 30 runs each):

| Input samples | Batch | Fused ms | Explicit ms | Speedup | Memory saved |
|---:|---:|---:|---:|---:|---:|
| 512 | 8 | 2.9 | 4.6 | 1.61× | 0.5% |
| 1,024 | 8 | 2.8 | 4.5 | 1.61× | 1.2% |
| 2,048 | 4 | 2.9 | 4.4 | 1.51× | 2.0% |
| 4,096 | 2 | 3.1 | 4.0 | 1.31× | 5.2% |
| 8,192 | 1 | 2.8 | 4.4 | 1.60× | 9.4% |

Memory savings stay small because patching keeps the attention sequence short; the quadratic attention matrix is a
minor share of memory at these lengths. A second, simpler benchmark later in the notebook found near-identical
times for the two paths, so read the speedup as an upper range rather than a settled number.

## Run it

Open `flash_attn (1).ipynb` on Kaggle with a GPU (T4) and run the cells in order. Data is generated on the fly, so
there is nothing to download.

## Limitations

The signals are synthetic. Real EEG (for example the TUH or CHB-MIT corpora) would be the next step, along with
attention maps taken from inside the kernel rather than the patch-similarity maps shown here.


---

More of my GPU and LLM systems work: [github.com/aditii010](https://github.com/aditii010)
