# micro-deepseek

A small DeepSeek-style language model (about 34M parameters, under 100 MB in fp16) trained from scratch on WikiText with the Mistral 32k tokenizer. Built to learn and reproduce the core DeepSeek design: Multi-head Latent Attention (MLA), decoupled RoPE, RMSNorm, and a small Mixture-of-Experts (MoE) feed-forward.

Target: trained, evaluated and released by **25 Dec 2026** (4 weeks from 27 Nov), on a free Colab T4.

## Scope

In scope: MLA with decoupled RoPE, RMSNorm, SwiGLU, shared + routed MoE, tied embeddings, KV cache for generation.

Out of scope (cut on purpose): multi-token prediction, FP8, DualPipe, YaRN, sparse attention. Each can be a follow-up.

## Naming convention

- `_l` learned matrix (training changes it), e.g. `Wdkv_l`
- `_f` fixed, never changes, e.g. `cos_f`, `sin_f`
- no suffix: computed on the fly
- `kc` content key, `vc` value, `qc` content query, `qr` rope query, `kr` rope key, `c_kv` KV latent, `cq` query latent
- `content_dim`, `rope_dim`, `value_dim`: per-head widths of content, rope and value parts

## Repository layout

```
micro-deepseek/
  Tokenizer/
    tokenizer.json            # Mistral 32k (ids 0-31999, <unk>=0 <s>=1 </s>=2)
    tokenizer.py              # load, encode, decode, add BOS/EOS
  Model/
    Embedding.py              # token id -> vector, (32000 x d_model), tied with LM head
    positional.py             # theta_f, cos_f, sin_f tables and rope(x)
    RMSNorm.py
    MultiHeadLatentAttention.py   # MLA; imports rope from positional.py
    FeedForward.py            # SwiGLU dense FFN
    MoE.py                    # router, shared + routed experts
    Block.py                  # norm -> MLA -> residual -> norm -> FFN/MoE -> residual
    DeepSeekModel.py          # embedding, blocks, final norm, LM head
  data/
    prepare.py                # download, tokenize, pack into train.bin / val.bin
  tests/
    test_vs_numpy_toy.py      # seed-0 toy numbers must be reproduced
  train.py
  generate.py
  README.md
```

RoPE is not a layer on the embeddings. It rotates only `qr` and `kr` inside attention, so `positional.py` supplies the tables and `rope()` and MLA calls it.

## Hyperparameters

### Tokenizer and data

| Item | Value |
|---|---|
| Tokenizer | Mistral (v0.1/v0.2 style), byte-level fallback |
| vocab_size | 32,000 |
| Special ids | `<unk>`=0, `<s>`=1, `</s>`=2; no pad token (mask padding in the loss) |
| Dataset | WikiText-103 raw (about 540 MB text; roughly 130 to 150M tokens, measure after tokenizing) |
| Validation | WikiText-103 validation split; test split held out for the final number |
| Document format | `<s>` + text + `</s>`, packed into one stream of uint16 ids |
| context_length | 512 |

### Model

| Item | Value |
|---|---|
| d_model (D) | 384 |
| n_layers | 8 |
| n_heads (H) | 6 |
| q_latent_dim (RQ) | 192 |
| kv_latent_dim (R) | 96 |
| content_dim (per head) | 32 |
| rope_dim (per head, even) | 16 |
| value_dim (per head) | 32 |
| attention scale | 1 / sqrt(content_dim + rope_dim) = 1 / sqrt(48) |
| rope theta base | 10000 |
| norm | RMSNorm, eps 1e-6 |
| Layer 0 FFN | dense SwiGLU, hidden 1024 |
| Layers 1 to 7 FFN | MoE: 1 shared expert + 8 routed experts, top-2 routing |
| expert hidden size | 256 (SwiGLU) |
| embeddings | input and LM head tied |
| dropout | 0 |

Parameter count (computed): embedding 12.29M, attention 8 x 0.283M = 2.26M, dense FFN 1.18M, MoE 7 x 2.66M = 18.6M, norms negligible, total about **34.3M**. Active per token (excluding the embedding lookup): about 9.6M, plus the LM head matmul. fp16 weights are about 69 MB.

KV cache per token per layer: `c_kv` (96) + rotated `kr'` (16) = 112 numbers, versus 768 for standard 6-head attention at the same widths.

### Training (T4, 16 GB, no bf16)

| Item | Value |
|---|---|
| precision | fp16 autocast + GradScaler (T4 has no bf16) |
| attention kernel | PyTorch SDPA on the rebuilt q and k (content and rope parts concatenated) |
| optimizer | AdamW, betas (0.9, 0.95), eps 1e-8 |
| peak learning rate | 6e-4 |
| schedule | linear warmup 500 steps, cosine decay to 6e-5 |
| weight decay | 0.1 (not on norms, biases or embeddings) |
| grad clip | 1.0 |
| micro-batch | 16 sequences of 512 |
| grad accumulation | 4 |
| tokens per step | 16 x 4 x 512 = 32,768 |
| planned steps | about 12,000 (roughly 3 epochs; adjust to the measured token count) |
| MoE balance | auxiliary load-balancing loss, weight 0.01, router logits in fp32 |
| checkpoints | every 500 steps to Google Drive, with optimizer, scaler, RNG and step so training can resume after a Colab disconnect |
| seed | 0 |

Throughput on a T4 is not known until measured; expect roughly 10 to 20k tokens/s, which puts one epoch at a few hours. Re-plan the step count after the smoke run in week 3.

### Evaluation and generation

| Item | Value |
|---|---|
| metric | validation loss and perplexity per Mistral token (not comparable to word-level WikiText numbers) |
| sampling | temperature 0.8, top-p 0.9, repetition penalty 1.1 |
| inference | KV cache storing `c_kv` and `kr'`; absorption trick optional |

## 4-week plan (27 Nov to 25 Dec)

### Week 1 (27 Nov to 3 Dec): data and building blocks
- Create `Tokenizer/` with the Mistral `tokenizer.json` and `tokenizer.py`; assert vocab 32000, BOS/EOS ids.
- `data/prepare.py`: download WikiText-103 raw, tokenize, append `</s>`, pack to `train.bin` and `val.bin`; record the token count.
- `Embedding.py`, `positional.py`, `RMSNorm.py` in PyTorch.
- Tests: RMSNorm and RoPE reproduce the numpy toy (cos_f, sin_f, rotated `qr'`, `kr'`; lengths preserved; score depends only on position gap).

### Week 2 (4 Dec to 10 Dec): the model
- `MultiHeadLatentAttention.py`: all `_l` matrices, head split, rope on `qr` and `kr`, causal mask, scores qc.kc + qr'.kr', softmax, `Wo_l`. Test: load the seed-0 toy weights and reproduce `kc`, `vc`, `qc`, `qr'`, `kr'`.
- `FeedForward.py`, `MoE.py` (router, shared expert, top-2, aux loss), `Block.py`, `DeepSeekModel.py`.
- Check the parameter count (about 34.3M), a forward pass at length 512, and that a tiny batch can be overfit to near-zero loss.

### Week 3 (11 Dec to 17 Dec): training loop and first runs
- `train.py`: AMP, GradScaler, grad accumulation, cosine schedule, logging, validation, checkpoint and resume from Drive.
- Smoke run (about 200 steps) to measure tokens/s and memory; fix the step count.
- Start the main run. Add `generate.py` with the KV cache and test it on early checkpoints.

### Week 4 (18 Dec to 25 Dec): finish and release
- Finish training (leave at least 3 days of buffer for Colab interruptions).
- Final validation and test perplexity; sample generations at a few temperatures.
- Export weights (safetensors) and config; write the model card (data, tokenizer, hyperparameters, limitations).
- Publish to Hugging Face and tag the release by 25 Dec.

## Risks and fallbacks

- **Colab disconnects:** checkpoint often and make resume a tested path in week 3.
- **Slow MoE on one GPU:** if throughput is too low, drop to 4 routed experts or make all layers dense; the architecture and MLA stay the same.
- **fp16 instability:** keep router logits and softmax in fp32, clip gradients, and lower the learning rate to 4e-4 if the loss spikes.
- **Quality:** a 34M model on WikiText will produce fluent but shallow text. That is expected for this size.
- **Schedule slip:** the first cut is MoE (use dense FFN everywhere), the second is the number of epochs.

## Checklist

- [ ] Tokenizer folder and `tokenizer.py`
- [ ] `train.bin` and `val.bin` produced, token count recorded
- [ ] Embedding, positional, RMSNorm tested against the numpy toy
- [ ] MLA reproduces the toy numbers
- [ ] MoE, Block, full model; parameter count matches
- [ ] Overfit test passes
- [ ] Smoke run and throughput measured
- [ ] Main training run complete
- [ ] Evaluation and sample generations
- [ ] Model card and Hugging Face release