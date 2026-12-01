# KV cache & speculative decoding, with and without

Hand-written inference for **Qwen2.5-3B-Instruct**, with **Qwen2.5-0.5B-Instruct** as the speculative draft model. It times each optimization against the same model running without it.

**Live demo:** https://demo-site-eta-five.vercel.app. It replays recorded runs at their real speed, side by side.

## Results (A10G, fp32, every with/without pair produced identical text)

| Prompt | KV cache: without → with | Speculative decoding (K=4): without → with |
|---|---|---|
| Code | 25.3 s → 6.0 s (4.2×) | 5.85 s → 3.90 s (1.50×) |
| Explain | 24.8 s → 6.0 s (4.1×) | 5.86 s → 5.42 s (1.08×) |
| List | 23.3 s → 6.0 s (3.9×) | 5.87 s → 4.71 s (1.25×) |
| Long document (1,841-token prompt) | 118.4 s → 5.4 s (**22×**) | 5.08 s → 4.96 s (1.02×) |

- **KV cache:** without it, every new token re-processes the whole sequence, so the gain grows with context length.
- **Speculative decoding:** the draft proposes 4 tokens and the target checks them all in one pass. It helps most on predictable text like code, where 62% of drafted tokens were accepted.
- **CUDA graphs were essential.** In eager PyTorch the 0.5B draft was only 1.55× faster than the 3B target, because kernel-launch overhead dominated. Speculative decoding was a net slowdown until both models ran as CUDA graphs.

## Implementation notes

All in `decoding_demo_app.py`:
- **Pre-allocated KV cache.** It has a length pointer, so rejecting draft tokens is just a rollback of that pointer.
- **GQA without copying K/V.** The query heads that share a K/V head are folded into the query axis.
- **Greedy verification.** It keeps the longest prefix that matches the target's argmax, plus the target's own next token.
- **fp32 for the recordings.** In bf16, near-tie argmaxes can flip between 1-token and multi-token steps, so with/without outputs drift apart.

## Run

```bash
pip install modal && modal setup
modal run decoding_demo_app.py::main         # bf16 benchmark -> decoding_demo_results.json
modal run decoding_demo_app.py::demo_data    # fp32 recordings -> demo-site/recordings.json
cd demo-site && python -m http.server        # local preview
```

The long-document prompt uses text from [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext) (CC BY-SA).
