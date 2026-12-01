"""KV caching and speculative decoding, implemented by hand, with and without, on Modal.

Models (public, same tokenizer): draft Qwen/Qwen2.5-0.5B-Instruct, target Qwen/Qwen2.5-3B-Instruct.
The transformer forward pass, the KV cache and the speculative loop are written out here
(transformers is used only for the tokenizer and a one-off correctness check of the forward pass).

Experiments (greedy decoding, so "with" and "without" must produce the same tokens):
  1. KV cache:   per-token latency and tokens/s, no cache (re-run the whole sequence every step)
                 vs cache (feed only the new token), across context lengths.
  2. Speculative: target alone (with KV cache) vs draft-proposes-K / target-verifies, for several K.

Usage (from D:\\SLM):  .venv\\Scripts\\modal.exe run decoding_demo_app.py
Writes decoding_demo_results.json locally.
"""

from __future__ import annotations

import modal

app = modal.App("decoding-demo")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.5.1", "transformers==4.46.3", "safetensors==0.4.5",
                 "huggingface_hub==0.26.2", "accelerate==1.1.1")
)
hf_cache = modal.Volume.from_name("decoding-demo-hf-cache", create_if_missing=True)
GPU = "A10G"
USD_PER_HOUR = 1.10
DRAFT = "Qwen/Qwen2.5-0.5B-Instruct"
TARGET = "Qwen/Qwen2.5-3B-Instruct"

PROMPTS = {
    "code": "Write a Python function that parses a CSV file of transactions (date, description, "
            "amount), groups them by month, and returns the total spent per month. Include a docstring "
            "and type hints.",
    "explain": "Explain to a new law student, in about 250 words, what the doctrine of precedent "
               "(stare decisis) is and why courts follow it.",
    "list": "List the planets of the solar system in order from the Sun, with one short fact about each.",
}


# ============================================================ the model, written out
def build(name: str, dev: str, dtype):
    """Load a Qwen2 (Llama-style: RMSNorm, RoPE, GQA, SwiGLU, qkv bias) checkpoint into plain tensors."""
    import json
    import os

    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file

    path = snapshot_download(name, allow_patterns=["*.json", "*.safetensors"])
    cfg = json.load(open(os.path.join(path, "config.json")))
    sd = {}
    for f in sorted(os.listdir(path)):
        if f.endswith(".safetensors"):
            sd.update(load_file(os.path.join(path, f)))
    sd = {k: v.to(dev, dtype) for k, v in sd.items()}
    if "lm_head.weight" not in sd:                        # tied embeddings
        sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
    return Model(cfg, sd, dev, dtype)


class KVCache:
    """Pre-allocated K/V for every layer; `length` = how many positions are filled.
    Rolling back (speculative decoding rejections) is just lowering `length`."""

    def __init__(self, n_layers, n_kv, head_dim, max_len, dev, dtype):
        import torch
        # zeros, not empty: the CUDA-graph path attends over the whole buffer (masked), and NaN garbage
        # in masked slots would still poison the output (0 * NaN = NaN)
        self.k = torch.zeros(n_layers, 1, n_kv, max_len, head_dim, device=dev, dtype=dtype)
        self.v = torch.empty_like(self.k)
        self.length = 0

    def nbytes(self) -> int:
        return 2 * self.k[:, :, :, :self.length].numel() * self.k.element_size()


class Model:
    def __init__(self, cfg, sd, dev, dtype):
        import torch
        self.cfg, self.sd, self.dev, self.dtype = cfg, sd, dev, dtype
        self.L = cfg["num_hidden_layers"]
        self.H = cfg["num_attention_heads"]
        self.KV = cfg["num_key_value_heads"]
        self.D = cfg["hidden_size"]
        self.hd = self.D // self.H
        self.eps = cfg["rms_norm_eps"]
        self.n_params = sum(v.numel() for v in {t.data_ptr(): t for t in sd.values()}.values())  # tied = once
        inv = 1.0 / (cfg["rope_theta"] ** (torch.arange(0, self.hd, 2, device=dev).float() / self.hd))
        t = torch.arange(32768, device=dev).float()
        f = torch.outer(t, inv)
        emb = torch.cat([f, f], dim=-1)
        self.cos, self.sin = emb.cos().to(dtype), emb.sin().to(dtype)
        self.kpos = torch.arange(32768, device=dev)

    def new_cache(self, max_len):
        return KVCache(self.L, self.KV, self.hd, max_len, self.dev, self.dtype)

    def _rms(self, x, w):
        import torch
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * w

    @staticmethod
    def _rope(x, cos, sin):
        import torch
        x1, x2 = x.chunk(2, dim=-1)
        return x * cos + torch.cat([-x2, x1], dim=-1) * sin

    def forward(self, ids, cache: KVCache | None = None):
        """ids: (1, T) new tokens. Without a cache, T is the whole sequence (positions 0..T-1).
        With a cache, the new tokens sit at positions cache.length .. cache.length+T-1, their K/V
        are written into the cache, and attention reads all cached positions. Returns logits (1, T, V)."""
        import torch
        import torch.nn.functional as F
        sd, T = self.sd, ids.shape[1]
        start = cache.length if cache is not None else 0
        pos = slice(start, start + T)
        cos, sin = self.cos[pos][None, None], self.sin[pos][None, None]
        if cache is None or start == 0:
            mask, causal = None, T > 1
        elif T == 1:
            mask, causal = None, False                    # one query may see every cached key
        else:                                             # several new queries after a prefix
            q_pos = torch.arange(start, start + T, device=self.dev)[:, None]
            k_pos = torch.arange(start + T, device=self.dev)[None, :]
            mask, causal = (k_pos <= q_pos)[None, None], False
        x = sd["model.embed_tokens.weight"][ids]
        for i in range(self.L):
            p = f"model.layers.{i}."
            h = self._rms(x, sd[p + "input_layernorm.weight"])
            q = F.linear(h, sd[p + "self_attn.q_proj.weight"], sd.get(p + "self_attn.q_proj.bias"))
            k = F.linear(h, sd[p + "self_attn.k_proj.weight"], sd.get(p + "self_attn.k_proj.bias"))
            v = F.linear(h, sd[p + "self_attn.v_proj.weight"], sd.get(p + "self_attn.v_proj.bias"))
            q = self._rope(q.view(1, T, self.H, self.hd).transpose(1, 2), cos, sin)
            k = self._rope(k.view(1, T, self.KV, self.hd).transpose(1, 2), cos, sin)
            v = v.view(1, T, self.KV, self.hd).transpose(1, 2)
            if cache is not None:
                cache.k[i, :, :, pos] = k
                cache.v[i, :, :, pos] = v
                k, v = cache.k[i, :, :, :start + T], cache.v[i, :, :, :start + T]
            rep = self.H // self.KV                       # grouped-query attention
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
            x = x + F.linear(a.transpose(1, 2).reshape(1, T, self.D), sd[p + "self_attn.o_proj.weight"])
            h = self._rms(x, sd[p + "post_attention_layernorm.weight"])
            g = F.linear(h, sd[p + "mlp.gate_proj.weight"])
            u = F.linear(h, sd[p + "mlp.up_proj.weight"])
            x = x + F.linear(F.silu(g) * u, sd[p + "mlp.down_proj.weight"])
        if cache is not None:
            cache.length = start + T
        x = self._rms(x, sd["model.norm.weight"])
        return F.linear(x, sd["lm_head.weight"]).float()


def forward_static(self, ids, pos, cache: KVCache):
    """Same maths as Model.forward, but every shape is fixed so the step can be captured in a CUDA graph:
    positions arrive as a tensor, K/V are written with index_copy_, and attention always reads the whole
    pre-allocated cache with a mask that hides unfilled and future slots."""
    import torch.nn.functional as F
    sd, T = self.sd, ids.shape[1]
    cos, sin = self.cos[pos][None, None], self.sin[pos][None, None]
    max_len = cache.k.shape[3]
    mask = (self.kpos[:max_len][None, :] <= pos[:, None])[None, None]
    x = sd["model.embed_tokens.weight"][ids]
    rep = self.H // self.KV
    mask_g = mask.expand(1, 1, T, max_len).repeat(1, 1, rep, 1)   # rows ordered (rep, T) like qg
    for i in range(self.L):
        p = f"model.layers.{i}."
        h = self._rms(x, sd[p + "input_layernorm.weight"])
        q = F.linear(h, sd[p + "self_attn.q_proj.weight"], sd.get(p + "self_attn.q_proj.bias"))
        k = F.linear(h, sd[p + "self_attn.k_proj.weight"], sd.get(p + "self_attn.k_proj.bias"))
        v = F.linear(h, sd[p + "self_attn.v_proj.weight"], sd.get(p + "self_attn.v_proj.bias"))
        q = self._rope(q.view(1, T, self.H, self.hd).transpose(1, 2), cos, sin)
        k = self._rope(k.view(1, T, self.KV, self.hd).transpose(1, 2), cos, sin)
        v = v.view(1, T, self.KV, self.hd).transpose(1, 2)
        cache.k[i, 0].index_copy_(1, pos, k[0])
        cache.v[i, 0].index_copy_(1, pos, v[0])
        # GQA without copying K/V: fold the `rep` query heads that share a KV head into the query axis,
        # so attention reads each cached K/V once instead of materialising rep copies of the cache
        qg = q.reshape(1, self.KV, rep * T, self.hd)
        a = F.scaled_dot_product_attention(qg, cache.k[i], cache.v[i], attn_mask=mask_g)
        a = a.reshape(1, self.H, T, self.hd)
        x = x + F.linear(a.transpose(1, 2).reshape(1, T, self.D), sd[p + "self_attn.o_proj.weight"])
        h = self._rms(x, sd[p + "post_attention_layernorm.weight"])
        g = F.linear(h, sd[p + "mlp.gate_proj.weight"])
        u = F.linear(h, sd[p + "mlp.up_proj.weight"])
        x = x + F.linear(F.silu(g) * u, sd[p + "mlp.down_proj.weight"])
    x = self._rms(x, sd["model.norm.weight"])
    return F.linear(x, sd["lm_head.weight"]).float()


Model.forward_static = forward_static


class Engine:
    """One model + one fixed-size KV cache + a CUDA graph per step width T (1 = normal decode,
    2 = draft catch-up, K+1 = target verification). Replaying a graph launches every layer's kernels
    in one go, removing the Python/launch overhead that otherwise dominates batch-1 decoding."""

    def __init__(self, m: Model, max_len: int, widths):
        import torch
        self.m, self.cache, self.graphs = m, m.new_cache(max_len), {}
        for T in sorted(set(widths)):
            ids = torch.zeros(1, T, dtype=torch.long, device=m.dev)
            pos = torch.arange(T, device=m.dev)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    m.forward_static(ids, pos, self.cache)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = m.forward_static(ids, pos, self.cache)
            self.graphs[T] = (g, ids, pos, out)

    def prefill(self, tokens):
        import torch
        self.cache.length = 0
        if tokens:
            self.m.forward(torch.tensor([tokens], device=self.m.dev), self.cache)

    def step(self, tokens):
        """Feed `tokens` at positions cache.length.. ; returns logits (T, V)."""
        import torch
        g, ids, pos, out = self.graphs[len(tokens)]
        start = self.cache.length
        ids.copy_(torch.tensor([tokens]))
        pos.copy_(torch.arange(start, start + len(tokens)))
        g.replay()
        self.cache.length = start + len(tokens)
        return out[0]


def generate_cache_g(e: Engine, prompt, n_new, eos):
    """KV-cache greedy decoding; every step is a CUDA-graph replay."""
    e.prefill(prompt[:-1])
    out, nxt = [], prompt[-1]
    while len(out) < n_new:
        nxt = int(e.step([nxt])[-1].argmax())
        out.append(nxt)
        if nxt in eos:
            break
    return out


def generate_speculative_g(te: Engine, de: Engine, prompt, n_new, eos, K: int):
    """Same algorithm as generate_speculative, on CUDA-graph engines."""
    import time
    seq = list(prompt)
    _sync(); t0 = time.perf_counter()
    te.prefill(seq[:-1]); de.prefill(seq[:-1])
    rounds = proposed = accepted = 0
    t_draft = t_target = 0.0
    while len(seq) - len(prompt) < n_new:
        _sync(); t = time.perf_counter()
        props, inp = [], seq[de.cache.length:]
        for _ in range(K):
            d = int(de.step(inp)[-1].argmax())
            props.append(d)
            inp = [d]
        _sync(); t_draft += time.perf_counter() - t
        t = time.perf_counter()
        tgt = te.step([seq[-1]] + props).argmax(-1).tolist()
        _sync(); t_target += time.perf_counter() - t
        j = 0
        while j < K and props[j] == tgt[j]:
            j += 1
        new = props[:j] + [tgt[j]]
        rounds, proposed, accepted = rounds + 1, proposed + K, accepted + j
        base = len(seq)
        seq.extend(new)
        te.cache.length = base + j
        de.cache.length = min(de.cache.length, base + j)
        if any(x in eos for x in new):
            seq = seq[:len(seq) - len(new) + next(i for i, x in enumerate(new) if x in eos) + 1]
            break
    _sync(); total = time.perf_counter() - t0
    out = seq[len(prompt):len(prompt) + n_new]
    return out, {"total_s": total, "rounds": rounds, "proposed": proposed, "accepted": accepted,
                 "acceptance_rate": accepted / max(1, proposed), "tokens_per_target_call": len(out) / max(1, rounds),
                 "draft_s": t_draft, "target_s": t_target}


# ============================================================ decoding loops
def _sync():
    import torch
    torch.cuda.synchronize()


def generate_no_cache(m: Model, prompt, n_new, eos):
    """Every step re-runs the model over the WHOLE sequence and keeps only the last logits."""
    import time

    import torch
    seq, lat = list(prompt), []
    for _ in range(n_new):
        _sync(); t = time.perf_counter()
        nxt = int(m.forward(torch.tensor([seq], device=m.dev))[0, -1].argmax())
        _sync(); lat.append(time.perf_counter() - t)
        seq.append(nxt)
        if nxt in eos:
            break
    return seq[len(prompt):], lat


def generate_cache(m: Model, prompt, n_new, eos):
    """Prefill the prompt once, then feed ONLY the newest token; K/V of older tokens come from the cache."""
    import time

    import torch
    cache = m.new_cache(len(prompt) + n_new + 8)
    _sync(); t = time.perf_counter()
    nxt = int(m.forward(torch.tensor([prompt], device=m.dev), cache)[0, -1].argmax())
    _sync(); prefill = time.perf_counter() - t
    out, lat = [nxt], [prefill]
    while len(out) < n_new and nxt not in eos:
        _sync(); t = time.perf_counter()
        nxt = int(m.forward(torch.tensor([[nxt]], device=m.dev), cache)[0, -1].argmax())
        _sync(); lat.append(time.perf_counter() - t)
        out.append(nxt)
    return out, lat, cache.nbytes()


def generate_speculative(target: Model, draft: Model, prompt, n_new, eos, K: int):
    """Greedy speculative decoding. Invariant: both caches hold every token except the newest (`cur`).
    Each round: draft proposes K tokens one by one (cheap), target scores [cur, d1..dK] in ONE forward,
    we keep the longest prefix where target's argmax == draft token, plus target's own next token.
    Rejected positions are rolled back by lowering cache.length. Output == target-alone greedy."""
    import time

    import torch
    dev = target.dev
    seq = list(prompt)
    tc, dc = target.new_cache(len(prompt) + n_new + K + 8), draft.new_cache(len(prompt) + n_new + K + 8)
    _sync(); t0 = time.perf_counter()
    target.forward(torch.tensor([seq[:-1]], device=dev), tc)
    draft.forward(torch.tensor([seq[:-1]], device=dev), dc)
    rounds, proposed, accepted, t_draft, t_target = 0, 0, 0, 0.0, 0.0
    accepted_hist = [0] * (K + 1)
    while len(seq) - len(prompt) < n_new:
        # --- draft proposes K tokens (its first input may be 1-2 tokens it has not seen yet)
        _sync(); t = time.perf_counter()
        props, inp = [], seq[dc.length:]
        for _ in range(K):
            d = int(draft.forward(torch.tensor([inp], device=dev), dc)[0, -1].argmax())
            props.append(d)
            inp = [d]
        _sync(); t_draft += time.perf_counter() - t
        # --- target verifies all K in one forward
        t = time.perf_counter()
        logits = target.forward(torch.tensor([[seq[-1]] + props], device=dev), tc)[0]
        tgt = logits.argmax(-1).tolist()                  # tgt[i] = target's choice after props[:i]
        _sync(); t_target += time.perf_counter() - t
        j = 0
        while j < K and props[j] == tgt[j]:
            j += 1
        new = props[:j] + [tgt[j]]
        rounds, proposed, accepted = rounds + 1, proposed + K, accepted + j
        accepted_hist[j] += 1
        base = len(seq)                                   # caches must end up holding len(seq)-1 tokens
        seq.extend(new)
        tc.length = base + j                              # keep cur + accepted drafts
        dc.length = min(dc.length, base + j)
        if any(x in eos for x in new):
            seq = seq[:len(seq) - len(new) + next(i for i, x in enumerate(new) if x in eos) + 1]
            break
    _sync(); total = time.perf_counter() - t0
    out = seq[len(prompt):len(prompt) + n_new]
    return out, {"total_s": total, "rounds": rounds, "proposed": proposed, "accepted": accepted,
                 "acceptance_rate": accepted / max(1, proposed), "tokens_per_target_call": len(out) / max(1, rounds),
                 "draft_s": t_draft, "target_s": t_target, "accepted_hist": accepted_hist}


# ============================================================ experiment
@app.function(image=image, gpu=GPU, timeout=45 * 60, volumes={"/root/.cache/huggingface": hf_cache})
def run(n_new: int = 200, ks: str = "2,4,6,8") -> dict:
    import time

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    dev, dtype = "cuda", torch.bfloat16
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(TARGET)
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    target, draft = build(TARGET, dev, dtype), build(DRAFT, dev, dtype)
    hf_cache.commit()
    gpu = torch.cuda.get_device_name()

    def chat(p):
        return tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True)

    # --- 0. my forward pass vs transformers on the same weights (sanity check)
    ref = AutoModelForCausalLM.from_pretrained(DRAFT, torch_dtype=torch.float32).to(dev).eval()
    mine32 = build(DRAFT, dev, torch.float32)
    ids = torch.tensor([chat(PROMPTS["list"])], device=dev)
    with torch.no_grad():
        diff = (ref(ids).logits.float() - mine32.forward(ids)).abs().max().item()
        c = mine32.new_cache(ids.shape[1] + 40)          # cached vs uncached in fp32: should match exactly-ish
        a = mine32.forward(ids[:, :-5], c)
        b = mine32.forward(ids[:, -5:], c)
        diff_cache = (torch.cat([a, b], 1) - mine32.forward(ids)).abs().max().item()
    del ref, mine32
    torch.cuda.empty_cache()
    print(f"sanity: max|logit diff| vs transformers = {diff:.2e}; cached vs full = {diff_cache:.2e}", flush=True)

    res = {"gpu": gpu, "dtype": "bfloat16", "draft": DRAFT, "target": TARGET, "n_new": n_new,
           "target_params": target.n_params, "draft_params": draft.n_params,
           "sanity": {"max_logit_diff_vs_transformers": diff, "max_logit_diff_cached_vs_full": diff_cache}}

    with torch.no_grad():
        # warm-up (CUDA kernels, allocator)
        w = chat(PROMPTS["list"])
        generate_cache(target, w, 8, eos); generate_no_cache(target, w, 4, eos)
        generate_speculative(target, draft, w, 8, eos, 4)

        # --- 1. KV cache: same prompt, generate n_new tokens, per-token latency
        kv = {}
        for name, p in PROMPTS.items():
            pr = chat(p)
            nc_out, nc_lat = generate_no_cache(target, pr, n_new, eos)
            c_out, c_lat, c_bytes = generate_cache(target, pr, n_new, eos)
            same = next((i for i, (x, y) in enumerate(zip(nc_out, c_out)) if x != y), min(len(nc_out), len(c_out)))
            kv[name] = {"prompt_tokens": len(pr), "tokens": len(c_out),
                        "no_cache": {"total_s": sum(nc_lat), "tok_s": len(nc_out) / sum(nc_lat), "lat_ms": [x * 1e3 for x in nc_lat]},
                        "cache": {"total_s": sum(c_lat), "tok_s": len(c_out) / sum(c_lat), "lat_ms": [x * 1e3 for x in c_lat],
                                  "prefill_ms": c_lat[0] * 1e3, "kv_cache_mb": c_bytes / 2**20},
                        "identical_prefix_tokens": same, "identical": nc_out == c_out,
                        "text": tok.decode(c_out, skip_special_tokens=True)}
            print(f"[kv] {name}: no-cache {kv[name]['no_cache']['tok_s']:.1f} tok/s, cache "
                  f"{kv[name]['cache']['tok_s']:.1f} tok/s, identical={nc_out == c_out} ({same}/{len(c_out)})", flush=True)
        res["kv"] = kv

        # --- 1b. context-length scaling: 32 new tokens after contexts of growing length
        filler = tok("The court considered the record, the briefs, and the arguments of counsel. " * 400)["input_ids"]
        scale = []
        for ctx in (128, 512, 1024, 2048):
            pr = filler[:ctx]
            _, nc_lat = generate_no_cache(target, pr, 32, set())
            _, c_lat, c_bytes = generate_cache(target, pr, 32, set())
            scale.append({"context": ctx, "no_cache_ms_per_tok": 1e3 * sum(nc_lat) / len(nc_lat),
                          "cache_ms_per_tok": 1e3 * sum(c_lat[1:]) / len(c_lat[1:]),
                          "prefill_ms": 1e3 * c_lat[0], "kv_cache_mb": c_bytes / 2**20})
            print(f"[kv-scale] ctx {ctx}: no-cache {scale[-1]['no_cache_ms_per_tok']:.1f} ms/tok, "
                  f"cache {scale[-1]['cache_ms_per_tok']:.1f} ms/tok", flush=True)
        res["kv_scale"] = scale

        # --- 2. speculative decoding (both sides use the KV cache)
        spec = {}
        for name, p in PROMPTS.items():
            pr = chat(p)
            _sync(); t = time.perf_counter()
            base_out, base_lat, _ = generate_cache(target, pr, n_new, eos)
            _sync(); base_s = time.perf_counter() - t
            _sync(); t = time.perf_counter()
            d_out, d_lat, _ = generate_cache(draft, pr, n_new, eos)
            _sync(); draft_alone_s = time.perf_counter() - t
            rows = []
            for K in [int(k) for k in ks.split(",")]:
                out, st = generate_speculative(target, draft, pr, n_new, eos, K)
                rows.append({"K": K, **st, "tok_s": len(out) / st["total_s"], "speedup": (len(out) / st["total_s"]) / (len(base_out) / base_s),
                             "identical": out == base_out[:len(out)] and len(out) == len(base_out)})
                print(f"[spec] {name} K={K}: {rows[-1]['tok_s']:.1f} tok/s (target alone {len(base_out) / base_s:.1f}), "
                      f"accept {st['acceptance_rate']:.0%}, {st['tokens_per_target_call']:.2f} tok/target-call, "
                      f"identical={rows[-1]['identical']}", flush=True)
            spec[name] = {"tokens": len(base_out), "target_alone": {"total_s": base_s, "tok_s": len(base_out) / base_s},
                          "draft_alone": {"total_s": draft_alone_s, "tok_s": len(d_out) / draft_alone_s},
                          "runs": rows, "text": tok.decode(base_out, skip_special_tokens=True)}
        res["spec"] = spec

        # --- 3. same comparison with CUDA graphs (launch overhead removed)
        Ks = [int(k) for k in ks.split(",")]
        te = Engine(target, 1024, [1] + [k + 1 for k in Ks])
        de = Engine(draft, 1024, [1, 2])
        pr = chat(PROMPTS["list"])
        generate_cache_g(te, pr, 8, eos); generate_cache_g(de, pr, 8, eos)       # warm-up
        generate_speculative_g(te, de, pr, 8, eos, Ks[0])
        graphed = {}
        for name, p in PROMPTS.items():
            pr = chat(p)
            _sync(); t = time.perf_counter()
            base_out = generate_cache_g(te, pr, n_new, eos)
            _sync(); base_s = time.perf_counter() - t
            _sync(); t = time.perf_counter()
            d_out = generate_cache_g(de, pr, n_new, eos)
            _sync(); d_s = time.perf_counter() - t
            rows = []
            for K in Ks:
                out, st = generate_speculative_g(te, de, pr, n_new, eos, K)
                rows.append({"K": K, **st, "tok_s": len(out) / st["total_s"],
                             "speedup": (len(out) / st["total_s"]) / (len(base_out) / base_s),
                             "identical": out == base_out})
                print(f"[spec-graph] {name} K={K}: {rows[-1]['tok_s']:.1f} tok/s (target alone "
                      f"{len(base_out) / base_s:.1f}, draft alone {len(d_out) / d_s:.1f}), accept "
                      f"{st['acceptance_rate']:.0%}, speedup {rows[-1]['speedup']:.2f}x", flush=True)
            graphed[name] = {"tokens": len(base_out), "target_alone": {"tok_s": len(base_out) / base_s},
                             "draft_alone": {"tok_s": len(d_out) / d_s}, "runs": rows}
        res["spec_graphed"] = graphed
        del te, de

    # --- 4. exactness in fp32: bf16 rounding differs between 1-token and multi-token steps and can flip
    #        near-tie argmaxes; in fp32 "with" and "without" should agree token for token
    del target, draft
    torch.cuda.empty_cache()
    t32, d32 = build(TARGET, dev, torch.float32), build(DRAFT, dev, torch.float32)

    def first_diff(x, y):
        return next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))

    exact = {}
    with torch.no_grad():
        for name, p in PROMPTS.items():
            pr = chat(p)
            a, _ = generate_no_cache(t32, pr, 120, eos)
            b, _, _ = generate_cache(t32, pr, 120, eos)
            c, _ = generate_speculative(t32, d32, pr, 120, eos, 4)
            exact[name] = {"tokens": len(b), "no_cache_eq_cache": a == b, "spec_eq_target": c == b,
                           "no_cache_vs_cache_first_diff": first_diff(a, b), "spec_vs_target_first_diff": first_diff(c, b)}
            print(f"[fp32] {name}: no-cache==cache {a == b}, speculative==target {c == b}", flush=True)
    res["exact_fp32"] = exact

    res["wall_s"] = time.time() - t_start
    res["est_cost_usd"] = res["wall_s"] / 3600 * USD_PER_HOUR
    print(f"done in {res['wall_s']:.0f}s, ~${res['est_cost_usd']:.3f}", flush=True)
    return res


@app.local_entrypoint()
def main(n_new: int = 200, ks: str = "2,4,6,8"):
    import json
    res = run.remote(n_new, ks)
    with open("decoding_demo_results.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print("wrote decoding_demo_results.json")


# ============================================================ recordings for the Vercel replay demo
LONG_DOC_INSTRUCTION = "Summarize the following encyclopedia article in five bullet points.\n\n"


def _long_doc(tok, n_tokens: int = 1800) -> str:
    """About n_tokens of a public Wikipedia-derived article (WikiText-103 test split)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    f = hf_hub_download("Salesforce/wikitext", "wikitext-103-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
    lines = pq.read_table(f).column("text").to_pylist()
    starts = [i for i, l in enumerate(lines) if l.startswith(" = ") and not l.startswith(" = = ")]
    for a, b in zip(starts, starts[1:]):                  # first article long enough
        text = "".join(lines[a:b]).replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
        ids = tok(text)["input_ids"]
        if len(ids) >= n_tokens:
            return tok.decode(ids[:n_tokens])
    raise RuntimeError("no long article found")


def _rec_no_cache(m, prompt, n_new, eos):
    import time

    import torch
    seq, ev = list(prompt), []
    _sync(); t0 = time.perf_counter()
    for _ in range(n_new):
        nxt = int(m.forward(torch.tensor([seq], device=m.dev))[0, -1].argmax())
        _sync(); ev.append({"t": (time.perf_counter() - t0) * 1e3, "ids": [nxt]})
        seq.append(nxt)
        if nxt in eos:
            break
    return ev


def _rec_cache(m, prompt, n_new, eos):
    import time

    import torch
    cache = m.new_cache(len(prompt) + n_new + 8)
    _sync(); t0 = time.perf_counter()
    nxt = int(m.forward(torch.tensor([prompt], device=m.dev), cache)[0, -1].argmax())
    _sync(); ev = [{"t": (time.perf_counter() - t0) * 1e3, "ids": [nxt]}]
    while len(ev) < n_new and nxt not in eos:
        nxt = int(m.forward(torch.tensor([[nxt]], device=m.dev), cache)[0, -1].argmax())
        _sync(); ev.append({"t": (time.perf_counter() - t0) * 1e3, "ids": [nxt]})
    return ev


def _rec_target_g(e, prompt, n_new, eos):
    import time
    _sync(); t0 = time.perf_counter()
    e.prefill(prompt[:-1])
    ev, nxt = [], prompt[-1]
    while len(ev) < n_new:
        nxt = int(e.step([nxt])[-1].argmax())
        _sync(); ev.append({"t": (time.perf_counter() - t0) * 1e3, "ids": [nxt]})
        if nxt in eos:
            break
    return ev


def _rec_spec_g(te, de, prompt, n_new, eos, K):
    """One event per round: the accepted draft tokens plus the target's own token, emitted together."""
    import time
    seq = list(prompt)
    _sync(); t0 = time.perf_counter()
    te.prefill(seq[:-1]); de.prefill(seq[:-1])
    ev, n_out = [], 0
    while n_out < n_new:
        props, inp = [], seq[de.cache.length:]
        for _ in range(K):
            d = int(de.step(inp)[-1].argmax())
            props.append(d)
            inp = [d]
        tgt = te.step([seq[-1]] + props).argmax(-1).tolist()
        j = 0
        while j < K and props[j] == tgt[j]:
            j += 1
        new = props[:j] + [tgt[j]]
        base = len(seq)
        seq.extend(new)
        te.cache.length = base + j
        de.cache.length = min(de.cache.length, base + j)
        stop = next((i for i, x in enumerate(new) if x in eos), None)
        if stop is not None:
            new = new[:stop + 1]
        new = new[:n_new - n_out]
        n_out += len(new)
        _sync(); ev.append({"t": (time.perf_counter() - t0) * 1e3, "ids": new, "draft": min(j, len(new))})
        if stop is not None:
            break
    return ev


@app.function(image=image.pip_install("pyarrow==18.1.0"), gpu=GPU, timeout=45 * 60,
              volumes={"/root/.cache/huggingface": hf_cache})
def record(n_new: int = 200, n_new_long: int = 100, K: int = 4) -> dict:
    """fp32 so 'with' and 'without' produce identical text (verified per prompt below)."""
    import time

    import torch
    from transformers import AutoTokenizer

    t_start = time.time()
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(TARGET)
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    doc = _long_doc(tok)
    prompts = dict(PROMPTS)
    prompts["long_document"] = LONG_DOC_INSTRUCTION + doc
    target, draft = build(TARGET, dev, torch.float32), build(DRAFT, dev, torch.float32)
    hf_cache.commit()

    def chat(p):
        return tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True)

    def pack(events):
        """Attach the decoded text of each event's tokens (decoded incrementally, so multi-byte
        characters split across tokens come out right)."""
        ids = [i for e in events for i in e["ids"]]
        pieces, prev = [], ""
        for k in range(len(ids)):
            cur = tok.decode(ids[:k + 1], skip_special_tokens=True)
            pieces.append(cur[len(prev):])
            prev = cur
        res, k = [], 0
        for e in events:
            n = len(e["ids"])
            res.append({"t": round(e["t"], 2), "text": pieces[k:k + n], **({"draft": e["draft"]} if "draft" in e else {})})
            k += n
        return ids, res

    data = {"gpu": torch.cuda.get_device_name(), "dtype": "float32", "target": TARGET, "draft": DRAFT, "K": K,
            "prompts": {}}
    with torch.no_grad():
        w = chat(PROMPTS["list"])                                   # warm-up (eager kernels)
        _rec_cache(target, w, 4, eos); _rec_no_cache(target, w, 2, eos)
        for name, p in prompts.items():
            pr = chat(p)
            n = n_new_long if name == "long_document" else n_new
            # graphs attend over the whole pre-allocated cache, so size it for this prompt only
            te = Engine(target, len(pr) + n + K + 16, [1, K + 1])
            de = Engine(draft, len(pr) + n + K + 16, [1, 2])
            _rec_target_g(te, pr, 4, eos); _rec_spec_g(te, de, pr, 8, eos, K)   # warm-up
            nc_ids, nc = pack(_rec_no_cache(target, pr, n, eos))
            c_ids, c = pack(_rec_cache(target, pr, n, eos))
            t_ids, t = pack(_rec_target_g(te, pr, n, eos))
            s_ids, s = pack(_rec_spec_g(te, de, pr, n, eos, K))
            entry = {"prompt": p if name != "long_document" else LONG_DOC_INSTRUCTION + doc[:700] + " …",
                     "prompt_tokens": len(pr), "new_tokens": len(c_ids),
                     "kv": {"without": nc, "with": c, "identical": nc_ids == c_ids},
                     "spec": {"without": t, "with": s, "identical": t_ids == s_ids,
                              "accepted": sum(e.get("draft", 0) for e in s), "rounds": len(s)}}
            data["prompts"][name] = entry
            print(f"[rec] {name}: prompt {len(pr)} tok, {len(c_ids)} new | KV {nc[-1]['t']:.0f} ms -> {c[-1]['t']:.0f} ms "
                  f"(identical {nc_ids == c_ids}) | spec {t[-1]['t']:.0f} ms -> {s[-1]['t']:.0f} ms "
                  f"(identical {t_ids == s_ids}, {entry['spec']['accepted']}/{len(s) * K} drafts accepted)", flush=True)
            del te, de
            torch.cuda.empty_cache()
    data["wall_s"] = time.time() - t_start
    data["est_cost_usd"] = data["wall_s"] / 3600 * USD_PER_HOUR
    print(f"done in {data['wall_s']:.0f}s, ~${data['est_cost_usd']:.3f}", flush=True)
    return data


@app.local_entrypoint()
def demo_data(n_new: int = 200, n_new_long: int = 100, k: int = 4):
    import json
    import os
    data = record.remote(n_new, n_new_long, k)
    os.makedirs("demo-site", exist_ok=True)
    with open("demo-site/recordings.json", "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False)
    print("wrote demo-site/recordings.json")
