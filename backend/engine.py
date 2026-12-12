"""Windows Inkling inference using a shared llama.cpp context."""

from __future__ import annotations

import codecs
import math
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from native import Native, normalize

MODEL_ID = "thinkingmachines/Inkling-2-Mini-Base"


@dataclass
class SampleParams:
    n: int = 4
    max_tokens: int = 96
    temperature: float = 0.85
    top_p: float = 0.95
    min_p: float = 0.03
    top_k: int = 0
    repetition_penalty: float = 1.0
    top_logprobs: int = 10
    num_passes: int = 3
    loop_alpha: float = 0.0
    stop_strings: list[str] = field(default_factory=list)
    seed: int | None = None
    forced_first_token_id: int | None = None
    prepend_bos: bool = True


def _apply_repetition_penalty(
    logits: np.ndarray, history_ids: list[int], penalty: float
) -> np.ndarray:
    if penalty == 1.0 or not history_ids:
        return logits
    # Apply to last 128 tokens for speed and locality
    recent = list(set(history_ids[-128:]))
    idx = np.array(recent, dtype=np.int32)
    selected = logits[idx]
    adjusted = np.where(selected < 0, selected * penalty, selected / penalty)

    out = np.array(logits)
    out[idx] = adjusted
    return out


def _sample_one(lp, params, rng):
    if params.temperature <= 1e-5:
        return int(lp.argmax())
    weights = np.exp((lp - lp.max()) / params.temperature)
    ids = np.flatnonzero(weights >= params.min_p)
    if params.top_k and params.top_k < len(ids):
        cutoff = np.partition(weights[ids], -params.top_k)[-params.top_k]
        ids = ids[weights[ids] >= cutoff]
    if 0 < params.top_p < 1:
        ids = ids[np.argsort(-weights[ids])]
        cdf = np.cumsum(weights[ids], dtype=np.float64)
        ids = ids[: 1 + np.searchsorted(cdf, params.top_p * cdf[-1])]
    probs = weights[ids].astype(np.float64)
    return int(rng.choice(ids, p=probs / probs.sum()))


def _extract_token_stats(
    logprobs_1d: np.ndarray,
    chosen_id: int,
    top_k: int,
    decode_fn,
) -> dict[str, Any]:
    """Compute chosen token logprob/prob, Shannon entropy (bits), and top-K alternatives."""
    # Entropy in bits: H = -sum(p * log2(p))
    probs = np.exp(logprobs_1d)
    # Clamp to avoid 0 * -inf
    entropy_nats = -np.sum(np.where(probs > 1e-12, probs * logprobs_1d, 0.0))
    entropy_bits = float(entropy_nats.item()) / math.log(2.0)

    chosen_lp = float(logprobs_1d[chosen_id].item())
    chosen_p = math.exp(chosen_lp)

    k = max(1, min(top_k, int(logprobs_1d.shape[0])))
    # argpartition for fast top-k on 200k vocab
    part_idx = np.argpartition(-logprobs_1d, kth=k - 1)[:k]
    part_vals = logprobs_1d[part_idx]
    order = np.argsort(-part_vals)
    top_ids = part_idx[order].tolist()
    top_lps = part_vals[order].tolist()

    top_list = []
    for tid, tlp in zip(top_ids, top_lps):
        top_list.append(
            {
                "id": int(tid),
                "text": decode_fn(int(tid)),
                "logprob": round(float(tlp), 5),
                "prob": round(math.exp(float(tlp)), 6),
            }
        )

    return {
        "logprob": round(chosen_lp, 5),
        "prob": round(chosen_p, 6),
        "entropy": round(entropy_bits, 4),
        "top_k": top_list,
    }


class RawStreamDetokenizer:
    def __init__(self, model):
        self.model = model
        self.decoder = codecs.getincrementaldecoder("utf8")("backslashreplace")
        self.emitted = ""

    def add_token(self, token):
        segment = self.decoder.decode(self.model.piece(token))
        self.emitted += segment
        return segment


class PrefixCache(OrderedDict):
    def __init__(self, engine):
        super().__init__()
        self.engine = engine

    def clear(self):
        if self.engine.model:
            for lane in range(24):
                self.engine.model.copy(-1, lane)
        super().clear()

    def evict_oldest(self):
        if not self:
            return False
        _, (slot, _) = self.popitem(last=False)
        self.engine.model.copy(-1, slot)
        return True

    def save(self, passes, ids, lane, lp):
        key = passes, tuple(ids)
        if key in self:
            self.move_to_end(key)
            return
        if len(self) == 8:
            _, (slot, _) = self.popitem(last=False)
        else:
            used = {slot for slot, _ in self.values()}
            slot = next(i for i in range(16, 24) if i not in used)
        self.engine.model.copy(lane, slot)
        self[key] = slot, lp.copy()


class InklingLoomEngine:
    def __init__(self, model_id=MODEL_ID):
        self.model_id = model_id
        self.model = self.error = self.load_seconds = None
        self.status = "idle"
        self.default_num_passes = 3
        self.bos_token_id = self.eos_token_id = None
        self.prefix_cache = PrefixCache(self)
        self._gpu_lock = threading.Lock()

    def load_model(self):
        with self._gpu_lock:
            if self.status == "ready":
                return
            self.status, self.error = "loading", None
            start = time.perf_counter()
            try:
                self.model = Native(self.prefix_cache.evict_oldest)
                self.bos_token_id = self.model.bos if self.model.bos >= 0 else None
                self.eos_token_id = self.model.eos if self.model.eos >= 0 else None
                self.load_seconds = round(time.perf_counter() - start, 2)
                self.status = "ready"
            except Exception as exc:
                self.status, self.error = "error", str(exc)
                raise

    def get_status(self):
        return {
            "status": self.status,
            "contextTokens": self.model.limit if self.model else None,
            "sharedKV": self.model.shared if self.model else None,
            "error": self.error,
            "modelId": self.model_id,
            "loadSeconds": self.load_seconds,
            "defaultNumPasses": 3,
            "bosTokenId": self.bos_token_id,
            "eosTokenId": self.eos_token_id,
            "activeMemoryGb": round(self.model.active / 2**30, 2) if self.model else 0,
            "peakMemoryGb": round(self.model.peak / 2**30, 2) if self.model else 0,
            "prefixCacheEntries": len(self.prefix_cache),
            "prefixCacheMb": round(
                sum(
                    lp.nbytes + self.model.slot_bytes
                    for _, lp in list(self.prefix_cache.values())
                )
                / 2**20,
                1,
            ),
            "batchedDecode": self.model.batched if self.status == "ready" else None,
        }

    def decode_single_token(self, token_id):
        return self.model.piece(token_id).decode("utf8", "backslashreplace")

    def _new_stream_detokenizer(self):
        return RawStreamDetokenizer(self.model)

    def encode_prompt(self, text: str, prepend_bos: bool = True) -> list[int]:
        ids = self.model.encode(text)
        bos = self.bos_token_id
        if prepend_bos and bos is not None and (not ids or ids[0] != bos):
            ids = [int(bos)] + ids
        if not ids:
            if bos is not None:
                ids = [int(bos)]
            else:
                ids = self.model.encode("\n")
        return [int(x) for x in ids]

    def tokenize_text(
        self, text: str, prepend_bos: bool = False
    ) -> list[dict[str, Any]]:
        ids = self.encode_prompt(text, prepend_bos=prepend_bos)
        return [{"id": tid, "text": self.decode_single_token(tid)} for tid in ids]

    @contextmanager
    def _request(self):
        with self._gpu_lock:
            if self.status != "ready":
                raise RuntimeError("Model not ready")
            try:
                yield
            finally:
                for lane in range(16):
                    if self.model.lengths[lane]:
                        self.model.copy(-1, lane)

    def _prefill(self, ids, passes, lane=0):
        start = time.perf_counter()
        cache = self.prefix_cache
        key = max(
            (k for k in cache if k[0] == passes and tuple(ids[: len(k[1])]) == k[1]),
            key=lambda k: len(k[1]),
            default=None,
        )
        cached = 0
        if key:
            slot, lp = cache[key]
            cache.move_to_end(key)
            self.model.copy(slot, lane)
            cached = len(key[1])
        else:
            self.model.copy(-1, lane)
        # Keep the last complete chunk before a long prompt's tail so edits
        # can reuse it even when the full prompt no longer matches.
        for i in range(cached, len(ids), 128):
            end = min(i + 128, len(ids))
            checkpoint = end == len(ids) or (
                self.model.shared and end >= 512 and len(ids) - end <= 128
            )
            result = self.model.decode(passes, [lane], ids[i:end], checkpoint)
            if checkpoint:
                lp = result[0]
                cache.save(passes, ids[:end], lane, lp)
        return lp, lane, cached, round((time.perf_counter() - start) * 1000, 1)

    def probe_next_tokens(
        self,
        prompt_text: str,
        top_k: int = 12,
        loop_lens: bool = False,
        num_passes: int = 3,
        prepend_bos: bool = True,
    ) -> dict[str, Any]:
        """Return exact next-token probability distribution (and optional Loop-Lens Pass 1/2/3 comparison)."""

        with self._request():
            ids = self.encode_prompt(prompt_text, prepend_bos)
            start = time.perf_counter()
            rows = []
            for count in (1, 2, 3) if loop_lens else (num_passes,):
                lp, _, cached, ms = self._prefill(ids, count)
                stats = _extract_token_stats(
                    lp, lp.argmax(), top_k, self.decode_single_token
                )
                rows.append(
                    {
                        "numPasses": count,
                        "prefillMs": ms,
                        "entropy": stats["entropy"],
                        "topK": stats["top_k"],
                    }
                )
            if loop_lens:
                return {
                    "promptTokens": len(ids),
                    "totalMs": round((time.perf_counter() - start) * 1000, 1),
                    "passes": rows,
                }
            return dict(promptTokens=len(ids), cachedTokens=cached, **rows[0])

    def generate_branches_stream(self, prompt_text, params, cancel_event):
        return self._stream(prompt_text, params, cancel_event, False)

    def generate_loop_race_stream(self, prompt_text, params, cancel_event):
        return self._stream(prompt_text, params, cancel_event, True)

    def _stream(self, prompt_text, params, cancel_event, race):
        with self._request():
            start = time.perf_counter()
            prompt = self.encode_prompt(prompt_text, params.prepend_bos)
            rng = np.random.default_rng(
                None if params.seed is None else params.seed % 2**64
            )
            n = 4 if race else max(1, min(8, params.n))
            limit = max(1, min(512 if race else 1024, params.max_tokens))
            passes = list(range(1, 5)) if race else [params.num_passes] * n
            steer = (
                not race and abs(params.loop_alpha) > 1e-4 and params.num_passes != 1
            )
            if self.model.shared:
                # Equal-depth siblings share the prompt. Each race depth and
                # the pass-one steering reference have their own history.
                copies = n if race else 2 if steer else 1
                generated = n * (2 if steer else 1)
                needed = copies * len(prompt) + generated * (limit - 1)
                if needed > self.model.limit:
                    raise ValueError(
                        f"This request needs up to {needed} shared tokens. "
                        f"The pool holds {self.model.limit}. Shorten the prompt or reduce max tokens."
                    )
            outputs, baselines = {}, {}
            cached = 0
            for i in range(n):
                if race or i == 0:
                    outputs[i], _, cached, _ = self._prefill(prompt, passes[i], i)
                else:
                    self.model.copy(0, i)
                    outputs[i] = outputs[0]
            if steer:
                baselines[0] = self._prefill(prompt, 1, 8)[0]
                for i in range(1, n):
                    self.model.copy(8, 8 + i)
                    baselines[i] = baselines[0]
            mode = {"passLevels": passes} if race else {"numPasses": passes[0]}
            yield dict(
                type="meta",
                promptTokens=len(prompt),
                cachedTokens=0 if race else cached,
                prefillMs=round((time.perf_counter() - start) * 1000, 1),
                n=n,
                **mode,
            )
            streams = [self._new_stream_detokenizer() for _ in passes]
            histories = [[] for _ in passes]
            active = list(range(n))
            start = time.perf_counter()
            for step in range(limit):
                if cancel_event.is_set() or not active:
                    break
                if step:
                    ids = [histories[i][-1] for i in active]
                    if race:
                        for i, token in zip(active, ids):
                            outputs[i] = self.model.decode(passes[i], [i], [token])[0]
                    else:
                        outputs.update(
                            zip(active, self.model.decode(passes[0], active, ids))
                        )
                        if steer:
                            rows = self.model.decode(1, [8 + i for i in active], ids)
                            baselines.update(zip(active, rows))
                items = []
                for i in active.copy():
                    lp = outputs[i]
                    if steer:
                        lp = normalize(lp + params.loop_alpha * (lp - baselines[i]))
                    if (
                        not step
                        and not race
                        and params.forced_first_token_id is not None
                    ):
                        token = params.forced_first_token_id
                        if not 0 <= token < len(lp):
                            raise ValueError("Invalid forced token ID")
                    else:
                        sample = (
                            lp
                            if race
                            else _apply_repetition_penalty(
                                lp, prompt + histories[i], params.repetition_penalty
                            )
                        )
                        token = _sample_one(sample, params, rng)
                    stats = _extract_token_stats(
                        lp, token, params.top_logprobs, self.decode_single_token
                    )
                    segment = streams[i].add_token(token)
                    histories[i].append(token)
                    reason = None
                    if token == self.eos_token_id:
                        reason = "eos"
                    elif not race and any(
                        s and s in streams[i].emitted for s in params.stop_strings
                    ):
                        reason = "stop"
                    elif step + 1 == limit:
                        reason = "length"
                    if reason:
                        active.remove(i)
                        if step and not race:
                            self.prefix_cache.save(
                                passes[i], prompt + histories[i][:-1], i, outputs[i]
                            )
                    item = dict(
                        branchIndex=i,
                        tokenId=token,
                        text=segment,
                        tokenStr=self.decode_single_token(token),
                        finished=bool(reason),
                        finishReason=reason,
                        topK=stats.pop("top_k"),
                        **stats,
                    )
                    if race:
                        item["numPasses"] = passes[i]
                    items.append(item)
                yield {"type": "step", "step": step, "items": items}
            elapsed = max(time.perf_counter() - start, 1e-6)
            total = sum(map(len, histories))
            yield {
                "type": "done",
                "totalTokens": total,
                "tokensPerSec": round(total / elapsed, 1),
                "elapsedSec": round(elapsed, 2),
                "batched": self.model.batched and not race and n > 1,
                "cancelled": cancel_event.is_set(),
            }

    def compute_horizon(
        self,
        prompt_text: str,
        k: int = 4,
        rollout_tokens: int = 9,
        num_passes: int = 3,
        include_loop_delta: bool = True,
        prepend_bos: bool = True,
    ) -> dict[str, Any]:
        """Fast Multi-PV lookahead: take top-K next tokens and greedily roll each out in one GPU batch."""
        if self.status != "ready":
            raise RuntimeError(f"Model not ready (status={self.status})")

        k = max(1, min(8, int(k)))
        rollout_tokens = max(1, min(20, int(rollout_tokens)))
        num_passes = max(1, min(6, int(num_passes)))

        with self._request():
            t0 = time.perf_counter()
            prompt_ids = self.encode_prompt(prompt_text, prepend_bos=prepend_bos)
            lp_main, _, cached_len, _ = self._prefill(prompt_ids, num_passes)

            # Optional Pass-1 comparison for loop delta & KL divergence
            lp_p1 = None
            kl_bits = None
            if include_loop_delta and num_passes != 1:
                lp_p1 = self._prefill(prompt_ids, 1, 8)[0]
                probs_main = np.exp(lp_main)
                kl_nats = np.sum(
                    np.where(probs_main > 1e-12, probs_main * (lp_main - lp_p1), 0.0)
                )
                kl_bits = round(max(0.0, float(kl_nats.item()) / math.log(2.0)), 3)

            # Extract top-K initial tokens + entropy
            top_id = int(np.argmax(lp_main).item())
            stats = _extract_token_stats(lp_main, top_id, k, self.decode_single_token)
            candidates = stats["top_k"]

            # Batch-roll out each top-K candidate greedily
            detoks = [self._new_stream_detokenizer() for _ in candidates]
            cand_token_ids = [[c["id"]] for c in candidates]
            for i, c in enumerate(candidates):
                detoks[i].add_token(c["id"])

            if rollout_tokens > 1 and len(candidates) > 0:
                eos_id = self.eos_token_id
                for i in range(1, len(candidates)):
                    self.model.copy(0, i)
                cur_ids = [c["id"] for c in candidates]
                done_flags = [eos_id is not None and cid == eos_id for cid in cur_ids]

                for _ in range(rollout_tokens - 1):
                    if all(done_flags):
                        break
                    active = [i for i, done in enumerate(done_flags) if not done]
                    rows = self.model.decode(
                        num_passes, active, [cur_ids[i] for i in active]
                    )
                    for bi, ntid in zip(active, rows.argmax(axis=1).tolist()):
                        if eos_id is not None and ntid == eos_id:
                            done_flags[bi] = True
                            continue
                        cand_token_ids[bi].append(int(ntid))
                        detoks[bi].add_token(int(ntid))
                        cur_ids[bi] = int(ntid)

            items = []
            for i, c in enumerate(candidates):
                loop_delta = None
                p1_prob = None
                if lp_p1 is not None:
                    p1_prob = round(math.exp(float(lp_p1[c["id"]].item())), 6)
                    loop_delta = round(c["prob"] - p1_prob, 5)
                full_preview = detoks[i].emitted
                first_str = c["text"]
                rest = full_preview.removeprefix(first_str)
                items.append(
                    {
                        "tokenId": c["id"],
                        "tokenStr": first_str,
                        "prob": c["prob"],
                        "logprob": c["logprob"],
                        "p1Prob": p1_prob,
                        "loopDelta": loop_delta,
                        "preview": full_preview,
                        "continuation": rest,
                        "tokenIds": cand_token_ids[i],
                    }
                )

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return {
                "promptTokens": len(prompt_ids),
                "cachedTokens": cached_len,
                "elapsedMs": elapsed_ms,
                "numPasses": num_passes,
                "entropy": stats["entropy"],
                "klBits": kl_bits,
                "items": items,
            }

    def compute_loop_diff(
        self,
        prefix_text: str,
        target_token_ids: list[int],
        prepend_bos: bool = True,
    ) -> dict[str, Any]:
        """Compute exact per-token D_KL(P3 || P1) and Pass-1 vs Pass-3 probabilities for a node."""
        if self.status != "ready":
            raise RuntimeError(f"Model not ready (status={self.status})")
        if not target_token_ids:
            return {"tokens": [], "elapsedMs": 0.0}

        with self._request():
            t0 = time.perf_counter()
            ids = self.encode_prompt(prefix_text, prepend_bos)
            p1 = self._prefill(ids, 1, 0)[0]
            p3 = self._prefill(ids, 3, 1)[0]
            out = []
            for i, token in enumerate(target_token_ids):
                if not 0 <= token < self.model.size:
                    raise ValueError("Invalid target token ID")
                if i:
                    prev = [target_token_ids[i - 1]]
                    p1 = self.model.decode(1, [0], prev)[0]
                    p3 = self.model.decode(3, [1], prev)[0]
                probs = np.exp(p3)
                kl = np.sum(np.where(probs > 1e-12, probs * (p3 - p1), 0.0)) / math.log(
                    2
                )
                a, b = math.exp(p1[token]), math.exp(p3[token])
                first, last = int(p1.argmax()), int(p3.argmax())
                out.append(
                    {
                        "tokenId": token,
                        "klBits": round(max(0.0, float(kl)), 4),
                        "p1Prob": round(a, 6),
                        "p3Prob": round(b, 6),
                        "probDelta": round(b - a, 6),
                        "top1Changed": first != last,
                        "p1Top1": self.decode_single_token(first),
                        "p3Top1": self.decode_single_token(last),
                    }
                )
            return {
                "elapsedMs": round((time.perf_counter() - t0) * 1000, 1),
                "tokens": out,
            }

    def compute_cone(
        self,
        prompt_text: str,
        depth: int = 3,
        max_children: int = 3,
        top_p: float = 0.85,
        num_passes: int = 3,
        prepend_bos: bool = True,
    ) -> dict[str, Any]:
        """Local Logitloom: expand a bounded recursive token probability cone from the cursor."""
        if self.status != "ready":
            raise RuntimeError(f"Model not ready (status={self.status})")

        depth = max(1, min(4, int(depth)))
        max_children = max(1, min(5, int(max_children)))
        num_passes = max(1, min(6, int(num_passes)))

        with self._request():
            t0 = time.perf_counter()
            expansions = 0
            max_expansions = 36
            prompt_ids = self.encode_prompt(prompt_text, prepend_bos=prepend_bos)
            root_lp, root_cache, cached_len, _ = self._prefill(prompt_ids, num_passes)

            def select_children(lp: np.ndarray) -> tuple[float, list[dict[str, Any]]]:
                top_id = int(np.argmax(lp).item())
                stats = _extract_token_stats(
                    lp, top_id, max_children, self.decode_single_token
                )
                chosen = []
                cum = 0.0
                for opt in stats["top_k"]:
                    chosen.append(opt)
                    cum += opt["prob"]
                    if cum >= top_p and len(chosen) >= 1:
                        break
                return stats["entropy"], chosen

            def build_level(
                lp: np.ndarray, cache: int, cur_depth: int, parent_cum: float
            ) -> tuple[float, list[dict[str, Any]]]:
                nonlocal expansions
                ent, opts = select_children(lp)
                nodes = []
                for opt in opts:
                    cum_p = parent_cum * opt["prob"]
                    node = {
                        "tokenId": opt["id"],
                        "text": opt["text"],
                        "prob": opt["prob"],
                        "logprob": opt["logprob"],
                        "cumProb": round(cum_p, 6),
                        "entropy": None,
                        "children": [],
                    }
                    if (
                        cur_depth < depth
                        and expansions < max_expansions
                        and cum_p >= 0.01
                    ):
                        expansions += 1
                        child_cache = cur_depth
                        self.model.copy(cache, child_cache)
                        child_lp = self.model.decode(
                            num_passes, [child_cache], [opt["id"]]
                        )[0]
                        child_ent, grandkids = build_level(
                            child_lp, child_cache, cur_depth + 1, cum_p
                        )
                        node["entropy"] = child_ent
                        node["children"] = grandkids
                    nodes.append(node)
                return ent, nodes

            root_ent, root_children = build_level(root_lp, root_cache, 1, 1.0)
            return {
                "promptTokens": len(prompt_ids),
                "cachedTokens": cached_len,
                "elapsedMs": round((time.perf_counter() - t0) * 1000.0, 1),
                "numPasses": num_passes,
                "entropy": root_ent,
                "expansions": expansions,
                "children": root_children,
            }
