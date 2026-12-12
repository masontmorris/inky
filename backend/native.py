"""One llama context. Working sequences 0..15, snapshots 16..23, CUDA scratch 24..27."""

import ctypes as c
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

P, I = c.c_void_p, c.c_int


def normalize(x):
    shifted = x - x.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


class Native:
    def __init__(self, evict_prefix=None):
        self.evict_prefix = evict_prefix
        path = Path(
            os.getenv(
                "INKY_DLL", Path(__file__).resolve().parents[1] / "native/bin/inky.dll"
            )
        ).resolve()
        model = Path(os.environ["INKY_MODEL"])
        if not model.is_file():
            raise FileNotFoundError(model)
        self.directory = os.add_dll_directory(str(path.parent))
        self.dll = dll = c.CDLL(str(path))
        cpu = os.getenv("INKY_CPU") == "1"
        if not cpu:
            self.cuda = c.CDLL(str(path.with_name("ggml-cuda.dll")))
            backend = c.CDLL(str(path.with_name("ggml.dll")))
            backend.ggml_backend_load.restype = P
            if not backend.ggml_backend_load(
                str(path.with_name("ggml-cuda.dll")).encode()
            ):
                raise RuntimeError("Failed to load ggml-cuda.dll")
        for name, result, *args in [
            ("inky_open", P, c.c_char_p, I, I, I, I),
            ("inky_limit", I, P),
            ("inky_memory", c.c_size_t, P, I),
            ("inky_close", None, P),
            ("inky_vocab", P, P),
            ("inky_copy", I, P, I, I),
            ("inky_decode", I, P, I, I, P, P, P, P),
            ("llama_vocab_n_tokens", I, P),
            ("llama_vocab_bos", I, P),
            ("llama_vocab_eos", I, P),
            ("llama_tokenize", I, P, c.c_char_p, I, P, I, c.c_bool, c.c_bool),
            ("llama_token_to_piece", I, P, I, P, I, I, c.c_bool),
        ]:
            fn = getattr(dll, name)
            fn.restype, fn.argtypes = result, args
        self.shared = os.getenv("INKY_ISOLATED") != "1"
        self.capacity = int(os.getenv("INKY_CTX", "12288" if self.shared else "8192"))
        if not 512 <= self.capacity <= 131072:
            raise ValueError("INKY_CTX must be 512..131072")
        self.fixed_width = not cpu
        self.spill = os.getenv("INKY_SPILL", "1") == "1"
        self._open(model, cpu)
        if self.shared and not self.batched:
            print(
                "[inky] Retrying with isolated KV streams after batch drift.",
                flush=True,
            )
            self.close()
            self.shared = False
            self.capacity = min(self.capacity, 8192)
            self._open(model, cpu)
        if not self.batched:
            print(
                "[inky] Four-lane logits drifted from independent decode. Using sequential lanes.",
                flush=True,
            )

    def _open(self, model, cpu):
        dll = self.dll
        self.handle = dll.inky_open(
            str(model).encode(), self.capacity, cpu, self.spill, self.shared
        )
        if not self.handle:
            raise RuntimeError(
                "Inkling load failed. Check llama logs and available memory."
            )
        self.limit = dll.inky_limit(self.handle)
        self.active = self.peak = 0
        self.slot_bytes = dll.inky_memory(self.handle, 1) // 28
        self.vocab = dll.inky_vocab(self.handle)
        self.piece = lru_cache(maxsize=65536)(self._piece)
        self.size = dll.llama_vocab_n_tokens(self.vocab)
        self.bos = dll.llama_vocab_bos(self.vocab)
        self.eos = dll.llama_vocab_eos(self.vocab)
        self.lengths = [0] * 28
        self.batched = True
        try:
            self.batched = self._check_batch()
        except Exception:
            self.close()
            raise

    def _check_batch(self):
        ids = self.encode("The quick brown fox")
        tokens = [
            self.encode(word)[0] for word in (" ran", " walked", " jumped", " stopped")
        ]
        try:
            self.decode(3, [0], ids)
            for lane in range(1, 5):
                self.copy(0, lane)
            batch = self.decode(3, [0, 1, 2, 3], tokens)
            for lane, token in enumerate(tokens):
                self.copy(4, 5)
                ref = self.decode(3, [5], [token])[0]
                kl = float(np.exp(ref) @ (ref - batch[lane]))
                if (
                    not np.isfinite(kl)
                    or kl > 0.002
                    or ref.argmax() != batch[lane].argmax()
                ):
                    return False
            for lane in range(4):
                self.copy(4, lane)
            same = self.decode(3, [0, 1, 2, 3], [tokens[0]] * 4)
            return bool(np.allclose(same, same[0], atol=1e-4))
        finally:
            for lane in range(6):
                self.copy(-1, lane)

    def close(self):
        if self.handle:
            self.dll.inky_close(self.handle)
            self.handle = None

    def encode(self, text):
        data = text.encode()
        tokens = (I * (len(data) + 8))()
        n = self.dll.llama_tokenize(
            self.vocab, data, len(data), tokens, len(tokens), False, True
        )
        if n < 0:
            raise ValueError("Tokenization failed")
        return tokens[:n]

    def _piece(self, token):
        if not 0 <= token < self.size:
            raise ValueError("Invalid token ID")
        buf = c.create_string_buffer(128)
        n = self.dll.llama_token_to_piece(self.vocab, token, buf, len(buf), 0, True)
        if n < 0:
            buf = c.create_string_buffer(-n)
            n = self.dll.llama_token_to_piece(self.vocab, token, buf, len(buf), 0, True)
        if n < 0:
            raise ValueError("Token decoding failed")
        return buf.raw[:n]

    def copy(self, src, dst):
        if src == dst:
            return
        if self.dll.inky_copy(self.handle, src, dst):
            raise RuntimeError("Failed to copy llama sequence")
        self.lengths[dst] = self.lengths[src] if src >= 0 else 0

    def decode(self, passes, lanes, ids, output=True):
        if self.fixed_width and self.batched and len(lanes) == len(ids):
            # Keep CUDA kernel selection independent of EOS and sibling count.
            chunks = []
            for start in range(0, len(ids), 4):
                group = lanes[start : start + 4]
                tokens = ids[start : start + 4]
                if len(group) == 4 and group == list(range(group[0], group[0] + 4)):
                    chunks.append(self._decode(passes, group, tokens))
                    continue
                scratch = [24, 25, 26, 27]
                try:
                    for j, dst in enumerate(scratch):
                        self.copy(group[j % len(group)], dst)
                    rows = self._decode(
                        passes, scratch, [tokens[j % len(group)] for j in range(4)]
                    )
                    for src, dst in zip(scratch, group):
                        self.copy(src, dst)
                    chunks.append(rows[: len(group)])
                finally:
                    for dst in scratch:
                        self.copy(-1, dst)
            return chunks[0] if len(chunks) == 1 else np.vstack(chunks)
        return self._decode(passes, lanes, ids, output)

    def _decode(self, passes, lanes, ids, output=True):
        n = len(ids)
        prefill = len(lanes) == 1
        if not 0 < n <= 128 or not (prefill or len(lanes) == n == len(set(lanes))):
            raise ValueError("Expected one prompt or one token per distinct lane")
        if min(ids) < 0 or max(ids) >= self.size:
            raise ValueError("Invalid token ID")
        if not prefill and not self.batched:
            return np.vstack(
                [
                    self.decode(passes, [lane], [token])
                    for lane, token in zip(lanes, ids)
                ]
            )
        positions = [self.lengths[lane] for lane in lanes]
        if prefill:
            positions = range(positions[0], positions[0] + n)
            lanes = lanes * n
        if max(positions) >= self.limit:
            raise ValueError(
                f"Context limit is {self.limit} tokens per lane. Shorten the prompt or raise INKY_CTX."
            )
        buf = I * n
        rows = (
            np.empty((1 if prefill else n, self.size), dtype=np.float32)
            if output
            else None
        )
        args = (
            self.handle,
            passes,
            n,
            buf(*ids),
            buf(*lanes),
            buf(*positions),
            rows.ctypes.data if output else None,
        )
        rc = self.dll.inky_decode(*args)
        # Only code 1 guarantees a rolled-back allocation failure.
        while rc == 1 and self.shared and self.evict_prefix and self.evict_prefix():
            rc = self.dll.inky_decode(*args)
        if rc == 1:
            raise ValueError(
                "Active branches filled the KV cache. Shorten the prompt or use fewer branches."
            )
        if rc:
            raise RuntimeError(f"llama_decode returned {rc}")
        self.active = self.dll.inky_memory(self.handle, 0)
        self.peak = max(self.peak, self.active)
        for lane in lanes:
            self.lengths[lane] += 1
        if output:
            return normalize(rows)
