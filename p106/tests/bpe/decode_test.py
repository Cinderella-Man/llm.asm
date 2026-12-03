#!/usr/bin/env python3
"""Every token back to text: upstream's decode_token_piece (bpe_harness dec) against a transcription of llama.cpp's
token_to_piece for byte-level BPE vocabularies (src/llama-vocab.cpp: control and unknown tokens give nothing unless
special text is asked for, user-defined tokens their text as it is, normal tokens their text through the byte map,
llama_decode_text, unused entries nothing). Exit 1 if any normal or user-defined token differs; control tokens and
unused entries are reported.

  GGUFPY=... decode_test.py <harness> <vocab.gguf>
"""
import os
import struct
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpe_ref  # noqa: E402


def main():
    harness, vocab = sys.argv[1:3]
    _, toks, types = bpe_ref.load_bpe(vocab)
    inv = {c: b for b, c in bpe_ref.byte_map().items()}
    ids = list(range(len(toks)))
    blob = subprocess.run([harness, vocab, "dec"], input=struct.pack(f"<{len(ids)}I", *ids),
                          capture_output=True, check=True).stdout
    got, at = [], 0
    for _ in ids:
        n = struct.unpack_from("<I", blob, at)[0]
        got.append(blob[at + 4: at + 4 + n])
        at += 4 + n
    bad = {"normal": 0, "user-defined": 0}
    ctl_text = ctl_special = unused_text = 0
    first = []
    for i, t in enumerate(toks):
        kind = types[i]
        if kind in (2, 3):                       # control, unknown
            ctl_text += got[i] != b""
            ctl_special += got[i] == t.encode()
            continue
        if kind == 5:                            # unused: no branch of the BPE case takes it
            unused_text += got[i] != b""
            continue
        if kind == 4:
            want = t.encode()
            key = "user-defined"
        else:
            want = b"".join(bytes([inv[c]]) if c in inv else ("[UNK_BYTE_0x" + c.encode().hex() + t + "]").encode()
                            for c in t)
            key = "normal"
        if got[i] != want:
            bad[key] += 1
            if len(first) < 4:
                first.append((i, t, got[i], want))
    n_ctl = sum(1 for k in types if k in (2, 3))
    n_unused = sum(1 for k in types if k == 5)
    n_norm = sum(1 for k in types if k not in (2, 3, 4, 5))
    n_user = sum(1 for k in types if k == 4)
    print(f"{len(toks)} tokens back to text: {n_norm} normal ones, {bad['normal']} differing; {n_user} user-defined, "
          f"{bad['user-defined']} differing; {n_ctl} control tokens, upstream gives their text for {ctl_special} "
          f"(llama.cpp only when special text is asked for, else nothing); {n_unused} unused entries, upstream gives "
          f"text for {unused_text} (llama.cpp nothing)")
    for x in first:
        print("  ", x)
    sys.exit(1 if bad["normal"] or bad["user-defined"] else 0)


if __name__ == "__main__":
    main()
