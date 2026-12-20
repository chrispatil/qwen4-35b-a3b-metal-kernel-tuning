#!/usr/bin/env python3
"""Synthetic A/B/A reproducer for the single-slot host prompt cache case (no private text). Client only: it does not start a server.

Start llama-server yourself (hybrid/recurrent model, one slot), once per arm, e.g.
  arm default:  llama-server -m MODEL -c 65536 -np 1 --cache-ram 4096
  arm sim0:     llama-server -m MODEL -c 65536 -np 1 --cache-ram 4096 --slot-prompt-similarity 0
and run, against each fresh server:
  python3 harness/s3a_repro.py run --url http://127.0.0.1:8084 --label default --out default.json
  python3 harness/s3a_repro.py compare default.json sim0.json

Two synthetic conversations, A and B, share a long prefix (default 19,300 tokens) and differ in their tails (A 1,800, B 600). The sequence is
A, B, A2 (A + a follow-up), B2 (B + a follow-up), greedy, 8 new tokens, cache_prompt on. The prompts are tokenized once with the server's /tokenize
(add_special false) and sent to /completion as token arrays, so the prompt the server sees is exactly the one counted here; the run stops if
the server's cache_n + prompt_n differs from that count (e.g. a BOS added). It prints, per request, the prompt tokens, cache_n (tokens reused),
prompt_n (tokens processed) and the server's prompt time, plus the LCP between each prompt and the previous one, so the similarity the slot rule
sees is visible. The output file holds counts, timings and a hash of the 8 generated ids, not the ids. Use a fresh server per arm; the script cannot check that. Expected on a hybrid model with the default
settings: A2 and B2 get cache_n 0; with --slot-prompt-similarity 0 they restore from the host cache. Observations, not benchmarks."""
import argparse, hashlib, json, os, random, sys, urllib.request

SYLL = ["ba", "ke", "do", "mi", "ru", "sa", "to", "ne", "li", "vo", "pa", "ze", "ku", "ho", "fi", "gra", "ple", "tri", "sto", "bre"]


def words(rng, n):
    return " ".join("".join(rng.choice(SYLL) for _ in range(rng.randint(2, 4))) for _ in range(n))


def post(url, path, body, timeout=900):
    req = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def make_tokenizer(url):
    return lambda text: post(url, "/tokenize", {"content": text, "add_special": False})["tokens"]


def build_text(tokenize, n_tokens, seed, head):
    """Synthetic text of n_tokens tokens (exact when tokenize of the text is additive at the join; checked by the caller on the full prompt)."""
    rng = random.Random(seed)
    text = head
    n = len(tokenize(text))
    ratio = max(1.0, len(tokenize(words(random.Random(seed + 1), 400))) / 400)
    while n < n_tokens:
        text += " " + words(rng, max(1, int((n_tokens - n) / ratio)))
        n = len(tokenize(text))
    # trim words from the end until it is not over
    parts = text.split(" ")
    while n > n_tokens and parts:
        parts.pop()
        n = len(tokenize(" ".join(parts)))
    return " ".join(parts)


def build_prompts(tokenize, shared=19300, tail_a=1800, tail_b=600, follow=190, follow_b=50, seed=7):
    prefix = build_text(tokenize, shared, seed, "System notes.")
    a = prefix + "\n\nSession A.\n" + build_text(tokenize, tail_a, seed + 10, "Task A:")
    b = prefix + "\n\nSession B.\n" + build_text(tokenize, tail_b, seed + 20, "Task B:")
    a2 = a + "\n\nFollow-up A:\n" + build_text(tokenize, follow, seed + 30, "Next A:")
    b2 = b + "\n\nFollow-up B:\n" + build_text(tokenize, follow_b, seed + 40, "Next B:")
    return [("A", a), ("B", b), ("A2", a2), ("B2", b2)]


def lcp(x, y):
    n = 0
    for p, q in zip(x, y):
        if p != q:
            break
        n += 1
    return n


def run(url, label, shared, tail_a, tail_b, n_predict, tokenize=None, complete=None):
    tokenize = tokenize or make_tokenizer(url)
    complete = complete or (lambda body: post(url, "/completion", body))
    rows, prev = [], None
    for name, prompt in build_prompts(tokenize, shared, tail_a, tail_b):
        ids = tokenize(prompt)
        o = complete({"prompt": ids, "n_predict": n_predict, "temperature": 0, "top_k": 1, "cache_prompt": True, "return_tokens": True})
        t = o["timings"]
        if t["cache_n"] + t["prompt_n"] != len(ids) or t["prompt_ms"] <= 0:
            raise SystemExit(f"{name}: server counted cache_n {t['cache_n']} + prompt_n {t['prompt_n']} tokens, the client {len(ids)} (or no prompt time): stopping")
        gen = o.get("tokens", [])
        rows.append({"request": name, "prompt_tokens": len(ids), "lcp_with_previous": lcp(prev, ids) if prev else 0,
                     "cache_n": t["cache_n"], "prompt_n": t["prompt_n"], "prompt_ms": t["prompt_ms"],
                     "n_generated": len(gen), "ids_sha256": hashlib.sha256(json.dumps(gen).encode()).hexdigest()[:16]})
        prev = ids
        print(f"{name:3s} prompt {len(ids):6d}  lcp_prev {rows[-1]['lcp_with_previous']:6d}  cache_n {t['cache_n']:6d}  prompt_n {t['prompt_n']:6d}  prompt {t['prompt_ms'] / 1000:7.2f} s", flush=True)
    return {"label": label, "n_predict": n_predict, "requests": rows}


def compare(a, b):
    names = [x["request"] for x in a["requests"]]
    if names != [y["request"] for y in b["requests"]] or names != ["A", "B", "A2", "B2"]:
        raise SystemExit("the two files do not hold the same request sequence A, B, A2, B2")
    if [x["prompt_tokens"] for x in a["requests"]] != [y["prompt_tokens"] for y in b["requests"]]:
        raise SystemExit("the prompts differ in length between the two files (different --shared/--tail values?)")
    out = []
    for x, y in zip(a["requests"], b["requests"]):
        out.append(f"{x['request']:3s} cache_n {x['cache_n']:6d} / {y['cache_n']:6d}  prompt s {x['prompt_ms'] / 1000:6.2f} / {y['prompt_ms'] / 1000:6.2f}  generated ids {'equal' if x['ids_sha256'] == y['ids_sha256'] else 'DIFFERENT'}")
    return "\n".join([f"{a['label']} / {b['label']}"] + out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--url", default="http://127.0.0.1:8084")
    r.add_argument("--label", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--shared", type=int, default=19300)
    r.add_argument("--tail-a", type=int, default=1800)
    r.add_argument("--tail-b", type=int, default=600)
    r.add_argument("--n-predict", type=int, default=8)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        if os.path.exists(a.out):
            raise SystemExit(f"{a.out} exists; choose a new --out")
        res = run(a.url, a.label, a.shared, a.tail_a, a.tail_b, a.n_predict)
        json.dump(res, open(a.out, "w"), indent=1)
    else:
        print(compare(json.load(open(a.a)), json.load(open(a.b))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
