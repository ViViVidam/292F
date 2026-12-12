"""
Re-score pairs whose RankLLaMA score came out non-finite (fp16 overflow in a few long inputs).
Each such pair is scored alone (batch 1, no padding) in fp16; if still non-finite, in bf16.
Also re-scores a few finite pairs alone in fp16 and bf16 to show batch/padding and dtype effects are negligible.
Rewrites --scored in place (rows are in the same order as --pairs, as rerank.py writes them).
"""
import argparse
import json
import math

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE = 'meta-llama/Llama-2-7b-hf'
LORA = 'castorini/rankllama-v1-7b-lora-passage'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', nargs='+', required=True)
    ap.add_argument('--scored', nargs='+', required=True)
    ap.add_argument('--max_len', type=int, default=512)
    ap.add_argument('--n_control', type=int, default=20)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(BASE)
    tok.pad_token = tok.unk_token

    def ids_of(r):
        e = tok(f"query: {r['query'].strip()}".strip(), f"document: {r['title'].strip()} {r['text'].strip()}".strip(),
                truncation='only_second', max_length=args.max_len - 1, return_attention_mask=False,
                return_token_type_ids=False, add_special_tokens=True)
        return e['input_ids'] + [tok.eos_token_id]

    jobs = []
    rng = np.random.default_rng(0)
    for pf, sf in zip(args.pairs, args.scored):
        pairs = [json.loads(l) for l in open(pf)]
        scored = [json.loads(l) for l in open(sf)]
        assert len(pairs) == len(scored)
        for p, s in zip(pairs, scored):
            assert (p['qid'], p['docid'], p['band']) == (s['qid'], s['docid'], s['band'])
        bad = [i for i, s in enumerate(scored) if not math.isfinite(s['rerank'])]
        good = [i for i, s in enumerate(scored) if math.isfinite(s['rerank'])]
        ctrl = list(rng.choice(good, min(args.n_control, len(good)), replace=False))
        jobs.append((sf, pairs, scored, bad, ctrl))
        print(f'{sf}: {len(bad)} non-finite of {len(scored)}', flush=True)

    base = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=1, torch_dtype=torch.float16)
    model = PeftModel.from_pretrained(base, LORA).merge_and_unload()
    model.config.pad_token_id = tok.pad_token_id
    model = model.cuda().eval()

    @torch.no_grad()
    def score1(r):
        x = torch.tensor([ids_of(r)], device='cuda')
        return float(model(input_ids=x, attention_mask=torch.ones_like(x)).logits[0, 0].float())

    fp16 = {}
    for sf, pairs, scored, bad, ctrl in jobs:
        for i in bad + ctrl:
            fp16[(sf, i)] = score1(pairs[i])
    model = model.to(torch.bfloat16)
    bf16 = {}
    for sf, pairs, scored, bad, ctrl in jobs:
        for i in bad + ctrl:
            bf16[(sf, i)] = score1(pairs[i])

    for sf, pairs, scored, bad, ctrl in jobs:
        d_batch = [abs(fp16[(sf, i)] - scored[i]['rerank']) for i in ctrl]
        d_dtype = [abs(bf16[(sf, i)] - fp16[(sf, i)]) for i in ctrl]
        print(f'{sf} control ({len(ctrl)} finite pairs): |fp16 alone - fp16 batched| max {max(d_batch):.4f}; '
              f'|bf16 - fp16| mean {np.mean(d_dtype):.4f} max {max(d_dtype):.4f}; '
              f'rerank std in file {np.nanstd([s["rerank"] for s in scored]):.3f}', flush=True)
        n16 = nbf = nfail = 0
        for i in bad:
            if math.isfinite(fp16[(sf, i)]):
                scored[i]['rerank'], scored[i]['rerank_fix'] = fp16[(sf, i)], 'fp16_alone'; n16 += 1
            elif math.isfinite(bf16[(sf, i)]):
                scored[i]['rerank'], scored[i]['rerank_fix'] = bf16[(sf, i)], 'bf16'; nbf += 1
            else:
                nfail += 1
        print(f'{sf}: fixed {n16} with fp16 alone, {nbf} with bf16, {nfail} still non-finite', flush=True)
        with open(sf, 'w') as f:
            for s in scored:
                f.write(json.dumps(s) + '\n')


if __name__ == '__main__':
    main()
