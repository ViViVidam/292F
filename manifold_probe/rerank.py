"""
RankLLaMA-7B (castorini/rankllama-v1-7b-lora-passage) scores for (query, doc) pairs.
Input format follows Tevatron's rankllama inference:
  tokenizer('query: ' + q, 'document: ' + title + ' ' + text, truncation='only_second', max_length=L-1) + [eos]
pad = unk (right padding) so LlamaForSequenceClassification pools the eos token; score = logit.
Reads pairs.jsonl, writes the same rows with an added 'rerank' field.
"""
import argparse
import json
import time

import numpy as np
import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE = 'meta-llama/Llama-2-7b-hf'
LORA = 'castorini/rankllama-v1-7b-lora-passage'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max_len', type=int, default=512)
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--threads', type=int, default=48)
    ap.add_argument('--limit', type=int, default=None, help='only score the first N pairs (benchmark)')
    args = ap.parse_args()
    dev = args.device
    if dev == 'cpu':
        torch.set_num_threads(args.threads)

    tok = AutoTokenizer.from_pretrained(BASE)
    tok.pad_token = tok.unk_token
    tok.padding_side = 'right'
    rows = [json.loads(l) for l in open(args.pairs)][:args.limit]
    q = [f"query: {r['query'].strip()}".strip() for r in rows]
    d = [f"document: {r['title'].strip()} {r['text'].strip()}".strip() for r in rows]
    enc = tok(q, d, padding=False, truncation='only_second', max_length=args.max_len - 1,
              return_attention_mask=False, return_token_type_ids=False, add_special_tokens=True)
    ids = [x + [tok.eos_token_id] for x in enc['input_ids']]
    print(f'{len(rows)} pairs, mean len {np.mean([len(x) for x in ids]):.1f}, max {max(len(x) for x in ids)}', flush=True)
    print('example:', repr(tok.decode(ids[0])[:300]), flush=True)

    base = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=1,
                                                              torch_dtype=torch.float16 if dev == 'cuda' else torch.float32)
    model = PeftModel.from_pretrained(base, LORA).merge_and_unload()
    model.config.pad_token_id = tok.pad_token_id
    model = model.to(dev).eval()
    t0 = time.time()

    scores = np.zeros(len(rows), dtype=np.float32)
    order = np.argsort([-len(x) for x in ids])
    with torch.no_grad():
        for s in tqdm(range(0, len(order), args.batch_size), mininterval=30):
            idx = order[s:s + args.batch_size]
            batch = tok.pad({'input_ids': [ids[i] for i in idx]}, padding='longest', return_tensors='pt')
            for attempt in range(60):
                try:
                    out = model(**{k: v.to(dev) for k, v in batch.items()}).logits[:, 0].float().cpu().numpy()
                    break
                except torch.OutOfMemoryError:
                    # shared GPU: someone else took memory; back off and retry this batch
                    torch.cuda.empty_cache()
                    print(f'OOM at batch {s}, retry {attempt + 1} in 60s', flush=True)
                    time.sleep(60)
            else:
                raise RuntimeError('persistent OOM')
            scores[idx] = out
    print(f'scored {len(rows)} pairs in {time.time() - t0:.0f}s', flush=True)
    with open(args.out, 'w') as f:
        for r, s in zip(rows, scores):
            r = {k: v for k, v in r.items() if k not in ('query', 'title', 'text')}
            r['rerank'] = float(s)
            f.write(json.dumps(r) + '\n')
    print('saved', args.out)


if __name__ == '__main__':
    main()
