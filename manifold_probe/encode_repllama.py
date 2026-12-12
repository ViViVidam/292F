"""
fp16 re-implementation of encode.py (DualRepLLaMA, sep=False) that fits a 24GB GPU.

Exactly the same input format as data.py / EncodeDataset:
  query  : [bos] + tok('query: ' + q)[:max_len-3] + [eos]
  passage: [bos] + tok('passage: ' + title + ' ' + text)[:max_len-3] + [eos]
representation = l2-normalized last-layer hidden state of the last (eos) token.
Output pickle: (np.float32 [n, 4096], list of ids), same as encode.py.

input jsonl: {"id":..., "text":...} for queries, {"id":..., "title":..., "text":...} for passages
"""
import argparse
import json
import pickle

import numpy as np
import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoTokenizer, LlamaModel

CKPT = '/mnt/storage/wentai/checkpoint/repllama/llama-8b/model'
BASE = 'meta-llama/Meta-Llama-3-8B'


def load_model(device='cuda'):
    dtype = torch.float16 if device == 'cuda' else torch.float32
    base = LlamaModel.from_pretrained(BASE, torch_dtype=dtype, attn_implementation='sdpa')
    model = PeftModel.from_pretrained(base, CKPT).merge_and_unload()
    model.config.pad_token_id = 0
    return model.to(device).eval()


def build_inputs(tok, records, kind, max_len):
    out = []
    for r in records:
        if kind == 'query':
            raw = 'query: ' + r['text']
        else:
            raw = 'passage: ' + r['title'] + ' ' + r['text']
        ids = tok.encode(raw, add_special_tokens=False, max_length=max_len - 3, truncation=True)
        enc = tok.prepare_for_model(ids + [tok.eos_token_id], max_length=max_len, truncation='only_first',
                                    padding=False, return_token_type_ids=False)
        out.append(enc['input_ids'])
    return out


@torch.no_grad()
def encode(model, tok, input_ids, batch_size, device='cuda'):
    order = np.argsort([-len(x) for x in input_ids])  # long first: OOM shows up immediately
    reps = np.zeros((len(input_ids), model.config.hidden_size), dtype=np.float32)
    for s in tqdm(range(0, len(order), batch_size)):
        idx = order[s:s + batch_size]
        batch = tok.pad({'input_ids': [input_ids[i] for i in idx]}, padding='longest', return_tensors='pt')
        batch = {k: v.to(device) for k, v in batch.items()}
        h = model(**batch).last_hidden_state
        last = batch['attention_mask'].sum(1) - 1
        r = h[torch.arange(h.size(0), device=device), last].float()
        reps[idx] = torch.nn.functional.normalize(r, p=2, dim=-1).cpu().numpy()
    return reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--kind', choices=['query', 'passage'], required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max_len', type=int, default=512)
    ap.add_argument('--batch_size', type=int, default=8)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(BASE)
    tok.pad_token = tok.eos_token
    tok.padding_side = 'right'
    records = [json.loads(l) for l in open(args.input)]
    if args.limit:
        records = records[:args.limit]
    input_ids = build_inputs(tok, records, args.kind, args.max_len)
    print(f'{len(records)} {args.kind}s, mean len {np.mean([len(x) for x in input_ids]):.1f}, '
          f'max {max(len(x) for x in input_ids)}; example: {tok.decode(input_ids[0])[:200]!r}', flush=True)
    if args.device == 'cpu':
        torch.set_num_threads(48)
    model = load_model(args.device)
    reps = encode(model, tok, input_ids, args.batch_size, device=args.device)
    with open(args.out, 'wb') as f:
        pickle.dump((reps, [r['id'] for r in records]), f)
    print('saved', reps.shape, 'to', args.out)


if __name__ == '__main__':
    main()
