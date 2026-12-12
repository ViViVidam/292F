'''
apply a downscaler trained by train_downscale_emb.py to encode.py outputs,
writes the same (encoded, lookup_indices) pickle format with l2-normalized out_dim embeddings, so the search scripts work unchanged
'''
import argparse
import glob
import json
import os
import pickle
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from downscaler import DownScaler


def load_downscaler(model_dir, device):
    with open(os.path.join(model_dir, 'downscaler_config.json')) as f:
        config = json.load(f)
    downscaler = DownScaler(config=SimpleNamespace(hidden_size=config['hidden_size']), out_dim=config['out_dim'])
    state_dict = torch.load(os.path.join(model_dir, 'downscaler.pt'), map_location='cpu')
    downscaler.load_state_dict({k[len('downscaler.'):]: v for k, v in state_dict.items()})
    return downscaler.to(device).eval()


@torch.no_grad()
def downscale(encoded, downscaler, device, batch_size):
    out = []
    for i in range(0, len(encoded), batch_size):
        emb = torch.from_numpy(encoded[i:i + batch_size]).to(device).float()
        # same as training: the downscaler takes the normalized embedding
        emb = nn.functional.normalize(emb, p=2, dim=-1)
        out.append(nn.functional.normalize(downscaler(emb), p=2, dim=-1).cpu().numpy())
    return np.concatenate(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_dir', required=True, help='train_downscale_emb.py output (or one of its checkpoint-* dirs)')
    parser.add_argument('--inputs', required=True, help='glob of encode.py pickles, e.g. ".../corpus_emb.*.pkl"')
    parser.add_argument('--output_dir', required=True, help='outputs keep the input file names')
    parser.add_argument('--batch_size', type=int, default=65536)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    downscaler = load_downscaler(args.model_dir, device)
    os.makedirs(args.output_dir, exist_ok=True)
    for path in sorted(glob.glob(args.inputs)):
        with open(path, 'rb') as f:
            encoded, lookup_indices = pickle.load(f)
        encoded = downscale(encoded, downscaler, device, args.batch_size)
        output_path = os.path.join(args.output_dir, os.path.basename(path))
        with open(output_path, 'wb') as f:
            pickle.dump((encoded, lookup_indices), f)
        print(f"{path} -> {output_path} {encoded.shape}", flush=True)


if __name__ == "__main__":
    main()
