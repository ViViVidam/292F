'''
pretrain the downscaler on pre-generated repllama embeddings instead of running the llama:
the training examples come from the train dataset (Tevatron/msmarco-passage) through data.TrainDataset, with ids instead of texts,
the embeddings of those ids are fetched from the in-memory collection built by build_emb_dataset.py
teacher scores use the stored embeddings, student scores use the downscaled ones,
loss = KL(teacher || student) over the in-batch passages of each query, same as DualRepLLaMAScaleDistill

note: the stored embeddings are already l2-normalized, so the downscaler here takes the normalized last token embedding,
while LlamaScaler feeds it the raw last hidden state
'''
import json
import logging
import os
import pickle
import random
import sys
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import HfArgumentParser

from tevatron.retriever.arguments import DataArguments
from data import TrainDataset
from downscaler import DownScaler
from build_emb_dataset import load_train_ids

logger = logging.getLogger(__name__)


@dataclass
class EmbTrainArguments:
    data_dir: str = field(metadata={"help": "build_emb_dataset.py output"})
    output_dir: str = field(metadata={"help": "where downscaler.pt is saved"})
    cache_dir: Optional[str] = field(default=None)
    out_dim: int = field(default=768)
    per_device_train_batch_size: int = field(default=32, metadata={"help": "queries per step"})
    num_train_epochs: int = field(default=1)
    temperature: float = field(default=0.01, metadata={"help": "same as compute_similarity in repllama.py"})
    learning_rate: float = field(default=1e-3)
    weight_decay: float = field(default=0.0)
    warmup_steps: int = field(default=100)
    logging_steps: int = field(default=10)
    save_steps: int = field(default=500, metadata={"help": "<= 0 to disable"})
    save_epochs: int = field(default=0, metadata={"help": "also save every n epochs, <= 0 to disable"})
    seed: int = field(default=42)
    emb_on_gpu: bool = field(default=False, metadata={"help": "keep the collection on the gpu, otherwise gather on cpu each step"})
    dataloader_num_workers: int = field(default=0, metadata={"help": "workers that build the batches (sampling + id lookup)"})
    wandb_project: Optional[str] = field(default=None, metadata={"help": "log to wandb if set"})
    run_name: Optional[str] = field(default=None)


class EmbTrainDataset(TrainDataset):
    '''
    data.TrainDataset on the id dataset of build_emb_dataset.load_train_ids:
    returns (query_id, [positive docid, negative docids...]) instead of token ids
    '''
    def create_one_example(self, text_encoding, is_query=False):
        return text_encoding


class IdCollator:
    '''
    maps the ids of a batch to rows of the collection, runs in the dataloader workers
    '''
    def __init__(self, q_row, p_row):
        self.q_row = q_row
        self.p_row = p_row

    def __call__(self, features):
        q_idx = torch.tensor([self.q_row[qid] for qid, _ in features], dtype=torch.long)
        p_idx = torch.tensor([self.p_row[pid] for _, pids in features for pid in pids], dtype=torch.long)
        return q_idx, p_idx


def kl_loss(q_emb, p_emb, downscaler, temperature):
    '''
    q_emb [n_query, dim], p_emb [n_query * group, dim], both the stored (teacher) embeddings
    returns the loss and the fraction of queries whose top-1 passage agrees between teacher and student
    '''
    q_emb = nn.functional.normalize(q_emb.float(), p=2, dim=-1)
    p_emb = nn.functional.normalize(p_emb.float(), p=2, dim=-1)
    teacher_scores = torch.matmul(q_emb, p_emb.transpose(0, 1)) / temperature
    q_reps = nn.functional.normalize(downscaler(q_emb), p=2, dim=-1)
    p_reps = nn.functional.normalize(downscaler(p_emb), p=2, dim=-1)
    scores = (torch.matmul(q_reps, p_reps.transpose(0, 1)) / temperature).float()
    loss = nn.functional.kl_div(nn.functional.log_softmax(scores, dim=-1),
                                nn.functional.log_softmax(teacher_scores, dim=-1),
                                log_target=True, reduction='batchmean')
    top1 = (scores.argmax(dim=-1) == teacher_scores.argmax(dim=-1)).float().mean()
    return loss, top1


def save(downscaler, args, hidden_size, output_dir):
    '''
    keys are prefixed with "downscaler." so LlamaScaler.load_downscaler (not sep) can read downscaler.pt
    '''
    os.makedirs(output_dir, exist_ok=True)
    state_dict = {'downscaler.' + k: v.detach().cpu() for k, v in downscaler.state_dict().items()}
    torch.save(state_dict, os.path.join(output_dir, 'downscaler.pt'))
    with open(os.path.join(output_dir, 'downscaler_config.json'), 'w') as f:
        json.dump({'hidden_size': hidden_size, 'out_dim': args.out_dim, 'normalized_input': True}, f, indent=2)


def main():
    parser = HfArgumentParser((DataArguments, EmbTrainArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        data_args, args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        data_args, args = parser.parse_args_into_dataclasses()

    logging.basicConfig(format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
                        datefmt="%m/%d/%Y %H:%M:%S", level=logging.INFO)
    logger.info("Data parameters %s", data_args)
    logger.info("Training parameters %s", args)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # the collection: embeddings of every query / passage id in the train dataset, kept in memory
    with open(os.path.join(args.data_dir, 'ids.pkl'), 'rb') as f:
        ids = pickle.load(f)
    q_row = {qid: i for i, qid in enumerate(ids['query_ids'])}
    p_row = {pid: i for i, pid in enumerate(ids['passage_ids'])}
    emb_device = device if args.emb_on_gpu else torch.device('cpu')
    queries = torch.from_numpy(np.load(os.path.join(args.data_dir, 'queries.npy'))).to(emb_device)
    passages = torch.from_numpy(np.load(os.path.join(args.data_dir, 'passages.npy'))).to(emb_device)
    hidden_size = queries.size(1)
    logger.info("collection: %d queries, %d passages, dim %d", queries.size(0), passages.size(0), hidden_size)

    # TrainDataset reads the epoch and the seed from the trainer,
    # the workers are forked at the start of every epoch so they see the current epoch
    trainer = SimpleNamespace(state=SimpleNamespace(epoch=0), args=SimpleNamespace(seed=args.seed))
    dataset = EmbTrainDataset(data_args, load_train_ids(data_args, args.cache_dir), tokenizer=None, trainer=trainer)
    loader = DataLoader(dataset, batch_size=args.per_device_train_batch_size, shuffle=True, drop_last=True,
                        collate_fn=IdCollator(q_row, p_row), num_workers=args.dataloader_num_workers,
                        pin_memory=device.type == 'cuda', generator=torch.Generator().manual_seed(args.seed))
    logger.info("%d training groups, train_group_size %d", len(dataset), data_args.train_group_size)

    if args.wandb_project:
        import wandb
        wandb.init(project=args.wandb_project, name=args.run_name,
                   config={**vars(args), 'dataset_name': data_args.dataset_name, 'train_group_size': data_args.train_group_size})

    downscaler = DownScaler(config=SimpleNamespace(hidden_size=hidden_size), out_dim=args.out_dim).to(device)
    optimizer = torch.optim.AdamW(downscaler.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    total_steps = len(loader) * args.num_train_epochs
    # linear warmup then linear decay, same as WarmupDecayLR in ds_config.json
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min((step + 1) / max(1, args.warmup_steps), max(0.0, (total_steps - step) / max(1, total_steps - args.warmup_steps))),
    )

    step = 0
    downscaler.train()
    for epoch in range(args.num_train_epochs):
        trainer.state.epoch = epoch
        epoch_start = time.time()
        # summed on the gpu, synced once per epoch
        epoch_loss = torch.zeros((), device=device)
        epoch_top1 = torch.zeros((), device=device)
        for q_idx, p_idx in loader:
            q_emb = queries.index_select(0, q_idx.to(emb_device, non_blocking=True)).to(device, non_blocking=True)
            p_emb = passages.index_select(0, p_idx.to(emb_device, non_blocking=True)).to(device, non_blocking=True)

            loss, top1 = kl_loss(q_emb, p_emb, downscaler, args.temperature)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            step += 1
            epoch_loss += loss.detach()
            epoch_top1 += top1

            if step % args.logging_steps == 0:
                logs = {'train/loss': loss.item(), 'train/top1_agreement': top1.item(),
                        'train/lr': scheduler.get_last_lr()[0], 'train/epoch': step / len(loader)}
                logger.info("epoch %d step %d/%d loss %.5f top1 agreement %.3f lr %.2e",
                            epoch, step, total_steps, logs['train/loss'], logs['train/top1_agreement'], logs['train/lr'])
                if args.wandb_project:
                    wandb.log(logs, step=step)
            if args.save_steps > 0 and step % args.save_steps == 0:
                save(downscaler, args, hidden_size, os.path.join(args.output_dir, f"checkpoint-{step}"))

        logs = {'train/epoch_loss': epoch_loss.item() / len(loader), 'train/epoch_top1_agreement': epoch_top1.item() / len(loader),
                'train/epoch_time': time.time() - epoch_start}
        logger.info("epoch %d done in %.1fs, mean loss %.5f, mean top1 agreement %.3f",
                    epoch, logs['train/epoch_time'], logs['train/epoch_loss'], logs['train/epoch_top1_agreement'])
        if args.wandb_project:
            wandb.log(logs, step=step)
        if args.save_epochs > 0 and (epoch + 1) % args.save_epochs == 0:
            save(downscaler, args, hidden_size, os.path.join(args.output_dir, f"checkpoint-epoch-{epoch + 1}"))

    save(downscaler, args, hidden_size, args.output_dir)
    logger.info("saved downscaler to %s", args.output_dir)
    if args.wandb_project:
        wandb.finish()


if __name__ == "__main__":
    main()
