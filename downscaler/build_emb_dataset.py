'''
build the in-memory embedding collection for train_downscale_emb.py from pre-generated repllama embeddings (encode.py output):
only the queries and passages (positive and negative) that appear in the train dataset (Tevatron/msmarco-passage) are kept, as fp16

output_dir/
    queries.npy      fp16 [n_query, dim]
    passages.npy     fp16 [n_passage, dim]
    ids.pkl          {'query_ids': [str], 'passage_ids': [str]}, row i of queries.npy / passages.npy
'''
import glob
import os
import pickle
import sys
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from datasets import load_dataset
from transformers import HfArgumentParser

from tevatron.retriever.arguments import DataArguments


@dataclass
class BuildArguments:
    query_emb: str = field(metadata={"help": "encode.py output of the train split queries"})
    corpus_emb: str = field(metadata={"help": "glob of the encode.py corpus shards, e.g. '.../corpus_emb.*.pkl'"})
    output_dir: str = field(metadata={"help": "where the collection is saved"})
    num_corpus_shards: int = field(default=20, metadata={"help": "fail early if the corpus transfer is not complete"})
    cache_dir: Optional[str] = field(default=None)


def load_train_ids(data_args: DataArguments, cache_dir: str):
    '''
    the train dataset with ids instead of texts, same keys as TrainPreProcessor's output so data.TrainDataset can use it:
    {'query': query_id, 'positives': [docid], 'negatives': [docid]}
    '''
    data_files = data_args.dataset_path
    if data_files:
        data_files = {data_args.dataset_split: data_files}
    dataset = load_dataset(data_args.dataset_name, data_args.dataset_config, trust_remote_code=True,
                           data_files=data_files, cache_dir=cache_dir)[data_args.dataset_split]
    return dataset.map(
        lambda ex: {'query': str(ex['query_id']),
                    'positives': [str(p['docid']) for p in ex['positive_passages']],
                    'negatives': [str(p['docid']) for p in ex['negative_passages']]},
        remove_columns=dataset.column_names,
        num_proc=data_args.num_proc,
        desc="Collecting ids of the train dataset",
    )


def load_emb(path):
    with open(path, 'rb') as f:
        encoded, lookup = pickle.load(f)
    return encoded, [str(x) for x in lookup]


def main():
    parser = HfArgumentParser((DataArguments, BuildArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        data_args, args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        data_args, args = parser.parse_args_into_dataclasses()

    corpus_files = sorted(glob.glob(args.corpus_emb))
    assert len(corpus_files) == args.num_corpus_shards, \
        f"expect {args.num_corpus_shards} corpus shards, found {len(corpus_files)}: {corpus_files}"
    os.makedirs(args.output_dir, exist_ok=True)

    train_ids = load_train_ids(data_args, args.cache_dir)
    query_ids = list(dict.fromkeys(train_ids['query']))
    needed = set()
    for column in ('positives', 'negatives'):
        for pids in train_ids[column]:
            needed.update(pids)
    print(f"{len(train_ids)} training groups, {len(query_ids)} unique queries, {len(needed)} unique passages", flush=True)

    # queries
    q_encoded, q_lookup = load_emb(args.query_emb)
    q_row = {qid: i for i, qid in enumerate(q_lookup)}
    missing = [qid for qid in query_ids if qid not in q_row]
    assert not missing, f"{len(missing)} train queries are missing from {args.query_emb}, e.g. {missing[:5]}"
    np.save(os.path.join(args.output_dir, 'queries.npy'), q_encoded[[q_row[qid] for qid in query_ids]].astype(np.float16))
    dim = q_encoded.shape[1]
    del q_encoded

    # passages, one corpus shard in memory at a time. rows follow the corpus order, so every shard fills one contiguous block
    # of the in-memory array, saved once at the end (scattered writes into a memmap on /work/hdd are extremely slow)
    passages = np.empty((len(needed), dim), dtype=np.float16)
    passage_ids = []
    for path in corpus_files:
        encoded, lookup = load_emb(path)
        src = []
        for j, pid in enumerate(lookup):
            if pid in needed:
                needed.remove(pid)
                src.append(j)
                passage_ids.append(pid)
        start = len(passage_ids) - len(src)
        passages[start:len(passage_ids)] = encoded[np.asarray(src, dtype=np.int64)].astype(np.float16)
        print(f"{path}: {len(src)} / {len(lookup)} passages used", flush=True)
        del encoded
    assert not needed, f"{len(needed)} passages of the train dataset are missing from the corpus embeddings, e.g. {list(needed)[:5]}"
    np.save(os.path.join(args.output_dir, 'passages.npy'), passages)

    with open(os.path.join(args.output_dir, 'ids.pkl'), 'wb') as f:
        pickle.dump({'query_ids': query_ids, 'passage_ids': passage_ids}, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"saved to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
