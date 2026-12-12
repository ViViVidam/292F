import logging
import os
import pickle
import sys
from contextlib import nullcontext
from dataclasses import dataclass, field

import numpy as np
from tqdm import tqdm
import pathlib
import torch

from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoTokenizer
from transformers import (
    HfArgumentParser,
)

from tevatron.retriever.arguments import ModelArguments, DataArguments, \
    TevatronTrainingArguments as TrainingArguments
from data import HFQueryDataset, HFCorpusDataset

from repllama import RepLLaMA, DualRepLLaMA
from data import EncodeDataset, EncodeCollator
from utils import replace_with_xformers_attention

logger = logging.getLogger(__name__)


@dataclass
class EncodeArguments:
    output_hidden: bool = field(default=False, metadata={"help": "also save the l2-normalized last-layer embedding of every token position"})
    output_hidden_path: str = field(default=None, metadata={"help": "where to save them; defaults to <encode_output_path>_hidden.pkl"})


def main():
    replace_with_xformers_attention()
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments, EncodeArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args, encode_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args, training_args, encode_args = parser.parse_args_into_dataclasses()
        model_args: ModelArguments
        data_args: DataArguments
        training_args: TrainingArguments

    if training_args.local_rank > 0 or training_args.n_gpu > 1:
        raise NotImplementedError('Multi-GPU encoding is not supported.')

    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO if training_args.local_rank in [-1, 0] else logging.WARN,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_args.tokenizer_name if model_args.tokenizer_name else model_args.model_name_or_path,
        cache_dir=model_args.cache_dir
    )
    # tokenizer.add_special_tokens({'pad_token': '[PAD]', 'unk_token': '[UNK]'}) -> CUDA Indexing error, because embedding size changed
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    #model = RepLLaMA.load(
    model = DualRepLLaMA.load(
        model_name_or_path=model_args.model_name_or_path,
        cache_dir=model_args.cache_dir,
    )

    text_max_length = data_args.query_max_len if data_args.encode_is_query else data_args.passage_max_len
    if data_args.encode_is_query:
        encode_dataset = HFQueryDataset(tokenizer=tokenizer, data_args=data_args, cache_dir=model_args.cache_dir)
    else:
        encode_dataset = HFCorpusDataset(tokenizer=tokenizer, data_args=data_args, cache_dir=model_args.cache_dir)
    encode_dataset = EncodeDataset(encode_dataset.process(data_args.dataset_number_of_shards, data_args.dataset_shard_index),
                                   tokenizer, max_len=text_max_length)

    encode_loader = DataLoader(
        encode_dataset,
        batch_size=training_args.per_device_eval_batch_size,
        collate_fn=EncodeCollator(
            tokenizer,
            max_length=text_max_length,
            padding='max_length'
        ),
        shuffle=False,
        drop_last=False,
        num_workers=training_args.dataloader_num_workers,
    )
    encoded = []
    lookup_indices = []
    token_input_ids = []
    token_hidden = []
    model = model.to(training_args.device)
    model.eval()

    for (batch_ids, batch) in tqdm(encode_loader):
        lookup_indices.extend(batch_ids)
        with torch.cuda.amp.autocast() if training_args.fp16 else nullcontext():
            with torch.no_grad():
                for k, v in batch.items():
                    batch[k] = v.to(training_args.device)
                if encode_args.output_hidden:
                    encode_fn = model.encode_query if data_args.encode_is_query else model.encode_passage
                    reps, hidden = encode_fn(batch, return_hidden=True)
                    encoded.append(reps.cpu().detach().numpy())
                    lengths = batch['attention_mask'].sum(dim=1).tolist()
                    for i, length in enumerate(lengths):
                        # right padding: the first `length` positions are the real tokens (bos ... eos)
                        token_input_ids.append(batch['input_ids'][i, :length].cpu().numpy().astype(np.int32))
                        token_hidden.append(hidden[i, :length].to(torch.float16).cpu().numpy())
                elif data_args.encode_is_query:
                    model_output = model(query=batch)
                    encoded.append(model_output.q_reps.cpu().detach().numpy())
                else:
                    model_output = model(passage=batch)
                    encoded.append(model_output.p_reps.cpu().detach().numpy())

    encoded = np.concatenate(encoded)
    encode_output_path = pathlib.Path(data_args.encode_output_path).parent
    encode_output_path.mkdir(parents=True,exist_ok=True)
    with open(data_args.encode_output_path, 'wb') as f:
        pickle.dump((encoded, lookup_indices), f)

    if encode_args.output_hidden:
        output_hidden_path = encode_args.output_hidden_path
        if output_hidden_path is None:
            output_hidden_path = os.path.splitext(data_args.encode_output_path)[0] + '_hidden.pkl'
        token_outputs = {
            'text_ids': lookup_indices,
            'texts': encode_dataset.encode_data['raw_text'],  # original text, before the 'query: '/'passage: ' prefix
            'input_ids': token_input_ids,  # list of int32 [n_tokens]
            'tokens': [tokenizer.convert_ids_to_tokens(ids.tolist()) for ids in token_input_ids],
            'hidden_states': token_hidden,  # list of l2-normalized float16 [n_tokens, hidden_size], aligned with tokens
        }
        with open(output_hidden_path, 'wb') as f:
            pickle.dump(token_outputs, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info(f"saved per-token hidden states of {len(token_hidden)} texts to {output_hidden_path}")


if __name__ == "__main__":
    main()
