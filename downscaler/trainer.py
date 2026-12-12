import os
from typing import Dict, List, Tuple, Optional, Any, Union

from transformers.trainer import Trainer
from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled
from peft import get_peft_model_state_dict

import torch
from torch.utils.data import DataLoader
import torch.distributed as dist

import logging
logger = logging.getLogger(__name__)


class TevatronTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super(TevatronTrainer, self).__init__(*args, **kwargs)

    def _save(self, output_dir: Optional[str] = None, state_dict=None):
        '''
        the state_dict need to be passed 
        in order to save the state dict correctly in deepspeed zero3 
        manual state_dict keyword prefix prunning is needed
        '''
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        logger.info("Saving model checkpoint to %s", output_dir)
        #self.model.merge_adapter()
        #self.model.save(output_dir)
        #self.model.unmerge_adapter()
        if is_deepspeed_zero3_enabled():
            if state_dict is None:
                state_dict = self.model.state_dict()
            prefix = 'encoder.'
            assert all(k.startswith(prefix) for k in state_dict.keys()), list(state_dict.keys())
            state_dict = {k[len(prefix):]: v for k, v in state_dict.items()}
            #lora_state_dict = get_peft_model_state_dict(self.model.encoder, state_dict)
            if self.args.process_index <= 0:
                self.model.encoder.save_pretrained(output_dir,state_dict=state_dict)
                #torch.save(lora_state_dict, os.path.join(output_dir, "adapter_model.bin"))
                print(f"Save adapter model at {output_dir}")

    def compute_loss(self, model, inputs, num_items_in_batch=None):
        query, passage = inputs
        return model(query=query, passage=passage).loss
