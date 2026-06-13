import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from config import config as base
config = base.copy()
config['freeze_backbone'] = True
config['wandb_run_name'] = 'resnet18-frozen-backbone'
config['checkpoint_dir'] = 'checkpoints/frozen_backbone'