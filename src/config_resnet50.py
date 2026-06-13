import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from config import config as base
config = base.copy()
config['model_name'] = 'resnet50'
config['wandb_run_name'] = 'resnet50-baseline'
config['checkpoint_dir'] = 'checkpoints/resnet50'