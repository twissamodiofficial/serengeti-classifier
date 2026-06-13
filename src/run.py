import argparse
import importlib.util

def parse_args():
    parser = argparse.ArgumentParser(description='Serengeti Classifier Training')
    parser.add_argument('--config', type=str, required=True,
                        help='Path to config file e.g. src/config.py')
    return parser.parse_args()

def load_config(config_path):
    spec = importlib.util.spec_from_file_location('config', config_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.config

if __name__ == '__main__':
    args = parse_args()
    config = load_config(args.config)
    
    from train import main
    main(cfg=config)