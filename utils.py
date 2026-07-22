import random
import logging
import numpy as np
import pandas as pd
import torch

def fix_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

def dna2onehot(sequence: list) -> np.ndarray:
    mapping = {'A': 0, 'T': 1, 'G': 2, 'C': 3}
    num_seq = [mapping.get(base.upper(), 3) for base in sequence]
    return np.eye(4)[num_seq].astype(np.int8)

def setup_logger(log_file: str = None) -> logging.Logger:
    logger = logging.getLogger("GenomicPipeline")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    
    formatter = logging.Formatter('[%(asctime)s] %(levelname)s: %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    
    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    logger.addHandler(sh)
    
    if log_file:
        fh = logging.FileHandler(log_file)
        fh.setFormatter(formatter)
        logger.addHandler(fh)
        
    return logger