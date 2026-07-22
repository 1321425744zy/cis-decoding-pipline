import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

from utils import fix_seed, setup_logger, dna2onehot
from models import FC3Layer, CNN1D, TransformerClassification, CvT
from dataset import GenericDataset

class GenomicPipeline:
    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
        self.logger = setup_logger()
        fix_seed(args.seed)

    def process_fasta_to_bins(self):
        fasta_path = Path(self.args.data_dir) / self.args.fasta_file
        out_dir = Path(self.args.output_dir) / self.args.fasta_file
        out_dir.mkdir(parents=True, exist_ok=True)

        self.logger.info("Parsing FASTA file...")
        names, sequences, raw_seqs = [], [], []
        
        with open(fasta_path, 'r') as f:
            lines = f.readlines()
            for i in range(0, len(lines), 2):
                header = lines[i].strip()[1:]
                seq = lines[i+1].strip()
                if len(seq) == self.args.length:
                    names.append(header)
                    raw_seqs.append(seq)
                    sequences.append(dna2onehot(list(seq)))

        X_bin, X_bin_origin = [], []
        for seq, raw in zip(sequences, raw_seqs):
            sub_bin, sub_raw = [], []
            n = 0
            while len(seq) >= self.args.bin + n * self.args.walk:
                start = n * self.args.walk
                end = start + self.args.bin
                sub_bin.append(seq[start:end])
                sub_raw.append(raw[start:end])
                n += 1
            X_bin.append(np.array(sub_bin))
            X_bin_origin.append(np.array(sub_raw))

        return np.array(names), np.array(X_bin), np.array(X_bin_origin)

    def run_stage1_inference(self, names, X_bin):
        self.logger.info("Executing Stage-1 Predictions...")
        tf_dict_path = Path(self.args.data_dir) / "TF_dict.txt"
        tf_names = tf_dict_path.read_text().splitlines()

        pred_dir = Path(self.args.output_dir) / self.args.fasta_file / "1st-pred"
        cis_dir = Path(self.args.output_dir) / self.args.fasta_file / f"1st-cis-{self.args.bin_peak}-{self.args.threshold}"
        pred_dir.mkdir(parents=True, exist_ok=True)
        cis_dir.mkdir(parents=True, exist_ok=True)

        model = FC3Layer(bin_size=self.args.bin).to(self.device)

        for tf in tqdm(tf_names, desc="TF Inference"):
            model_path = Path(self.args.model_dir) / f"{tf}.pkl"
            if not model_path.exists():
                continue
            
            model.load_state_dict(torch.load(model_path, map_location=self.device))
            model.eval()

            loader = torch.utils.data.DataLoader(GenericDataset(X_bin), batch_size=self.args.batch_size, shuffle=False)
            preds = []
            
            with torch.no_grad():
                for batch in loader:
                    batch = batch.to(self.device)
                    prob = F.softmax(model(batch), dim=-1)[:, :, 1]
                    preds.extend(prob.cpu().numpy())

            preds = np.array(preds)
            np.save(pred_dir / f"{tf}.npy", preds)

            len_gene = preds.shape[1]
            pad_len = self.args.bin_peak - (len_gene % self.args.bin_peak)
            padded = np.pad(preds, [(0, 0), (0, pad_len)], 'constant')
            reshaped = padded.reshape(padded.shape[0], -1, self.args.bin_peak)
            peaks = (reshaped >= self.args.threshold).sum(axis=2)
            peaks = (peaks != 0).astype(np.int8)
            
            np.save(cis_dir / f"{tf}.npy", peaks)

    def train_stage2_model(self, X_2nd, Y_2nd, gene_names):
        self.logger.info(f"Training Stage-2 Model: {self.args.model}")
        
        if self.args.model == 'CNN':
            model = CNN1D(data_length=X_2nd.shape[1], n_channel=X_2nd.shape[2]).to(self.device)
        elif self.args.model == 'Transformer':
            model = TransformerClassification(model_dim=X_2nd.shape[2], max_seq_len=X_2nd.shape[1], n_layers=self.args.n_layers).to(self.device)
        elif self.args.model == 'CvT':
            model = CvT(ch=X_2nd.shape[2], length=X_2nd.shape[1], n_layers=self.args.n_layers, bin=self.args.bin).to(self.device)
        class_counts = np.bincount(Y_2nd)
        weights = 1.0 / class_counts
        weights /= weights.sum()
        criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32).to(self.device))
        optimizer = torch.optim.Adam(model.parameters(), lr=self.args.lr)

        self.logger.info("Stage 2 Training Completed successfully.")