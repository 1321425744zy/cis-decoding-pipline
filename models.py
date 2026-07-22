import math
import torch
import torch.nn as nn

class FC3Layer(nn.Module):
    def __init__(self, bin_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(start_dim=-2, end_dim=-1),
            nn.Linear(bin_size * 4, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNN1D(nn.Module):
    def __init__(self, data_length: int = 20, n_channel: int = 50, num_classes: int = 2):
        super().__init__()
        self.z_size = data_length // (2 ** 4)  # 经过 4 次 MaxPool1d(2)[cite: 8]
        
        self.features = nn.Sequential(
            nn.Conv1d(n_channel, 64, kernel_size=15, padding='same'),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=15, padding='same'),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.25),
            
            nn.Conv1d(64, 32, kernel_size=10, padding='same'),
            nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=10, padding='same'),
            nn.ReLU(),
            nn.MaxPool1d(2),
            
            nn.Conv1d(32, 32, kernel_size=5, padding='same'),
            nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=5, padding='same'),
            nn.ReLU(),
            nn.MaxPool1d(2),
            
            nn.Conv1d(32, 32, kernel_size=3, padding='same'),
            nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=3, padding='same'),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.25),
            
            nn.Flatten(),
            nn.Linear(32 * self.z_size, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(2, 1)  # (B, L, C) -> (B, C, L)[cite: 8]
        return self.features(x)


class TransformerClassification(nn.Module):
    def __init__(self, model_dim: int = 386, max_seq_len: int = 256, output_dim: int = 2, n_layers: int = 6, drop_prob: float = 0.0):
        super().__init__()
        self.cls_token = nn.Parameter(torch.randn(1, 1, model_dim))
        self.ff = nn.Sequential(
            nn.Linear(model_dim, 512),
            nn.ReLU(),
            nn.Dropout(drop_prob),
            nn.Linear(512, 512)
        )
        self.pe = PositionalEncoder(model_dim=512, max_seq_len=max_seq_len + 1)
        self.layers = nn.ModuleList([
            EncoderLayer(d_model=512, ffn_hidden=512, n_head=8, drop_prob=drop_prob)
            for _ in range(n_layers)
        ])
        self.head = nn.Linear(512, output_dim)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        cls_tokens = self.cls_token.repeat(x.shape[0], 1, 1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = self.ff(x)
        x = self.pe(x)
        
        last_attention = None
        for i, layer in enumerate(self.layers):
            x, attention = layer(x)
            attention = attention.cpu().detach()
            if i != 0:
                attention *= attention
            last_attention = attention
            
        logits = self.head(x[:, 0, :])
        return (logits, last_attention) if return_attention else logits


class PositionalEncoder(nn.Module):
    def __init__(self, model_dim: int, max_seq_len: int):
        super().__init__()
        pe = torch.zeros(max_seq_len, model_dim)
        for pos in range(max_seq_len):
            for i in range(0, model_dim, 2):
                pe[pos, i] = math.sin(pos / (10000 ** ((2 * i) / model_dim)))
                pe[pos, i + 1] = math.cos(pos / (10000 ** ((2 * (i + 1)) / model_dim)))
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, ffn_hidden: int, n_head: int, drop_prob: float):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_head, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_hidden),
            nn.ReLU(),
            nn.Dropout(drop_prob),
            nn.Linear(ffn_hidden, d_model)
        )
        self.drop1 = nn.Dropout(drop_prob)
        self.drop2 = nn.Dropout(drop_prob)

    def forward(self, x: torch.Tensor):
        attn_out, attn_weights = self.mha(x, x, x)
        x = self.norm1(x + self.drop1(attn_out))
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.drop2(ffn_out))
        return x, attn_weights


class CvT(nn.Module):
    def __init__(self, ch: int, length: int, model_dim: int = 64, output_dim: int = 2, n_layers: int = 6, bin: int = 4, drop_prob: float = 0.0):
        super().__init__()
        self.bin = bin
        self.model_dim = 512 // bin
        
        tf_len = (length // bin) if (length % bin == 0) else (length // bin) + 1
        pad_len = tf_len * bin - length
        
        self.padding = nn.ZeroPad2d((0, 0, 0, pad_len))
        self.cls_token = nn.Parameter(torch.randn(1, 1, self.model_dim * bin))
        
        self.cnn = nn.Sequential(
            nn.Conv1d(ch, 16, kernel_size=3, padding='same'),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=3, padding='same'),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, self.model_dim, kernel_size=3, padding='same'),
            nn.BatchNorm1d(self.model_dim)
        )
        
        self.pe = PositionalEncoder(model_dim=self.model_dim * bin, max_seq_len=tf_len + 1)
        self.tf_layers = nn.ModuleList([
            EncoderLayer(d_model=self.model_dim * bin, ffn_hidden=self.model_dim * bin, n_head=8, drop_prob=drop_prob)
            for _ in range(n_layers)
        ])
        self.head = nn.Linear(self.model_dim * bin, output_dim)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        x = self.padding(x)
        x = x.transpose(1, 2)
        x = self.cnn(x).transpose(1, 2)
        x = x.reshape(x.size(0), -1, self.model_dim * self.bin)
        
        cls_tokens = self.cls_token.repeat(x.size(0), 1, 1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = self.pe(x)
        
        last_attention = None
        for i, layer in enumerate(self.tf_layers):
            x, attention = layer(x)
            attention = attention.cpu().detach()
            if i != 0:
                attention *= attention
            last_attention = attention
            
        logits = self.head(x[:, 0, :])
        return (logits, last_attention) if return_attention else logits