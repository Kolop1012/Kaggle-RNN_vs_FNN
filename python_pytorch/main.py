import torch
import torch.nn as nn

batch_size, seq_len, input_dim, hidden_dim = 32, 12, 8, 64

# 1. FNN: expects (batch_size, features)
fnn = nn.Sequential(
    nn.Linear(seq_len * input_dim, hidden_dim),
    nn.ReLU(),
    nn.Linear(hidden_dim, 1),
)
x_fnn = torch.randn(batch_size, seq_len * input_dim)
y_fnn = fnn(x_fnn)  # (32, 1)

# 2. RNN: expects (batch_size, seq_len, features) with batch_first=True
rnn = nn.RNN(input_size=input_dim, hidden_size=hidden_dim, batch_first=True)
head = nn.Linear(hidden_dim, 1)

x_rnn = torch.randn(batch_size, seq_len, input_dim)
out_seq, h_last = rnn(x_rnn)  # out_seq: (32, 12, 64), h_last: (1, 32, 64)
y_rnn = head(out_seq[:, -1, :])  # (32, 1)