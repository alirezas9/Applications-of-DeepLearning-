import torch
import torch.nn as nn

class NEREncoder(nn.Module):
    def __init__(self, vocab_size, num_classes, embed_size=64, hidden_size=64, rnn_type='rnn', pad_idx=0):
        """
        Initializes the sequence labeling Encoder model.
        
        Args:
            vocab_size (int): Size of the vocabulary.
            num_classes (int): Number of NER tags to predict.
            embed_size (int): Dimension of the embedding vectors (default: 64).
            hidden_size (int): Number of features in the hidden state (default: 64).
            rnn_type (str): Type of recurrent layer ('rnn', 'lstm', or 'gru').
            pad_idx (int): The vocabulary index of the <pad> token.
        """
        super(NEREncoder, self).__init__()
        
        # 1. Embedding Layer
        # padding_idx ensures the <pad> token embedding remains an untrainable zero-vector
        self.embedding = nn.Embedding(num_embeddings=vocab_size, 
                                      embedding_dim=embed_size, 
                                      padding_idx=pad_idx)
        
        # 2. Bidirectional Recurrent Layer
        # batch_first=True expects inputs as (batch, seq, feature)
        if rnn_type.lower() == 'rnn':
            self.rnn = nn.RNN(input_size=embed_size, hidden_size=hidden_size, 
                              batch_first=True, bidirectional=True)
        elif rnn_type.lower() == 'lstm':
            self.rnn = nn.LSTM(input_size=embed_size, hidden_size=hidden_size, 
                               batch_first=True, bidirectional=True)
        elif rnn_type.lower() == 'gru':
            self.rnn = nn.GRU(input_size=embed_size, hidden_size=hidden_size, 
                              batch_first=True, bidirectional=True)
        else:
            raise ValueError("rnn_type must be 'rnn', 'lstm', or 'gru'")
            
        # 3. Linear Classification Layer
        # Multiply hidden_size by 2 because the network is bidirectional (forward + backward states)
        self.fc = nn.Linear(in_features=hidden_size * 2, out_features=num_classes)
        
    def forward(self, x):
        """
        Forward pass of the model.
        
        Args:
            x (Tensor): Input tensor of token IDs, shape (batch_size, seq_len)
        Returns:
            predictions (Tensor): Logits for each class, shape (batch_size, seq_len, num_classes)
        """
        # x shape: (batch_size, seq_len)
        embedded = self.embedding(x) 
        
        # rnn_out shape: (batch_size, seq_len, hidden_size * 2)
        # We ignore the hidden state return (_, ) as we only need the sequence outputs for NER
        rnn_out, _ = self.rnn(embedded)
        
        # predictions shape: (batch_size, seq_len, num_classes)
        predictions = self.fc(rnn_out)
        
        return predictions