import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from collections import Counter

class Vocab:
    def __init__(self, cutoff=5):
        """Initialize the Vocab class with a specific cutoff frequency."""
        self.cutoff = cutoff
        self.token_to_id = {}
        self.id_to_token = {}
        
        # Define special tokens
        self.special_tokens = ['<pad>', '<unk>', '<s>', '</s>']
        
        # The ID for '<unk>' is used when an out-of-vocabulary word is encountered
        self.unk_id = 1 

    def build_vocab(self, train_sentences):
        """
        Build the vocabulary using the training dataset.
        train_sentences: List of tokenized sentences (List[List[str]])
        """
        token_counts = Counter()
        
        # Count token frequencies in the dataset
        for sentence in train_sentences:
            for token in sentence:
                token_counts[token] += 1
                
        # 1. Add special tokens first (so they get indices 0, 1, 2, 3)
        for token in self.special_tokens:
            self._add_token(token)
            
        # 2. Add remaining tokens if they meet the cutoff frequency
        for token, count in token_counts.items():
            if count >= self.cutoff:
                self._add_token(token)

    def _add_token(self, token):
        """Helper method to add a single token to the dictionaries."""
        if token not in self.token_to_id:
            index = len(self.token_to_id)
            self.token_to_id[token] = index
            self.id_to_token[index] = token

    def get_id(self, token):
        """Convert a token (string) to its corresponding ID (integer)."""
        # If the token isn't found, return the ID for '<unk>'
        return self.token_to_id.get(token, self.unk_id)

    def get_token(self, token_id):
        """Convert an ID (integer) back to its corresponding token (string)."""
        # If the ID isn't found, return '<unk>'
        return self.id_to_token.get(token_id, '<unk>')

    def __len__(self):
        """Return the size of the vocabulary."""
        return len(self.token_to_id)





class NERDataset(Dataset):
    def __init__(self, examples, vocab, tag_to_id):
        """
        examples: Hugging Face dataset split (e.g., dataset['train'])
        vocab: Your instantiated and built Vocab class
        tag_to_id: Dictionary mapping NER string tags to unique IDs
        """
        self.sentences = examples['tokens']
        self.tags = examples['ner_tags']
        self.vocab = vocab
        self.tag_to_id = tag_to_id

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        # Convert string tokens to vocabulary IDs
        token_ids = [self.vocab.get_id(token) for token in self.sentences[idx]]
        # Labels are already integer IDs in CoNLL2003, but map them if they are strings
        label_ids = self.tags[idx]
        
        return torch.tensor(token_ids, dtype=torch.long), torch.tensor(label_ids, dtype=torch.long)


def collate_fn(batch, pad_token_id=0, pad_label_id=-100):
    """
    Dynamically pads sequences in a batch to the maximum length of that batch.
    pad_label_id=-100 is PyTorch's default standard for ignoring elements in CrossEntropyLoss.
    """
    input_ids, label_ids = zip(*batch)
    
    # Dynamically pad inputs and labels within this specific batch
    padded_inputs = pad_sequence(input_ids, batch_first=True, padding_value=pad_token_id)
    padded_labels = pad_sequence(label_ids, batch_first=True, padding_value=pad_label_id)
    
    return padded_inputs, padded_labels