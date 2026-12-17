class Tokenizer:
    def __init__(self, text: str):
        self.uniq = list(set(text))
        self.sort = sorted(self.uniq)
        self.ctoi = {c: i for i, c in enumerate(self.sort)}
        self.itoc = {i: c for i, c in enumerate(self.sort)}
        self.vocab_size = len(self.sort)

    def encode(self, text: str):
        token_ids = [self.ctoi[c] for c in text]
        return token_ids

    def decode(self, token_ids: str):
        text = ''.join([self.itoc[id] for id in token_ids])
        return text