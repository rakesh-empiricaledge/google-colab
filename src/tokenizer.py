
class Tokenizer:

    def __init__(self, text):
        # Get unique characters
        self.chars = sorted(set(text))

        # Character to number
        self.char_to_id = {
            char: index
            for index, char in enumerate(self.chars)
        }

        # Number to character
        self.id_to_char = {
            index: char
            for index, char in enumerate(self.chars)
        }

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, text):
        return [self.char_to_id[c] for c in text]

    def decode(self, ids):
        return "".join(self.id_to_char[i] for i in ids)
