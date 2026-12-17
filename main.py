from src.tokenizer import Tokenizer

text = "hello, world!"
tokenizer = Tokenizer(text)

demo = "hello"

encoded_text = tokenizer.encode(demo)
print(encoded_text)
decoded_text = tokenizer.decode(encoded_text)
print(decoded_text)