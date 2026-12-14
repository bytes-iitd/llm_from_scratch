VOCAB = "1234567890ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz.,!?'\":;- \n"

vocab_size = len(VOCAB)

stoi = {ch: i for i, ch in enumerate(VOCAB)}

itos = {i: ch for i, ch in enumerate(VOCAB)}


def encode(text):
    """turn text into list of number"""
    numbers = []
    for ch in text:
        if ch in stoi:
            numbers.append(stoi[ch])

    return numbers


def decode(numbers):
    """turn a list of number back into text"""
    text = ""
    for n in numbers:
        text = text + itos[n]

    return text


# this only run when you run this file directly
# it does not run when another file import

if __name__ == "__main__":
    word = "hi arya"
    numbers = encode(word)
    print(word, "->", numbers)
    print(numbers, "->", decode(numbers))
