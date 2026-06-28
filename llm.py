import tiktoken

enc = tiktoken.encoding_for_model("gpt-4o")

print(enc.encode("Hello, how are you?"))
# Token [13225, 11, 1495, 553, 481, 30]

decoded = enc.decode([13225, 11, 1495, 553, 481, 30])
print(decoded)