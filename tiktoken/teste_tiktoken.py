import tiktoken

# Carrega o tokenizador usado pelo GPT-2 (mesmo estilo do seu notebook)
enc = tiktoken.get_encoding("gpt2")

texto = "Olá, engenharia de IA!"
tokens = enc.encode(texto)
print("Olá, engenharia de IA!")
print("IDs dos tokens:", tokens)
print("Quantidade:", len(tokens))

# Convertendo de volta para texto
print("Reconstruído:", enc.decode(tokens))