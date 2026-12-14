# Teste de Tokenização com `tiktoken`

Este projeto contém um exemplo simples em Python ([`teste_tiktoken.py`](./teste_tiktoken.py)) demonstrando como converter texto em **tokens** (números inteiros) e reconstruir o texto original utilizando a biblioteca [`tiktoken`](https://github.com/openai/tiktoken), o tokenizador BPE (*Byte Pair Encoding*) criado pela OpenAI.

## Pré-requisitos

- Python 3.8+
- Biblioteca `tiktoken` instalada:

```bash
pip install tiktoken
```

## Como executar

No diretório do projeto, execute:

```bash
python teste_tiktoken.py
```

> **Atenção:** nunca nomeie o script como `tiktoken.py`, pois o Python tentará importar o próprio arquivo em vez da biblioteca instalada, gerando um erro de *circular import* (`AttributeError`).

## Explicação do código

```python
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
```

### Passo a passo

1. **`import tiktoken`**  
   Importa a biblioteca de tokenização da OpenAI.
2. **`enc = tiktoken.get_encoding("gpt2")`**  
   Carrega a codificação (vocabulário e regras BPE) usada pelo modelo **GPT-2**. Na primeira execução, o `tiktoken` baixa e armazena em cache local os arquivos do vocabulário.
3. **`texto = "Olá, engenharia de IA!"`**  
   Define a string de entrada que será tokenizada.
4. **`tokens = enc.encode(texto)`**  
   Divide o texto em subpalavras/pedaços conhecidos pelo vocabulário do GPT-2 e retorna uma lista com os IDs numéricos correspondentes.
5. **`print(...)` e `len(tokens)`**  
   Exibe o texto original, a lista de IDs gerados e a quantidade total de tokens.
6. **`enc.decode(tokens)`**  
   Faz o processo inverso: converte a lista de IDs de volta para o texto original, comprovando que a tokenização é reversível sem perda de informação.

## Saída esperada

```text
Olá, engenharia de IA!
IDs dos tokens: [30098, 6557, 11, 1786, 268, 9869, 544, 390, 35229, 0]
Quantidade: 10
Reconstruído: Olá, engenharia de IA!
```

### Como o texto é dividido em tokens

A frase tem 4 palavras, mas gera **10 tokens** porque o vocabulário do GPT-2 foi treinado majoritariamente em inglês e quebra palavras menos frequentes (como termos em português ou caracteres acentuados) em subpalavras:

| # | ID do Token | Texto decodificado |
|---|-------------|--------------------|
| 1 | `30098`     | `"Ol"`             |
| 2 | `6557`      | `"á"`              |
| 3 | `11`        | `","`              |
| 4 | `1786`      | `" eng"`           |
| 5 | `268`       | `"en"`             |
| 6 | `9869`      | `"har"`            |
| 7 | `544`       | `"ia"`             |
| 8 | `390`       | `" de"`            |
| 9 | `35229`     | `" IA"`            |
| 10| `0`         | `"!"`              |

Note que os espaços em branco ficam acoplados ao início dos tokens seguintes (como `" eng"`, `" de"` e `" IA"`), comportamento padrão do BPE do GPT-2.
