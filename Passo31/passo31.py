# ── Passo 31: Configuração da arquitetura GPT-2 124M (GPT_CONFIG_124M) ───────
# 1. Centraliza em um único dicionário (GPT_CONFIG_124M) todas as dimensões e
#    hiperparâmetros que definem o modelo GPT-2 pequeno (124M de parâmetros).
# 2. Valida as invariantes estruturais da configuração — como chaves obrigatórias,
#    intervalo válido de dropout e divisibilidade exata de emb_dim por n_heads
#    (768 // 12 = 64 por cabeça, como exigido por MultiHeadAttention no Passo 30).
# 3. Exibe cada hiperparâmetro formatado em tabela no terminal e retorna uma cópia
#    validada da configuração para ser reutilizada por todas as classes do modelo
#    nos próximos passos.

CHAVES_OBRIGATORIAS = (
    "vocab_size",
    "context_length",
    "emb_dim",
    "n_heads",
    "n_layers",
    "drop_rate",
    "qkv_bias",
)

# Um único dicionário guarda todas as dimensões que definem o modelo. Cada classe
# construída a partir daqui lê esses valores, então mudar um número redimensiona
# toda a arquitetura de forma consistente.
GPT_CONFIG_124M = {
    "vocab_size":     50257,   # quantos tokens diferentes existem (BPE do GPT-2, Passo 13)
    "context_length": 1024,    # máximo de tokens que o modelo consegue observar de uma só vez
    "emb_dim":        768,     # quantidade de números por token em toda a arquitetura
    "n_heads":        12,      # cabeças de atenção por bloco Transformer (Passo 30)
    "n_layers":       12,      # quantos blocos Transformer são empilhados em sequência
    "drop_rate":      0.1,     # probabilidade de dropout durante o treinamento (Passo 29)
    "qkv_bias":       False,   # adicionar termos de viés às projeções Q/K/V? (GPT-2 original usa True; ajustaremos depois)
}


def validar_config_gpt(config):
    """Valida chaves obrigatórias, faixas de valores e divisibilidade de emb_dim por n_heads."""
    faltantes = [chave for chave in CHAVES_OBRIGATORIAS if chave not in config]
    if faltantes:
        raise KeyError(f"Chaves obrigatórias ausentes na configuração: {faltantes}")

    for chave in ("vocab_size", "context_length", "emb_dim", "n_heads", "n_layers"):
        if not isinstance(config[chave], int) or isinstance(config[chave], bool) or config[chave] <= 0:
            raise ValueError(f"'{chave}' deve ser um inteiro positivo (recebido: {config[chave]!r})")

    if config["emb_dim"] % config["n_heads"] != 0:
        raise ValueError(
            f"emb_dim ({config['emb_dim']}) deve ser divisível igualmente por n_heads ({config['n_heads']})"
        )

    if not (0.0 <= config["drop_rate"] < 1.0):
        raise ValueError(
            f"drop_rate deve estar no intervalo [0.0, 1.0) (recebido: {config['drop_rate']!r})"
        )

    if not isinstance(config["qkv_bias"], bool):
        raise TypeError(f"qkv_bias deve ser booleano (recebido: {type(config['qkv_bias']).__name__})")

    return config


def obter_config_gpt(sobrescrever=None):
    """Retorna uma cópia validada de GPT_CONFIG_124M, permitindo sobrescrever parâmetros pontuais."""
    config = dict(GPT_CONFIG_124M)
    if sobrescrever:
        config.update(sobrescrever)
    return validar_config_gpt(config)


def exibir_config_gpt(config):
    """Imprime cada hiperparâmetro do dicionário de configuração em formato alinhado."""
    for chave, valor in config.items():
        print(f"  {chave:<16} {valor}")


def executar():
    """Carrega, valida e exibe a configuração GPT_CONFIG_124M do modelo GPT-2 pequeno."""
    config = obter_config_gpt()
    exibir_config_gpt(config)
    return config


if __name__ == "__main__":
    executar()
