# ── Passo 08: Dividindo texto em tokens com expressões regulares ──────────────
# 1. Demonstra três tentativas progressivas de quebrar uma frase em tokens.
# 2. Usa re.split(padrao, texto) com parênteses (...) para manter os separadores
#    na saída, em vez de descartar a pontuação.
# 3. Chega ao padrão completo de pontuação (PADRAO_SEPARACAO), que será reutilizado
#    para construir o vocabulário nos próximos passos.

import re  # expressões regulares: busca e divisão de texto por padrões

FRASE_EXEMPLO = "Curiouser and curiouser! -- said Alice, who was much surprised."

# Padrão completo de separação (versão mantida para os próximos passos):
#   [,.:;?_!"()\']  qualquer um destes sinais de pontuação
#   |--             ou um travessão duplo
#   |\s             ou qualquer caractere de espaço em branco
PADRAO_SEPARACAO = r'([,.:;?_!"()\']|--|\s)'


def dividir_por_espacos(texto):
    """Tentativa 1: divide apenas em espaços em branco (\\s), mantendo-os na lista."""
    return re.split(r"(\s)", texto)


def dividir_espacos_virgula_ponto(texto):
    """Tentativa 2: separa também vírgulas e pontos ([,.]) e descarta espaços vazios."""
    return [t for t in re.split(r"([,.]|\s)", texto) if t.strip()]


def tokenizar(texto, padrao=PADRAO_SEPARACAO):
    """Tentativa 3: separa palavras e pontuação completa, removendo espaços extras."""
    # .strip() descarta pedaços vazios ou compostos apenas por espaços em branco
    return [t.strip() for t in re.split(padrao, texto) if t.strip()]


def executar():
    """Executa as três tentativas de tokenização na frase de exemplo e exibe o resultado."""
    tentativa_1 = dividir_por_espacos(FRASE_EXEMPLO)
    tentativa_2 = dividir_espacos_virgula_ponto(FRASE_EXEMPLO)
    tokens      = tokenizar(FRASE_EXEMPLO)

    print("split por espaços:     ", tentativa_1[:12])
    print("...com , e .:          ", tentativa_2[:12])
    print("pontuação completa:    ", tokens)
    return tokens


if __name__ == "__main__":
    executar()
