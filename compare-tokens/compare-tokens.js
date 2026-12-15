// - "Vocabulário médio (~50.000): 3 pedaços - under-standing."
// - "Vocabulário grande (~200.000): 2 pedaços - só 'under' + 'standing'."

import Anthropic from "@anthropic-ai/sdk";
import { encode as encodeGpt, decode as decodeGpt } from "gpt-tokenizer/model/gpt-4o";

const CLAUDE_MODEL = "claude-opus-5";
const OPENAI_MODEL_LABEL = "gpt-4o (encoding o200k_base)";

//const text = "The quick brown fox jumps over the lazy dog while eating an organization's strawberry.";
const text = "A raposa marrom rápida pula sobre o cão preguiçoso enquanto come o morango da organização.";

async function countClaudeTokens(input) {
  const client = new Anthropic(); // usa ANTHROPIC_API_KEY do ambiente
  const result = await client.messages.countTokens({
    model: CLAUDE_MODEL,
    messages: [{ role: "user", content: input }],
  });
  return result.input_tokens;
}

function tokenizeGpt(input) {
  const ids = encodeGpt(input);
  // Decodificar token a token mostra a "quebra" real do texto.
  // Alguns tokens podem representar só um pedaço de um caractere multibyte
  // (acentos, emojis) - nesse caso o decode isolado pode vir com caracteres
  // estranhos; isso também é uma informação real sobre como o BPE funciona.
  const pieces = ids.map((id) => decodeGpt([id]));
  return { count: ids.length, ids, pieces };
}

async function main() {
  const input = process.argv.slice(2).join(" ") || text;

  console.log("Texto:");
  console.log(`  "${input}"`);
  console.log(`  (${input.length} caracteres)\n`);

  const gpt = tokenizeGpt(input);
  console.log(`OpenAI - ${OPENAI_MODEL_LABEL}:`);
  console.log(`  Tokens: ${gpt.count}`);
  console.log(`  Pedaços: ${gpt.pieces.map((p) => JSON.stringify(p)).join(" | ")}`);
  console.log(`  IDs: [${gpt.ids.join(", ")}]\n`);

  console.log(`Anthropic - ${CLAUDE_MODEL}:`);
  if (!process.env.ANTHROPIC_API_KEY) {
    console.log("  Pulado: defina a variável de ambiente ANTHROPIC_API_KEY para contar tokens no Claude.");
    return;
  }

  try {
    const claudeCount = await countClaudeTokens(input);
    console.log(`  Tokens: ${claudeCount}`);

    const diff = claudeCount - gpt.count;
    const diffLabel = diff === 0 ? "mesma quantidade" : diff > 0 ? `+${diff} no Claude` : `${diff} no Claude`;
    console.log(`\nComparação: GPT = ${gpt.count} | Claude = ${claudeCount} (${diffLabel})`);
  } catch (err) {
    console.error(`  Erro ao consultar a API da Anthropic: ${err.message}`);
  }
}

main();
