# Experimento RVoG: condicionamento da coatenção

Branch: `codex/rvog-conditioned`.

Esta variante codifica, por patch, as coerências de volume complexas e derotadas de L/P, `kz`, atenuação calibrada e indicadores de validade. O embedding físico é somado aos tokens das três modalidades antes do Transformer de coatenção. Assim, o contexto físico altera diretamente as representações que produzem as interações L/P/óptico.

Os atributos vêm do `extras` criado por `preparar_batch_v2`; valores não finitos viram zero e os indicadores `physics_valid_*` preservam a informação de disponibilidade. A calibração continua sendo a existente no pipeline, restrita ao treino.

Para treinar, use o pipeline retomável normal com o modelo `tcct`. Os demais modelos recebem a nova entrada opcional e a ignoram, preservando as comparações de controle. Esta branch não altera os pesos ou resultados já salvos em outras branches.
