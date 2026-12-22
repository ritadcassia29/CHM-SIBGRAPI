# Experimento RVoG: interação complexa guiada pela fase

Branch: `codex/rvog-complex-attention`.

Esta variante fornece à coatenção os pares real/imaginário das coerências de volume de L/P, antes e depois da derrotação. Uma projeção aprendida produz uma rotação latente compartilhada: ela é adicionada aos tokens L e subtraída dos tokens P antes da interação Transformer. Isso faz a compatibilidade entre bandas responder explicitamente à informação complexa observada, mantendo os encoders CVNN.

O condicionamento usa as coerências já materializadas pelo dataset e não recalibra fase com validação/teste. É uma primeira implementação de atenção sensível à fase; a rotação ocorre no espaço latente real, não é uma camada de atenção complexa estrita com produto hermitiano.

Para treinar, use o pipeline retomável normal com o modelo `tcct`. Os modelos de controle aceitam a entrada opcional e a ignoram. Esta branch é independente das outras duas.
