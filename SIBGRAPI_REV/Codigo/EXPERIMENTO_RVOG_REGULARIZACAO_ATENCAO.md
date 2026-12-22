# Experimento RVoG: regularização suave do gating

Branch: `codex/rvog-attention-regularizer`.

Esta variante mantém a coatenção aprendida e regulariza sua saída de pesos por modalidade. Quando há geometria RVoG válida, cria um prior suave a partir da qualidade óptica/SAR e da validade física de L/P; mistura 15% desse prior com 85% dos pesos aprendidos. Sem física válida, o gating original é preservado exatamente.

É uma regularização de modalidade, não uma supervisão de cada cabeça/token de atenção. O objetivo é testar primeiro se a disponibilidade física melhora a seleção entre óptico, L e P sem obrigar o modelo a obedecer a uma relação física rígida.

Para treinar, use o pipeline retomável normal com o modelo `tcct`. Os modelos de controle aceitam a entrada opcional e a ignoram. O coeficiente 0,15 está explícito no código para facilitar uma análise de sensibilidade posterior. Esta branch é independente das outras duas.
