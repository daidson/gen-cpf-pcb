# Padrão de comunicação visual científica

Diretriz do autor em 26/11/2026. Aplica-se a figuras, tabelas, gráficos,
arquiteturas e imagens do projeto. O objetivo é comunicar o método e a evidência
com precisão no formato de um artigo, mantendo as limitações explícitas.

## Figuras metodológicas e arquiteturas

- Uma pergunta visual por figura; painéis identificados como (a), (b), etc.
- Mostrar entidades, operadores, relações e fronteiras de supervisão. Nomes
  de arquivos, responsáveis, prazos e listas de implementação ficam na documentação.
- Usar notação definida e consistente entre figura, legenda, equações e texto.
  Distinguir arquitetura do detector, método experimental e fluxo de trabalho.
- Preferir texto curto, formas simples, linhas finas e espaço branco. Evitar
  cartões de interface, sombras, grandes cabeçalhos, ícones decorativos e
  parágrafos dentro dos blocos. Cor codifica domínio ou método, não decoração.
- O diagrama deve ser compreensível em tons de cinza e não depender apenas
  de cor. Setas de tipos distintos precisam de explicação na legenda.
- Incluir somente partes sustentadas pelo protocolo. Uma escolha ainda aberta
  fica na legenda/nota; não introduzir componentes fictícios para completar o desenho.
- Diagramas são abstrações: declarar quais decisões não estão representadas.
  Uma seta não pode sugerir mistura entre braços, acesso a GT ou feedback de TEST.

## Escala, tipografia e exportação

- Projetar primeiro para a largura final: 85 mm (uma coluna) ou aproximadamente
  178 mm (duas colunas), adaptando ao modelo da disciplina quando conhecido.
- Conferir o tamanho efetivo do texto nessa largura. Referência inicial: 8–10 pt;
  reduzir conteúdo ou dividir painéis antes de diminuir letras para caber.
- PDF/SVG vetoriais para diagramas e gráficos; PNG é prévia. Guardar o gerador,
  a configuração, os dados/manifestos e as legendas junto ao artefato.
- Conferir recortes, cruzamentos, fontes e impressão em cinza. Legendas completas
  ficam no manuscrito ou no pacote de revisão, não como texto dentro dos blocos.

## Tabelas

- Título/legenda acima; cabeçalhos explícitos com unidade, população e condições.
- Estilo booktabs: poucas linhas horizontais, sem grade vertical, sem cores
  arbitrárias. Alinhar números e manter precisão significativa consistente.
- Separar valores medidos, configurações propostas e ausências. Nunca preencher
  resultados inexistentes com números ilustrativos ou zeros ambíguos.
- Indicar número de sementes/placas e definição de incerteza quando houver.
  Destaques devem seguir uma comparação definida, não apenas o maior número.

## Gráficos de resultados

- Gerar a partir de saídas rastreáveis. Não criar séries sintéticas para simular
  resultados do projeto. Diagrama matemático ilustrativo deve ser identificado.
- Eixos com métrica, unidade e limites justificáveis; mesma escala em comparações.
  Evitar 3D, suavização sem justificativa e linhas entre categorias sem continuidade.
- Mostrar observações/repetições quando viável. Barras/bandas precisam declarar
  se são desvio, erro, intervalo ou outro resumo; não inventar incerteza com uma seed.
- Distinguir IC AP de média multiclasse, contagem de acurácia e diagnósticos de
  evidência de mecanismo. Separar exploração de análise predefinida.

## Imagens e exemplos qualitativos

- Usar imagens reais do dataset com ID, domínio, split, escala e proveniência.
  Não substituir amostras experimentais por imagens geradas por IA.
- Mesma região, escala e limiar nos painéis comparativos; legenda de GT,
  predição, classe e score. Declarar se boxes são AABB, rotacionadas ou recortadas.
- Não mudar pixels, geometria ou GT para melhorar a aparência de uma detecção.
  Ajustes de exibição devem ser descritos e iguais entre comparadores.
- Regra de seleção de exemplos antes da inspeção final; cobrir falhas e casos
  típicos. Extremos são diagnósticos, não amostra representativa.

## Processo de revisão

Definir intenção → escolher representação → renderizar → conferir semântica e
escala → criticar → revisar → versionar. A revisão da apresentação não substitui a validação dos fatos científicos.
Preservar versões enviadas aos revisores. A1 é material de especificação; A2
inicia a figura metodológica em linguagem acadêmica. A mudança visual não altera
splits, ruído, modelo ou orçamento de treinamento.
