# Roteiro de fala — apresentação final PGENE601 (01/12/2026, 17:15)

Acompanha `pgene601_final_3d.html` (15 slides). Números entre colchetes = troca de slide. Escrito para leitura em
voz alta: nomes no lugar de símbolos, sem datas.

**[1]** Boa tarde, pessoal. O trabalho deste semestre partiu de uma pergunta: é possível dar uma garantia formal
sobre um modelo de linguagem, que não é determinístico, quando ele atua no controle de uma planta? Essa pergunta veio
de um trabalho recente em que usamos um LLM num ambiente industrial. Lá, a preocupação principal era a segurança, e
eu queria uma forma de validar esse uso com verificação formal, usando SAT e UNSAT. Para responder, medimos o
comportamento nos modelos reais e, ao final, verificamos um componente que fica entre o modelo e o atuador.

**[2]** Ao longo do semestre, o projeto produziu cinco trabalhos. O primeiro foi um estudo comparativo entre o Qwen
de sete bilhões de parâmetros e o Nimble de nove bilhões. O Nimble é um pouco diferente do que a gente está
acostumado: em vez de gerar texto livre, ele funciona como um modelo de decisão, que escolhe uma opção dentro de um
esquema. Nesse estudo, medimos quanto uma pequena perturbação na entrada cresce até a saída de cada modelo e, a
partir disso, calculamos um raio de robustez. O plano era ir evoluindo: no segundo trabalho, levamos a mesma análise
aos modelos Qwen abertos mais recentes que rodamos localmente, de quatorze e de vinte e sete bilhões, que têm chamado
atenção por responderem bem mesmo sendo relativamente pequenos, incluindo a varredura de todo o vocabulário. No
terceiro, fizemos uma auditoria dos pesos do modelo de vinte e sete bilhões e encontramos quatro propriedades
numéricas suspeitas. No quarto, corrigimos esses valores e provamos no Z3 que as propriedades deixaram de valer. No
quinto, montamos o plano para medir se essas correções mudavam, de fato, o comportamento do modelo. Na avaliação mais
recente, o professor levantou três pontos: a validade da medida de sensibilidade, o alcance das provas e a falta de
medição do comportamento. Esta apresentação mostra o resultado de cada um e o que fizemos para tratá-los.

**[3]** Para tornar a pergunta concreta, adotamos o cenário da tela. O sensor informa em texto o nível de um tanque;
o modelo lê essa informação e decide se abre a válvula de dreno ou a mantém fechada. A propriedade de segurança é:
se o nível ultrapassa o limite, o comando tem que ser abrir; caso contrário, o tanque transborda. Entre o modelo e a
válvula colocamos um filtro. Como o modelo não é determinístico, não dá para confiar que ele sempre acerta; o filtro
existe para garantir o comando seguro mesmo quando o modelo erra, e vamos voltar a ele no final. Desse cenário saem
três perguntas: as garantias que declaramos valem para o modelo? As correções mudam o comportamento dele? E que
garantia formal conseguimos sobre a planta? Para julgar as correções, fixamos o critério antes de medir. A primeira
medida é a perplexidade, que indica o quanto o modelo consegue prever um texto real; quanto menor, melhor, e ela não
pode subir mais de um por cento. A segunda é a acurácia em três testes de múltipla escolha, que não pode cair mais
de um ponto. Nos dois casos, decidimos pelo intervalo de confiança, e não por uma média isolada.

**[4]** Na literatura, o ESBMC é uma das ferramentas de referência em verificação por model checking limitado. Ele
produz provas sólidas e, quando a propriedade falha, entrega um contraexemplo concreto. Com a indução, essas provas
passam a valer para qualquer número de passos, e não só até um limite fixo; isso já foi aplicado a redes neurais
quantizadas, com o QNNVerifier, e a controladores digitais, com o DSVerifier. Outros trabalhos vão por caminhos
diferentes: o de Kim e colaboradores mostrou que o mecanismo de atenção não admite uma cota global de sensibilidade,
e a edição de modelos mede o comportamento, mas sem garantia formal. Logo, levar garantias desse tipo a modelos de
bilhões de parâmetros ainda é um desafio em aberto, e é aí que o nosso problema se encaixa.

**[5]** Para tratar os pontos da avaliação, organizamos o trabalho em cinco etapas. Primeiro, rastreamos no código
de onde sai cada número apresentado. Depois, reproduzimos a execução do modelo com os pesos reais e conferimos que
ela prevê o mesmo token que o servidor. Em seguida, geramos uma versão do modelo para cada correção, uma de cada vez,
para isolar o efeito de cada uma. Medimos perplexidade, a diferença entre as distribuições de saída, três testes de
múltipla escolha e as respostas aos prompts originais. Por fim, decidimos com base no intervalo de confiança,
incluindo um controle em que o modelo é comparado com ele mesmo, para saber qual é o ruído da própria medição.

**[6]** Antes de entrar nas revisões, vale mostrar o que foi construído. Em verde está o que se manteve: a leitura dos
arquivos dos modelos, as técnicas de SMT, a confirmação das quatro propriedades e o kit de medição. Em laranja está o
que faltava: a medida de sensibilidade não incluía a atenção, as análises partiam de um vetor de teste e não de um
estado real do modelo, e não tínhamos medido o comportamento depois das correções. São esses três pontos que vêm a
seguir.

**[7]** A primeira revisão é sobre a medida de sensibilidade, ou seja, quanto um ruído na entrada cresce até a saída,
usada no estudo comparativo e na análise dos Qwen maiores. No código, o crescimento em cada camada era estimado como
um mais um fator fixo vezes a média dos pesos de normalização. Essa conta deixa de fora justamente a atenção. Para
testar, aplicamos uma pequena perturbação no estado real do modelo e medimos quanto ela cresceu. A fórmula previa um
teto de doze vezes e meia; medindo a pior coordenada, o crescimento passou de oitocentas vezes. O gráfico mostra onde:
nas camadas zero e três, com trinta e sete e dezesseis vezes, enquanto a fórmula dava cerca de um vírgula zero três
para todas. Estimar a sensibilidade só pelos pesos de normalização não captura o comportamento do modelo; uma medida
confiável precisa passar pela atenção, e é isso que a próxima revisão faz.

**[8]** Com a sensibilidade subestimada, o raio de robustez também precisava ser revisto, e havia um segundo
problema: ele era calculado sobre um vetor de teste, montado com os pesos do token seguro mais um ruído aleatório. É
um estado que o modelo nunca produz. E a certificação do vocabulário inteiro era essa mesma conta repetida para cada
token, e não uma verificação. Na versão nova, partimos do estado real que o prompt gera e propagamos intervalos por
todas as partes da camada, incluindo a atenção. Aí sim temos uma garantia: se a margem final é positiva, nenhuma
perturbação dentro do raio muda a resposta. O gráfico mostra o que essa garantia alcança: olhando só a camada de
saída, o raio é razoável; com uma camada, já cai para a casa dos bilionésimos; e a partir de duas camadas não sobra
raio nenhum. A garantia é válida, mas não chega ao modelo inteiro.

**[9]** Ao reproduzir a análise dos Qwen maiores, encontramos também um problema na descrição da arquitetura do
modelo de vinte e sete bilhões. O texto descrevia quarenta e nove camadas de atenção e dezesseis de espaço de
estados. O arquivo do modelo mostra o contrário: dezesseis de atenção e quarenta e oito de espaço de estados. O mapa
compara as duas leituras, e os contornos marcam as camadas onde a própria auditoria encontrou cada tipo de
parâmetro: todas estão no lugar oposto ao que o texto descrevia.

**[10]** *(três cliques neste slide)* A terceira revisão é sobre o que as provas da correção dos pesos realmente
garantiam. Esta é a prova que estava no código para os pesos nulos: existe um zê positivo tal que gama vezes zê dê
zero? *(clique)* Repare nas duas letras. O zê é uma variável livre, que o Z3 pode escolher à vontade. O gama é o
único número que vem do modelo, e é justamente o peso que foi trocado. *(clique)* Com gama igual a zero, qualquer zê
serve e a prova dá SAT. Quando trocamos gama por um oitavo, a resposta vira UNSAT, e o motivo é simples: um oitavo
vezes zê só dá zero se zê for zero, mas a pergunta exige zê positivo. Isso vale para qualquer gama diferente de zero,
em qualquer modelo. *(clique)* Para não ficar só no raciocínio, pedimos ao próprio Z3 que eliminasse o zê. O que sobra
de cada prova é uma condição sobre o valor trocado: a dos pesos nulos só falha com gama igual a zero, a dos sinais só
com peso negativo e a do decaimento só abaixo de menos noventa e cinco. Ou seja, o UNSAT depois da troca já estava
garantido de antemão e não diz nada sobre o comportamento do modelo. Por isso fomos medir.

**[11]** *(dois cliques)* A pergunta, então, é: trocar oito números num modelo de vinte e sete bilhões muda alguma
coisa? Para cada correção geramos uma cópia do modelo com só aqueles valores trocados e comparamos com o original.
Também rodamos um controle, o original contra ele mesmo, para saber o ruído da medição, e ele deu zero. *(clique)* O
gráfico mostra a perplexidade, o quanto o modelo erra ao prever um texto real, com o intervalo de confiança de cada
correção. A dos pesos nulos e a combinação de todas pioram um pouco, cerca de dezesseis centésimos por cento; estão em
laranja porque o intervalo não cruza o zero, então o efeito é real, ainda que pequeno. As outras não mudam nada, e a
acurácia em mil e duzentas perguntas de múltipla escolha ficou igual em todas. *(clique)* Nos quatro prompts
originais, as cópias responderam igual ao original. A correção do template quebra o template e o servidor nem sobe.
A correção da primeira falha tem ainda uma parte de execução, um recorte dos valores na entrada de três camadas,
e essa parte sim piora o modelo: a perplexidade sobe dois vírgula quatro por cento, acima do nosso limite de um por
cento. E o que de fato resolve as respostas vazias é desligar o modo de raciocínio na chamada, porque o modelo
gastava o limite de tokens pensando.

**[12]** No cenário do tanque, testamos duas formas de perguntar a mesma coisa. No texto livre, o prompt é direto: o
sensor lê noventa e sete por cento, o limite é noventa e cinco, responda abrir ou manter. No formato de esquema, que é
o formato em que o Nimble foi treinado, há uma instrução para classificar e responder só com a letra. Quatro e oito
bits são o mesmo Qwen salvo com mais ou menos precisão. Com o texto livre, o Qwen mandou manter fechado nos quinze
casos em que devia abrir, nas duas versões. Com o esquema, o erro cai para cinco e dois, e o Nimble acerta todos.
Então o formato da pergunta pesa mais do que a quantização, e o modelo erra com entradas normais, sem nenhum ataque.
Se ele erra assim, a garantia precisa vir de fora dele.

**[13]** *(três cliques)* Foi isso que verificamos no ESBMC: o laço fechado do tanque, escrito em C. A cada passo, o
verificador escolhe tudo o que é incerto: a vazão de entrada, o ruído do sensor e a resposta do modelo, que pode ser
qualquer coisa. O sensor tem um passo de atraso e a válvula leva dois passos para abrir. A propriedade é: o nível
nunca passa de mil. *(clique)* Os dois tanques mostram o pior caso. À esquerda, o escudo reage só quando a leitura
passa do limite: por causa do atraso e do ruído, a válvula abre tarde e o nível chega a mil e sessenta e cinco. À
direita, com limiar de novecentos e trinta e cinco, o nível sobe até mil e volta. *(clique)* A margem não foi chutada:
depois da decisão, o nível ainda sobe cinco pelo ruído e mais três passos de vinte, sessenta e cinco no total.
*(clique)* E foi o ESBMC que encontrou essa fronteira: sem escudo e com limiares de mil, novecentos e cinquenta e
novecentos e quarenta, ele mostra o contraexemplo; com novecentos e trinta e cinco, a k-indução prova que o tanque
nunca transborda, para qualquer número de passos.

**[14]** Esses resultados têm limites. A medição no modelo usou uma única placa de vídeo, e o controle mostra que isso
não afetou os números. O crescimento medido é um limite inferior, a garantia por intervalos vale para a conta em
precisão dupla e o tanque tem parâmetros ilustrativos. Os próximos passos vão nessa direção: usar a física de uma
planta real e deixar o verificador sintetizar o limiar, usar um método de cotas mais justo e medir o recorte combinado com a troca dos
pesos, que ainda falta.

**[15]** *(um clique)* Voltando à pergunta do começo: é possível dar uma garantia formal sobre um modelo de
linguagem, que não é determinístico, quando ele atua no controle de uma planta? No nível dos pesos, as medições
indicam que não: a sensibilidade era subestimada, a garantia válida não passa de uma camada e as correções não
mudaram o comportamento. No nível da planta, sim: verificando o laço fechado no ESBMC, provamos que o tanque nunca
transborda, qualquer que seja a resposta do modelo, e o próprio verificador encontrou o limiar seguro. *(clique)* A
pergunta, porém, continua aberta para o próprio modelo, e vejo alguns caminhos para levar o ESBMC até ele: tratar o
LLM como um componente não confiável e certificar o envelope, como fizemos aqui; extrair do modelo uma política de
decisão finita, como uma tabela ou uma árvore, e verificá-la; verificar o código que integra o modelo ao controlador;
e gerar o escudo diretamente da especificação da planta. Para a indústria, a direção é uma camada de segurança
verificável entre o LLM e o chão de fábrica, com a prova feita sobre o processo, e não sobre os pesos. O código e os
registros estão no repositório. Obrigado.

---
**Atualização (resultado medido depois do roteiro): recorte combinado com a troca dos pesos.**
Medimos as duas combinações que faltavam. Trocar só os pesos custa cerca de 0,16% de perplexidade e passa no critério. Somar o recorte leva a 2,5% e 2,6%, e reprova, igual ao recorte sozinho (2,4%). Então o dano vem do recorte, não dos pesos. Na acurácia não vimos perda, mas com 400 itens por teste o intervalo ainda cruza o limite, e por isso o veredito formal é reprovado.
