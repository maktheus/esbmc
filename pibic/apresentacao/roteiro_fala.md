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

**[10]** A terceira frente é a correção dos pesos, e aqui a questão é o que as provas garantem. A prova da correção
dos pesos nulos pergunta se existe um número positivo que, multiplicado pelo peso, dê zero. Com o peso igual a zero,
existe. Quando o peso é trocado por um oitavo, como aparece na tela, deixa de existir, e isso vale para qualquer
modelo. Reescrevendo as três provas, cada uma se reduz a uma condição sobre o próprio valor trocado: a dos pesos
nulos só falha se o valor for zero; a dos sinais, se for negativo; a do decaimento, abaixo de menos noventa e cinco.
A prova confirma a troca, mas não diz nada sobre o comportamento, e por isso o passo seguinte foi medir.

**[11]** Essa medição foi feita no modelo real de vinte e sete bilhões. A primeira linha é o controle, o modelo
comparado com ele mesmo, e mostra que a medição é estável. As demais são as correções: nenhuma muda a acurácia de
forma detectável, e a dos pesos nulos, assim como a combinação de todas, aumenta um pouco a perplexidade, com o
intervalo fora do zero. Nos prompts originais, as versões corrigidas responderam igual ao modelo original, que já
recuperava o código atribuído a uma das correções. A correção do template não é aceita pelas regras do próprio
template, e o servidor não carrega. O que resolveu as respostas vazias foi desligar o raciocínio na requisição. As
propriedades que a auditoria encontrou existem nos pesos, mas não viram falhas de comportamento.

**[12]** Voltando ao tanque: o modelo erra onde importa? Nos trinta e três estados, o Qwen com prompt em texto livre
manteve a válvula fechada em todos os quinze casos acima do limite, em quatro e em oito bits. Com o prompt
estruturado, os erros caem para cinco e dois, e o Nimble não erra. Só trocar a quantização muda sete das trinta e
três decisões. E o ciclo de repetição só aparece quando o prompt pede repetição. Ou seja, a falha acontece com a
entrada normal, sem precisar de ataque.

**[13]** Se não dá para garantir o comportamento do modelo, dá para garantir o ponto em que o comando chega à
válvula. É aí que entra o filtro do começo: seis linhas de C que, se o nível passa do limite, forçam a abertura e,
caso contrário, repassam o que o modelo mandou. Na animação, o modelo manda manter fechado e o filtro transforma isso
em abrir. O ESBMC prova as duas propriedades para qualquer nível, qualquer limite e qualquer resposta do modelo; sem
o filtro, ele mostra o contraexemplo. Nos trinta e três estados, o transbordo vai a zero em todas as configurações.
As aberturas desnecessárias abaixo do limite continuam, porque o filtro, por definição, não mexe nelas.

**[14]** Esses resultados têm limites. Usamos uma única placa de vídeo, com parte do modelo no processador, e o
controle mostra que isso não afetou a medição. O crescimento medido é um limite inferior. A propagação de intervalos
garante a conta em precisão dupla, e não a do servidor. E testamos um único cenário de planta. Os próximos passos
saem desses limites: provar o tanque em malha fechada por indução no ESBMC, usar um método de cotas mais justo e
medir a correção de recorte, que ficou pendente.

**[15]** Voltando à pergunta do começo: é possível dar uma garantia formal sobre um modelo de linguagem, que não é
determinístico, quando ele atua no controle de uma planta? No nível dos pesos, as medições indicam que não: a
sensibilidade era subestimada, a garantia válida não passa de uma camada e as correções não mudaram o
comportamento. No nível da planta, sim: verificando com o ESBMC o filtro entre o modelo e a válvula, conseguimos uma
prova que vale para qualquer resposta do modelo e que zerou o transbordo. O código e os registros estão no
repositório. Obrigado.
