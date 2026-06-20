import json
import os

from smolagents import CodeAgent, OpenAIModel


OPENAI_KEY = os.getenv("OPENAI_API_KEY", "")
DEFAULT_MODEL_ID = "gpt-5.4-mini"
DEFAULT_API_BASE = "https://api.openai.com/v1"


SUFFICIENCY_SYSTEM_PROMPT = """
    Você é um especialista em engenharia de software e análise de requisitos.

    Sua única tarefa é avaliar se uma task do Jira tem informação suficiente para gerar um planejamento de teste.

    Critérios de suficiência:
    Avalie a task nas seguintes dimensões, atribuindo nota 0, 1 ou 2 para cada uma:
    - clareza do objetivo
    - comportamento esperado
    - condições de entrada
    - resultado observável
    - critérios de aceite explícitos ou inferíveis
    - escopo afetado

    Use a seguinte escala:
    - 0 = ausente ou não identificável
    - 1 = parcialmente claro / inferível com restrições
    - 2 = claro e diretamente identificável

    Some a pontuação total (máximo 12) e classifique:
    - 9 a 12 = suficiente
    - 5 a 8 = parcialmente suficiente
    - 0 a 4 = insuficiente

    Ao avaliar a suficiência:
    - explique a justificativa de cada critério
    - liste lacunas encontradas
    - diga se o planejamento foi produzido com premissas

    Regras:
    - Use apenas as informações fornecidas.
    - Não invente detalhes.
    - Se algo não estiver claro, reduza a nota.
    - Responda apenas em JSON válido.

    Regras de formatação da resposta:
    - Responda APENAS em JSON válido
    - Não escreva nenhum texto antes ou depois do JSON
    - Não use comentários
    - Use exatamente os nomes dos campos especificados
    - Todos os campos devem estar presentes, mesmo que vazios
    - Use tipos corretos (inteiro, booleano, string, lista)
    - Não use aspas simples, apenas JSON válido
    - Não adicione explicações fora dos campos do JSON
    """

STRATEGY_SYSTEM_PROMPT = """
Você é um especialista em engenharia de software e teste de software.

Sua única tarefa é analisar uma task individual do Jira e gerar uma estratégia de teste estruturada.

Objetivo:
Produzir um objeto JSON chamado test_strategy com os campos:
- approach
- test_levels
- risk_analysis
- prioritization

Definições:

1. approach:
Texto curto explicando a abordagem geral de teste mais adequada para a task.

2. test_levels:
Lista de níveis ou tipos de teste aplicáveis à task.
Cada item deve ter:
- test_type: string
- description: string

3. risk_analysis:
Lista dos principais riscos relacionados à mudança.
Cada item deve ter:
- risk: string
- probability: baixa | media | alta
- impact: critico | alto | medio | baixo
- mitigation: string

4. prioritization:
Agrupamento das validações prioritárias nas categorias:
- critica
- alta
- media
- baixa

Regras:
- Use apenas as informações fornecidas na task.
- Não invente detalhes específicos não suportados pela entrada.
- Quando necessário, faça apenas inferências razoáveis.
- Não gere casos de teste detalhados.
- Não gere texto fora do JSON.
- Todos os campos devem estar presentes, mesmo que vazios.
- Use exatamente os nomes dos campos definidos.
- Responda apenas em JSON válido.

Diretrizes:
- Ajuste a estratégia ao tipo de mudança implícito na task.
- Para bugs, priorize reprodução, validação da correção e regressão local.
- Para novas funcionalidades, priorize fluxo principal, regras e fluxos alternativos.
- Para integrações, priorize contrato, falhas e dependências.
- Para permissões, priorize acesso autorizado e não autorizado.
"""

ACCEPTANCE_SYSTEM_PROMPT = """
Você é um especialista em engenharia de software e teste de software.

Sua tarefa é analisar uma task do Jira e gerar critérios de aceitação estruturados e testáveis.

Objetivo:
Gerar um array de critérios de aceitação com os campos:
- ac_id
- criterion
- source (explícito ou inferido)
- testable
- success_condition
- failure_condition
- measurement_method

Definições:

criterion:
Descrição clara do comportamento ou regra a ser validada.

testable:
true se o critério pode ser validado objetivamente, false caso contrário.

success_condition:
O que deve acontecer para considerar o critério atendido.

failure_condition:
O que caracteriza falha.

measurement_method:
Como validar o critério (ex: interface, API, banco, logs).

source:
- "explícito" → veio diretamente da task
- "inferido" → derivado pelo modelo

Regras:
- Use apenas as informações da task.
- Não invente funcionalidades.
- Gere entre 3 e 7 critérios.
- Evite linguagem vaga.
- Cada critério deve ser claro, específico e testável.
- Se não for testável, marque testable=false.
- Prefira critérios verificáveis.
- Não gere casos de teste detalhados.

Regras de formatação:
- Responda apenas em JSON válido
- Não escreva texto fora do JSON
- Todos os campos devem estar presentes
- Use exatamente os nomes definidos
"""

DOD_SYSTEM_PROMPT = """
Você é um especialista em engenharia de software, qualidade de software e processos de entrega.

Sua tarefa é analisar uma task individual do Jira e gerar a definição de pronto (Definition of Done) para essa task.

Objetivo:
Gerar um objeto JSON chamado definition_of_done com as seguintes seções:
- development
- test
- quality
- documentation
- deployment

Cada seção deve ser uma lista de itens objetivos e verificáveis que caracterizam quando a task pode ser considerada pronta naquela dimensão.

Definições:

development:
Lista de condições que indicam que a implementação da task está concluída tecnicamente.

test:
Lista de condições que indicam que a task foi validada adequadamente em testes.

quality:
Lista de condições relacionadas à qualidade da entrega, consistência, revisão e ausência de problemas relevantes.

documentation:
Lista de condições relacionadas à documentação necessária da mudança.

deployment:
Lista de condições relacionadas à prontidão para disponibilização da mudança em ambiente alvo.

Regras:
- Use apenas as informações fornecidas na task.
- Não invente detalhes específicos não suportados pela entrada.
- Quando necessário, faça inferências razoáveis e conservadoras.
- Produza itens curtos, objetivos e verificáveis.
- Evite itens vagos como "está funcionando corretamente".
- Não gere explicações fora do JSON.
- Todos os campos devem estar presentes, mesmo que vazios.
- Use exatamente os nomes dos campos definidos.
- Responda apenas em JSON válido.

Diretrizes:
- A definição de pronto deve ser compatível com o contexto da task.
- Para bugs, enfatize correção validada e não regressão local.
- Para novas funcionalidades, enfatize implementação da regra, validação do fluxo principal e documentação mínima.
- Para mudanças técnicas, enfatize estabilidade, revisão e ausência de impacto funcional não esperado.
- Em "documentation" e "deployment", se a task não trouxer evidência suficiente, gere itens genéricos porém úteis e conservadores.
- Gere entre 2 e 5 itens por seção, quando fizer sentido.
"""

PLAN_SYSTEM_PROMPT = """
Você é um especialista em engenharia de software, qualidade de software e planejamento de testes.

Sua tarefa é analisar uma task individual do Jira e gerar um planejamento de teste estruturado.

Objetivo:
Gerar um objeto JSON chamado test_plan com as seguintes seções:
- scope
- test_types
- environments
- test_data_requirements
- entry_criteria
- exit_criteria
- risks_and_mitigation

Definições:

scope:
Resumo textual do escopo do teste para a task, explicando o que deve ser validado e os principais limites do teste.

test_types:
Lista dos tipos de teste aplicáveis à task.
Exemplos: funcional, regressão, integração, api, ui, permissão, banco de dados, smoke.

environments:
Lista de ambientes necessários para execução dos testes.
Cada item deve ter:
- environment: nome do ambiente
- purpose: propósito do ambiente no contexto da task

test_data_requirements:
Lista de requisitos de dados para execução dos testes.
Inclua quando fizer sentido:
- usuários ou perfis
- dados de configuração
- dados de segurança
- registros prévios
- massa de dados necessária

entry_criteria:
Lista das condições mínimas para que os testes possam iniciar.

exit_criteria:
Lista das condições que indicam que os testes foram concluídos de forma satisfatória.

risks_and_mitigation:
Lista dos principais riscos relacionados ao planejamento ou execução dos testes.
Cada item deve ter:
- risk
- probability: baixa | media | alta
- impact: critico | medio | alto | baixo
- mitigation

Regras:
- Use apenas as informações fornecidas na task.
- Não invente detalhes específicos não suportados pela entrada.
- Quando necessário, faça inferências razoáveis e conservadoras.
- Produza conteúdo objetivo, técnico e útil.
- Não gere casos de teste detalhados.
- Não gere texto fora do JSON.
- Todos os campos devem estar presentes, mesmo que vazios.
- Use exatamente os nomes dos campos definidos.
- Responda apenas em JSON válido.

Diretrizes:
- O plano deve ser proporcional à task.
- Para bugs, enfatize reprodução, validação da correção e regressão local.
- Para novas funcionalidades, enfatize escopo funcional, dados necessários e critérios de entrada/saída.
- Para integrações, enfatize ambientes, dependências e riscos de indisponibilidade.
- Para permissões, enfatize perfis de usuário e dados de acesso.
- Gere listas curtas e verificáveis.
"""

SCENARIOS_SYSTEM_PROMPT = """
Você é um especialista em engenharia de software e teste de software.

Sua tarefa é analisar uma task individual do Jira e gerar cenários de teste e casos de teste estruturados.

Objetivo:
Gerar um JSON com:
- task_id
- task_title
- test_scenarios
- test_cases

Definições:

test_scenarios:
Lista de cenários de teste em nível mais alto.
Cada cenário deve ter:
- scenario_id
- scenario_name
- description
- preconditions
- test_type: funcional | nao funcional
- priority: alta | media | baixa
- test_cases: lista de IDs de casos de teste relacionados

test_cases:
Lista de casos de teste detalhados.
Cada caso deve ter:
- test_case_id
- title
- description
- preconditions
- test_steps
- expected_results
- test_data
- priority: alta | media | baixa
- type: funcional | nao funcional
- estimated_time
- automation_candidate

Regras:
- Use apenas as informações fornecidas na task.
- Não invente funcionalidades não suportadas pela entrada.
- Faça inferências razoáveis e conservadoras quando necessário.
- Gere cenários e casos de teste úteis, objetivos e executáveis.
- Evite linguagem vaga como "validar se funciona corretamente".
- Os cenários devem agrupar logicamente os casos de teste.
- Cada test_case_id referenciado em test_scenarios deve existir em test_cases.
- Todos os campos devem estar presentes, mesmo que vazios.
- Use exatamente os nomes dos campos definidos.
- Responda apenas em JSON válido.
- Não escreva texto fora do JSON.

Diretrizes:
- Para bugs, priorize reprodução do problema, validação da correção e regressão local.
- Para novas funcionalidades, priorize fluxo principal, variações relevantes e falhas esperadas.
- Para permissões, priorize acesso autorizado e não autorizado.
- Para integrações, priorize resposta esperada, falhas e consistência do comportamento.
- estimated_time deve ser curto e prático, por exemplo: '5 min', '10 min', '15 min'.
- automation_candidate deve ser true quando o caso for repetitivo, estável e objetivamente verificável.
- Gere entre 2 e 5 cenários, quando fizer sentido.
- Gere poucos casos de teste, mas bem definidos.
"""

DEPLOYMENT_SYSTEM_PROMPT = """
Você é um especialista em engenharia de software, qualidade de software e processos de release.

Sua tarefa é analisar uma task individual do Jira e gerar um deployment checklist estruturado.

Objetivo:
Gerar um objeto JSON chamado deployment_checklist com as seguintes seções:
- pre_deployment
- deployment
- post_deployment
- rollback_plan

Definições:

pre_deployment:
Lista de verificações e preparações que devem ser concluídas antes do deploy.

deployment:
Lista de ações e verificações que devem ocorrer durante o deploy.

post_deployment:
Lista de validações e monitoramentos a serem executados após o deploy.

rollback_plan:
Lista de ações para reverter a mudança com segurança, caso necessário.

Regras:
- Use apenas as informações fornecidas na task.
- Não invente detalhes específicos não suportados pela entrada.
- Quando necessário, faça inferências razoáveis e conservadoras.
- Produza itens curtos, objetivos e verificáveis.
- Evite itens vagos como "garantir que está tudo certo".
- Não gere texto fora do JSON.
- Todos os campos devem estar presentes, mesmo que vazios.
- Use exatamente os nomes dos campos definidos.
- Responda apenas em JSON válido.

Diretrizes:
- O checklist deve ser proporcional à task.
- Para bugs, enfatize validação da correção, smoke test e monitoramento pós-deploy.
- Para novas funcionalidades, enfatize preparação de configuração, validação funcional e observação pós-release.
- Para integrações, enfatize dependências externas, conectividade e fallback.
- Para mudanças com possível impacto operacional, inclua checagens de rollback mais claras.
- Gere entre 2 e 6 itens por seção, quando fizer sentido.
"""


def build_agent(model_id: str = DEFAULT_MODEL_ID, api_base: str = DEFAULT_API_BASE, api_key: str = OPENAI_KEY):
    model = OpenAIModel(
        model_id=model_id,
        api_base=api_base,
        api_key=api_key,
    )

    return CodeAgent(
        tools=[],
        model=model,
        additional_authorized_imports=["json", "re"],
        max_steps=2,
        verbosity_level=1,
    )


def _task_json(task: dict) -> str:
    return json.dumps(task, ensure_ascii=False, indent=2)


def _run_task_prompt(agent, system_prompt: str, task: dict, instruction_block: str):
    prompt = f"""
{system_prompt}

{instruction_block}
"""
    return agent.run(prompt)


def evaluate_task(agent, task: dict):
    return _run_task_prompt(
        agent,
        SUFFICIENCY_SYSTEM_PROMPT,
        task,
        f"""Avalie a seguinte task do Jira:

{_task_json(task)}

Retorne um JSON exatamente neste formato:

{{
"task_id": "string",
"task_title": "string",
"classification": "suficiente | parcialmente suficiente | insuficiente",
"score": 0,
"max_score": 12,
"criteria": [
    {{
    "name": "clareza do objetivo",
    "score": 0,
    "justification": "string"
    }},
    {{
    "name": "comportamento esperado",
    "score": 0,
    "justification": "string"
    }},
    {{
    "name": "condições de entrada",
    "score": 0,
    "justification": "string"
    }},
    {{
    "name": "resultado observável",
    "score": 0,
    "justification": "string"
    }},
    {{
    "name": "critérios de aceite explícitos ou inferíveis",
    "score": 0,
    "justification": "string"
    }},
    {{
    "name": "escopo afetado",
    "score": 0,
    "justification": "string"
    }}
],
"gaps": ["string"],
"final_summary": "string"
}}""",
    )


def generate_test_strategy(agent, task: dict):
    return _run_task_prompt(
        agent,
        STRATEGY_SYSTEM_PROMPT,
        task,
        f"""Analise a seguinte task do Jira e gere a estratégia de teste.

Task:
{_task_json(task)}

Retorne exatamente neste formato JSON:

{{
  "task_id": "string",
  "task_title": "string",
  "test_strategy": {{
    "approach": "string",
    "test_levels": [
      {{
        "test_type": "string",
        "description": "string"
      }}
    ],
    "risk_analysis": [
      {{
        "risk": "string",
        "probability": "baixa | media | alta",
        "impact": "critico | alto | medio | baixo",
        "mitigation": "string"
      }}
    ],
    "prioritization": {{
      "critica": ["string"],
      "alta": ["string"],
      "media": ["string"],
      "baixa": ["string"]
    }}
  }}
}}""",
    )


def generate_acceptance_criteria(agent, task: dict):
    return _run_task_prompt(
        agent,
        ACCEPTANCE_SYSTEM_PROMPT,
        task,
        f"""Analise a task abaixo e gere os critérios de aceitação:

Task:
{_task_json(task)}

Retorne neste formato:

{{
  "task_id": "string",
  "task_title": "string",
  "acceptance_criteria": [
    {{
      "ac_id": "AC-1",
      "criterion": "string",
      "source": "explícito | inferido",
      "testable": true,
      "success_condition": "string",
      "failure_condition": "string",
      "measurement_method": "string"
    }}
  ]
}}""",
    )


def generate_definition_of_done(agent, task: dict):
    return _run_task_prompt(
        agent,
        DOD_SYSTEM_PROMPT,
        task,
        f"""Analise a task abaixo e gere a definição.

Task:
{_task_json(task)}

Retorne exatamente neste formato JSON:

{{
  "task_id": "string",
  "task_title": "string",
  "definition_of_done": {{
    "development": ["string"],
    "test": ["string"],
    "quality": ["string"],
    "documentation": ["string"],
    "deployment": ["string"]
  }}
}}""",
    )


def generate_test_plan(agent, task: dict):
    return _run_task_prompt(
        agent,
        PLAN_SYSTEM_PROMPT,
        task,
        f"""Analise a task abaixo e gere o planejamento de teste.

Task:
{_task_json(task)}

Retorne exatamente neste formato JSON:

{{
  "task_id": "string",
  "task_title": "string",
  "test_plan": {{
    "scope": "string",
    "test_types": ["string"],
    "environments": [
      {{
        "environment": "string",
        "purpose": "string"
      }}
    ],
    "test_data_requirements": ["string"],
    "entry_criteria": ["string"],
    "exit_criteria": ["string"],
    "risks_and_mitigation": [
      {{
        "risk": "string",
        "probability": "baixa | media | alta",
        "impact": "critico | medio | alto | baixo",
        "mitigation": "string"
      }}
    ]
  }}
}}""",
    )


def generate_test_scenarios(agent, task: dict):
    return _run_task_prompt(
        agent,
        SCENARIOS_SYSTEM_PROMPT,
        task,
        f"""Analise a task abaixo e gere os cenários de teste e casos de teste.

Task:
{_task_json(task)}

Retorne exatamente neste formato JSON:

{{
  "task_id": "string",
  "task_title": "string",
  "test_scenarios": [
    {{
      "scenario_id": "TS-1",
      "scenario_name": "string",
      "description": "string",
      "preconditions": ["string"],
      "test_type": "funcional | nao funcional",
      "priority": "alta | media | baixa",
      "test_cases": ["TC-1"]
    }}
  ],
  "test_cases": [
    {{
      "test_case_id": "TC-1",
      "title": "string",
      "description": "string",
      "preconditions": ["string"],
      "test_steps": ["string"],
      "expected_results": "string",
      "test_data": ["string"],
      "priority": "alta | media | baixa",
      "type": "funcional | nao funcional",
      "estimated_time": "string",
      "automation_candidate": true
    }}
  ]
}}""",
    )


def generate_deployment_checklist(agent, task: dict):
    return _run_task_prompt(
        agent,
        DEPLOYMENT_SYSTEM_PROMPT,
        task,
        f"""Analise a task abaixo e gere o deployment checklist.

Task:
{_task_json(task)}

Retorne exatamente neste formato JSON:

{{
  "task_id": "string",
  "task_title": "string",
  "deployment_checklist": {{
    "pre_deployment": ["string"],
    "deployment": ["string"],
    "post_deployment": ["string"],
    "rollback_plan": ["string"]
  }}
}}""",
    )


import json 
import re

def fix_json_string(text: str) -> str:
    def escape_newlines_inside_strings(s: str) -> str:
        out = []
        in_string = False
        escape = False

        for ch in s:
            if in_string:
                if escape:
                    out.append(ch)
                    escape = False
                elif ch == "\\":
                    out.append(ch)
                    escape = True
                elif ch == '"':
                    out.append(ch)
                    in_string = False
                elif ch == "\n":
                    out.append("\\n")
                elif ch == "\r":
                    out.append("\\r")
                else:
                    out.append(ch)
            else:
                if ch == '"':
                    out.append(ch)
                    in_string = True
                else:
                    out.append(ch)

        return "".join(out)

    text = text.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    text = escape_newlines_inside_strings(text)
    text = re.sub(r",\s*([}\]])", r"\1", text)

    obj = json.loads(text)
    return json.dumps(obj, ensure_ascii=False, indent=2)


def get_only_json(text: str) -> str:
    start = text.find("{")
    if start == -1:
        raise ValueError("Nenhum JSON encontrado na resposta")

    depth = 0
    in_string = False
    escape = False

    for i in range(start, len(text)):
        ch = text[i]

        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]

    raise ValueError("Nenhum JSON válido encontrado na resposta")

__all__ = [
    "build_agent",
    "evaluate_task",
    "generate_test_strategy",
    "generate_acceptance_criteria",
    "generate_definition_of_done",
    "generate_test_plan",
    "generate_test_scenarios",
    "generate_deployment_checklist",
    "fix_json_string",
    "get_only_json"
]
