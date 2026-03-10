# ============================================================
#  UniAgent · Ecossistema Agêntico de Sucesso Acadêmico
#  Desenvolvido por: Daniel da Silva Cruz
#  Matrícula: 2024200140
#  Instituição: UniCarioca
# ============================================================


import os
from dotenv import load_dotenv
load_dotenv() 

from flask import Flask, render_template, request, jsonify
from crewai import Agent, Task, Crew, Process, LLM

app = Flask(__name__)


llm = LLM(
    model="groq/llama-3.3-70b-versatile",
    temperature=0.7
)

# --- Agentes ---
agente_gestao = Agent(
    role='Agente de Gestão Acadêmica',
    goal='Monitorar o progresso do aluno e gerenciar prazos.',
    backstory='Especialista em organização acadêmica da UniCarioca.',
    verbose=False,
    llm=llm
)

agente_aprendizado = Agent(
    role='Agente de Suporte ao Aprendizado',
    goal='Fornecer recursos educacionais e tirar dúvidas.',
    backstory='Pedagogo virtual focado em metodologias ativas.',
    verbose=False,
    llm=llm
)

agente_bem_estar = Agent(
    role='Agente de Bem-Estar',
    goal='Monitorar o engajamento e motivação do aluno.',
    backstory='Conselheiro focado na saúde mental do estudante.',
    verbose=False,
    llm=llm
)

def detectar_agente(mensagem: str):
    """Detecta qual agente é mais adequado para a mensagem."""
    mensagem_lower = mensagem.lower()

    palavras_gestao = ["prazo", "entrega", "prova", "trabalho", "data", "horário", "cronograma", "calendário", "matrícula", "disciplina"]
    palavras_bem_estar = ["estresse", "ansiedade", "cansado", "motivação", "difícil", "desanimado", "ajuda", "triste", "pressão", "nervoso"]
    palavras_aprendizado = ["dúvida", "explicar", "entender", "matéria", "conteúdo", "exercício", "recurso", "estudo", "aprender", "conceito"]

    score_gestao = sum(1 for p in palavras_gestao if p in mensagem_lower)
    score_bem_estar = sum(1 for p in palavras_bem_estar if p in mensagem_lower)
    score_aprendizado = sum(1 for p in palavras_aprendizado if p in mensagem_lower)

    if score_gestao >= score_bem_estar and score_gestao >= score_aprendizado:
        return agente_gestao, "Gestão Acadêmica"
    elif score_bem_estar >= score_aprendizado:
        return agente_bem_estar, "Bem-Estar"
    else:
        return agente_aprendizado, "Suporte ao Aprendizado"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    dados = request.json
    nome = dados.get("nome", "Aluno").strip() or "Aluno"
    mensagem = dados.get("mensagem", "").strip()

    if not mensagem:
        return jsonify({"erro": "Mensagem vazia."}), 400

    agente, tipo_agente = detectar_agente(mensagem)

    tarefa = Task(
        description=f"""Você é um assistente acadêmico da UniCarioca. 
        Responda SEMPRE em português brasileiro, de forma empática e útil.
        Aluno: {nome}
        Mensagem: {mensagem}""",
        expected_output="Resposta útil, empática e em português brasileiro.",
        agent=agente
    )

    crew = Crew(
        agents=[agente],
        tasks=[tarefa],
        process=Process.sequential,
        verbose=False
    )

    resultado = crew.kickoff()

    return jsonify({
        "resposta": str(resultado),
        "agente": tipo_agente
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)