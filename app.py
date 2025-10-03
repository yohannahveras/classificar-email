from flask import Flask, render_template, request
from transformers import pipeline

app = Flask(__name__)

classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

@app.route("/", methods=["GET", "POST"])
def index():
    categoria = None
    resposta = None
    email_texto = ""

    if request.method == "POST":
        email_texto = request.form["email"]

        labels = ["Produtivo", "Improdutivo"]
        resultado = classifier(email_texto, candidate_labels=labels)

        categoria = resultado["labels"][0]
        score = resultado["scores"][0]

        if categoria == "Produtivo":
            resposta = "Olá! Agradecemos seu contato. Vamos analisar sua solicitação e responder o mais breve possível."
        else:
            resposta = "Olá! Agradecemos sua mensagem. Ficamos à disposição caso precise de algo."

    return render_template("index.html", categoria=categoria, resposta=resposta, email=email_texto)

if __name__ == "__main__":
    app.run(debug=True, port=5000)

