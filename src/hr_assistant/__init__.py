import chainlit as cl
import ollama
import chromadb
import os, uuid
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

documents_dir = "resumes"

documents = []
metadatas = []
ids = []

for filename in os.listdir(documents_dir):
    if filename.endswith(".txt"):
        with open(os.path.join(documents_dir, filename), "r") as file:
            chuncks = file.read().replace("\n", ".").split("### ")

            for chunk in chuncks:
                if not chunk.isspace() and chunk != "":
                    documents.append(chunk)
                    metadatas.append({"source": filename})
                    guid = str(uuid.uuid4())
                    ids.append(guid)

# print(documents, metadatas, ids)

load_dotenv(".env")
openai_key = os.environ["OPENAI_API_KEY"]


openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key=openai_key, model_name="text-embedding-3-small"
)

chroma_client = chromadb.Client()

collection = chroma_client.create_collection(name="CVs", embedding_function=openai_ef)

collection.add(documents=documents, metadatas=metadatas, ids=ids)


# inizio chat
@cl.on_chat_start
def on_chat_start():

    cl.user_session.set(
        "messages",
        [
            {
                "role": "developer",
                "content": """
                        Sei un assistente specializzato nel mondo HR, rispondi in modo professionale. Il tuo ruolo è individuare il candidato ideale rispetto alle richieste dell'utente.
                        """,
            }
        ],
    )


# gestione messaggi - response
@cl.on_message
async def handle_message(message: cl.Message):

    user_question = message.content
    results = collection.query(query_texts=[user_question], n_results=1)

    def leggi_prime_100_righe(file_path):
        with open(file_path, "r") as file:
            righe = []
            for i, riga in enumerate(file):
                if i < 100:
                    righe.append(riga.strip())
                else:
                    break

        return righe

    filename = results["metadatas"][0][0]["source"]
    context_nome_candidato = leggi_prime_100_righe(
        os.path.join(documents_dir, filename)
    )

    nome = ollama.chat(
        model="llama3.2",
        messages=[
            {
                "role": "user",
                "content": f"""
                            Dato il seguente contesto individua e ritorna esclusivamente il nome e cognome del candidato. Quello che sto per fornirti è il curriculum del candidato: {context_nome_candidato}
                            """,
            }
        ],
    )

    nome = nome["message"]["content"]

    context = f"CONTESTO: nome file {results['metadatas'][0][0]['source']}. Paragrafo più significativo: {results['documents'][0][0]}"

    prompt = f"""
            Dato il seguente contesto: [[[{context}]]].
            Rispondi alla domanda dell'utente: [[[{user_question}]]]. 
            Spiega in maniera dettagliata e professionale perchè questo è il profilo più adatto.
            Assicurati di fornire sempre i dati del candidato
            Assicurati di fornire il nome del candidato: [[[{nome}]]].
            Se non trovi corrispondenza in nessun cv non inventare.
            """

    messages = cl.user_session.get("messages", [])
    messages.append({"role": "user", "content": prompt})

    response_message = cl.Message(content="")
    await response_message.send()

    try:
        stream = ollama.chat(model="llama3.2", messages=messages, stream=True)

        for chunk in stream:
            await response_message.stream_token(chunk["message"]["content"])

        messages.append({"role": "assistant", "content": response_message.content})
        await response_message.update()
    except Exception as e:
        error_message = f"An error ooccured: {str(e)}"
        cl.Message(content=error_message)
        print(error_message)

    cl.user_session.set("messages", messages)

    @cl.on_chat_end
    def on_chat_end():
        cl.Message(
            content= """
                    Grazie per aver utilizzato il nostro assistente.
                    Buona giornata!
                    """
        )