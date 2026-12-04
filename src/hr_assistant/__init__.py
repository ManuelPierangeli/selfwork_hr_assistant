import chainlit as cl
from document_processor import DocumentProcessor
from database import Database
import chromadb
import os, uuid
from chromadb.utils import embedding_functions
from config import Config
from utils import LLMHelper

db = Database()

# Process documents and sync with the database
added, updated, removed = DocumentProcessor.process_documents(db)
print(f"Document sync complete: {added} added, {updated} updated, {removed} removed")

@cl.action_callback("db_stats")
async def on_action(action: cl.Action):
    db_info = db.get_stats()
    response = await LLMHelper.get_db_stats(db_info)
    await cl.Message(response).send()

@cl.action_callback("db_reindex")
async def on_action(action: cl.Action):
    added, updated, removed = DocumentProcessor.process_documents(db)
    message = f"DB reindicizzato con successo. Document sync complete: {added} added, {updated} updated, {removed} removed"

    await cl.Message(message).send()

# @cl.action_callback("say_hello")
# async def on_action(action: cl.Action):
#     action = action.payload["value"]
#     await cl.Message(f"Hello {action}").send()


# inizio chat
@cl.on_chat_start
async def start():

    actions = [
        cl.Action(
            name = "db_stats",
            icon = "mouse-pointer-click",
            payload={"value":"db_stats"},
            label="Statistiche Database"
        ),
        cl.Action(
            name="db_reindex",
            icon="mouse-pointer-click",
            payload={"value": "db_reindex"},
            label="Reindex Database",
        )

    ]

    await cl.Message(content="Informazioni del sistema:", actions=actions).send()
    
    cl.user_session.set(
        "messages",
        [
            {
                "role": "developer",
                "content": """
                        Sei un assistente specializzato nel mondo HR, rispondi in modo professionale e sintetico.
                        Il tuo ruolo è individuare il candidato ideale rispetto alle richieste dell'utente. Non inventare
                        """,
            }
        ],
    )


# gestione messaggi - response
@cl.on_message
async def handle_message(message: cl.Message):

    user_question = message.content
    results = db.query(user_question)

    filename = results["metadatas"][0][0]["source"]
    context_lines = DocumentProcessor.read_first_lines(
        os.path.join(Config.DOCUMENTS_DIR, filename), 10
    )

    context = f"CONTESTO: nome file {results['metadatas'][0][0]['source']}. Paragrafo più significativo: {results['documents'][0][0]}"

    candidate_name = await LLMHelper.get_candidate_name(context_lines)
    candidate_file_name = await LLMHelper.get_candidate_file_name(context_lines)

    prompt = LLMHelper.create_prompt(context,user_question,candidate_name,candidate_file_name)

    messages = cl.user_session.get("messages", [])
    messages.append({"role": "user", "content": prompt})

    response_message = cl.Message(content="")
    await response_message.send()

    try:
        stream = LLMHelper.chat(messages)

        for chunk in stream:
            await response_message.stream_token(str(chunk.choices[0].delta.content))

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