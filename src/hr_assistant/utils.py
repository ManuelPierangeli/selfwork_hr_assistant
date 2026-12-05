from config import Config
from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()

api_key = Config.AI_API_KEY or os.getenv("OPENAI_API_KEY", "")

client = OpenAI(base_url=Config.AI_API_URL, api_key=api_key)


class LLMHelper:
    @staticmethod
    def chat(messages):
        return client.chat.completions.create(
            model=Config.LLM_MODEL, messages=messages, stream=True
        )

    @staticmethod
    async def get_db_stats(context):
        response = client.chat.completions.create(
            model = Config.LLM_MODEL,
            messages = [
                {
                    "role" : "user",
                    "content" : f"""
                                Il tuo compito è quello di descrivere in modo testuale, ma sintetico, le statistiche legate al database dei frammenti indicizzati da questo sistema.
                                Dammi una rappresentazione tipo markdown di queste statistiche.
                                Dammi pure la percentuale di frammenti indicizzati rispetto al totale dei file presenti nel database. Ecco le informazioni necessarie per le statistiche da fornire: {context}
                                """,
                }
            ],
        )

        return response.choices[0].message.content


    @staticmethod
    async def get_candidate_name(context):
        response = client.chat.completions.create(
            model=Config.LLM_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": f"""
                                Dato il seguente contesto individua il nome e cognome del candidato e ritorna solo il nome e cognome del candidato. Quello che sto per fornirti e' l'inizio del curriculum vitae del candidato: {context}
                                """,
                }
            ],
        )
        return response.choices[0].message.content

    @staticmethod
    async def get_candidate_file_name(context):
        response = client.chat.completions.create(
            model=Config.LLM_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": f"""
                                Dato il seguente contesto individua il nome del file del candidato e ritorna solo il nome del file. Quello che sto per fornirti e' l'inizio del curriculum vitae del candidato: {context}
                                """,
                }
            ],
        )
        return response.choices[0].message.content
    
    @staticmethod
    def create_prompt(context, question, candidate_file_name):
        return f"""
            Dato il seguente contesto: [[[{context}]]].
            Rispondi alla domanda dell'utente: [[[ {question}]]] .
            Spiega che nel file individuato c'e' il profilo piu' adatto. 
            Devi essere sintentico e dettagliato.
            Assicurati di nominare il Nome dei file: [[[ {candidate_file_name} ]]].
            Assicurati di nominare il file solo alla fine della risposta. 
            Argometa la scelta utilizzando il contenuto del testo individuato nel contesto.
            Alla fine del tuo ragionamento,riporta le informazioni del candidato.
            Se non trovi corrispondeza in nessun cv non inventare.
            """
