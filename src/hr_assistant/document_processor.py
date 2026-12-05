import os
import uuid
import hashlib
from config import Config
from semantic_chunking import SemanticChunking

class DocumentProcessor:
    @staticmethod
    def process_documents(db):

        #Curr files in dir
        current_file = {
            f: DocumentProcessor.get_document_metadata(
                os.path.join(Config.DOCUMENTS_DIR, f)
            )
            for f in os.listdir(Config.DOCUMENTS_DIR) if f.endswith(".txt")
        }
        print(f"Current file in directory:", current_file)

        #files in db
        existing_files = db.get_tracked_files()
        print("Existing files in db: ", existing_files)

        #files crud
        files_to_add = set(current_file.keys()) - set(existing_files.keys())
        print("Files to add:", files_to_add)

        files_to_remove = set(existing_files.keys()) - set(current_file.keys())
        print("Files to remove:", files_to_remove)

        files_to_update = {
            f
            for f in set(current_file.keys()) & set(existing_files.keys())
            if current_file[f]["hash"] != existing_files[f]["hash"]
        }

        print("File to update:", files_to_update)

        for action, files in [("add", files_to_add), ("update", files_to_update)]:
            for filename in files:
                file_path = os.path.join(Config.DOCUMENTS_DIR, filename)

                documents, metadatas, ids = DocumentProcessor.process_single_document(
                    file_path
                )

                if action == "update":
                    db.remove_document_by_source(filename)

                if documents:
                    db.add_documents(documents, metadatas, ids)

        for filename in files_to_remove:
            db.remove_document_by_source(filename)

        return len(files_to_add), len(files_to_update), len(files_to_remove)


    @staticmethod
    def read_first_lines(file_path, n_lines=100):
        with open(file_path, "r") as file:
            return [line.strip() for line , _ in zip(file, range(n_lines))]

    @staticmethod
    def get_document_metadata(file_path):
        return {
            "hash": DocumentProcessor.get_file_hash(file_path),
            "last_modified" : os.path.getmtime(file_path),
            "source" : os.path.basename(file_path),
        }

    @staticmethod
    def get_file_hash(file_path):
        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()

    @staticmethod
    def process_single_document(file_path):
        documents = []
        metadatas = []
        ids = []

        sc = SemanticChunking

        with open(file_path) as file:
            txt = file.read()
            sc = SemanticChunking()
            chunks = sc.chunk_text(txt)
            file_metadata = DocumentProcessor.get_document_metadata(file_path)

            for chunk in chunks:
                if not chunk.isspace() and chunk != "":
                    documents.append(chunk)
                    metadatas.append(file_metadata)
                    ids.append(str(uuid.uuid4()))

        return documents, metadatas, ids