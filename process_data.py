import os
from dotenv import load_dotenv
from github import fetch_github_files, load_files
from relations import process_project_with_analysis
from summaries import process_project_structure
from langchain_openai import AzureChatOpenAI

load_dotenv()

model = AzureChatOpenAI(
    deployment_name='gpt-4o-mini',
    model_name='gpt-4o-mini',
    azure_endpoint='https://vassopenaiswedencentral.openai.azure.com/',
    openai_api_version='2023-05-15',
    openai_api_key='4cafbe3155b046089ea1b4868066b1b6',
    openai_api_type='azure',
    temperature=0
)

# Extraer los archivos del repositorio de GitHub
#owner = "dscobol"
#repo = "Cobol-Projects"
owner = "writ3it"
repo = "cobol-examples"
#owner = "techwithtim"
#repo = "Flask-Web-App-Tutorial"

files = fetch_github_files(owner, repo)

docs = load_files(files)

# Actualizar los metadatos para incluir el tipo de archivo
for doc in docs:
    file_path = doc.metadata.get("path", "")
    file_extension = os.path.splitext(file_path)[1][1:]  # Obtener la extensión sin '.'
    doc.metadata["type"] = file_extension

# Obtener las relaciones del proyecto, construir un grafo y guardarlo
relations, G, node_ids = process_project_with_analysis(docs, output_file="project_relations.txt")

# Procesar el proyecto para generar resúmenes, pasando los documentos y las relaciones
process_project_structure(docs, model, relations, node_ids, output_file="summaries.json")