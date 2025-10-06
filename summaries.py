import os
import json
from dotenv import load_dotenv
from langchain.chat_models import AzureChatOpenAI
from langchain.schema import HumanMessage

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

# Clase para representar nodos de directorios
class DirectoryNode:
    def __init__(self, name, dir_id):
        self.name = name
        self.id = dir_id
        self.file_summaries = []
        self.subdirs = {}  # Clave: nombre del subdirectorio, valor: instancia de DirectoryNode

# Función para generar resúmenes de una función
def generate_function_summary(code_snippet, model, function_name):
    prompt = f"Resumir la funcionalidad de la siguiente función Python llamada '{function_name}':\n\n{code_snippet}"
    response = model([HumanMessage(content=prompt)])
    return response.content.strip()

# Función para generar resúmenes de un archivo
def generate_file_summary(function_summaries, model, file_name):
    prompt = f"Generar un resumen para el archivo '{file_name}', que contiene las siguientes funciones:\n\n"
    for func_summary in function_summaries:
        prompt += f"Función: {func_summary['name']}\nResumen: {func_summary['summary']}\n\n"
    response = model([HumanMessage(content=prompt)])
    return response.content.strip()

# Función para generar resúmenes de un directorio
def generate_directory_summary(items_summaries, model, directory_name):
    prompt = f"Generar un resumen para el directorio '{directory_name}', que contiene los siguientes elementos:\n\n"
    for item_summary in items_summaries:
        item_type = item_summary['type']
        if item_type == 'file':
            prompt += f"Archivo: {item_summary['name']}\nResumen: {item_summary['summary']}\n\n"
        elif item_type == 'directory':
            prompt += f"Directorio: {item_summary['name']}\nResumen: {item_summary['summary']}\n\n"
    response = model([HumanMessage(content=prompt)])
    return response.content.strip()

def process_functions_in_file(doc, model, relations, node_ids):
    code_content = doc.page_content
    function_blocks = code_content.split('\ndef ')
    function_summaries = []

    # Obtener la ruta del archivo y construir los componentes
    file_path = doc.metadata.get("path", "unknown")
    file_path = os.path.normpath(file_path.strip(os.sep))
    file_components = file_path.split(os.sep)
    full_file_components = ('root',) + tuple(file_components)

    for i, function_block in enumerate(function_blocks):
        if i == 0 and not function_block.startswith('def '):
            continue
        elif i == 0:
            function_block = function_block
        else:
            function_block = 'def ' + function_block

        # Extraer el nombre de la función
        function_name_line = function_block.split('\n')[0]
        function_name = function_name_line.split('(')[0].strip()[4:]

        # Construir una clave única para la función
        function_key = full_file_components + (function_name,)

        function_id = node_ids.get(function_key, None)
        if not function_id:
            print(f"Advertencia: No se encontró el ID para la función '{function_name}' en el archivo '{file_path}'.")
            continue

        # Extraer el código de la función
        function_code = function_block.strip()

        # Generar resumen de la función
        summary = generate_function_summary(function_code, model, function_name)
        if function_name in relations["function_calls"]:
            related_functions = relations["function_calls"][function_name]
            if related_functions:
                summary += f"\nEsta función llama a: {', '.join(related_functions)}"

        # Crear objeto con el ID y guardar el resumen
        function_summary = {
            "id": function_id,
            "type": "function",
            "name": function_name,
            "summary": summary,
            "code": function_code,
            "final_node": True
        }
        function_summaries.append(function_summary)

    return function_summaries

def process_file(doc, model, relations, node_ids):
    doc_content = doc.page_content

    # Obtener la ruta del archivo y construir los componentes
    file_path = doc.metadata.get("path", "unknown")
    file_path = os.path.normpath(file_path.strip(os.sep))
    file_components = file_path.split(os.sep)
    full_file_components = ('root',) + tuple(file_components)

    # Obtener el ID del archivo desde node_ids
    file_id = node_ids.get(full_file_components, None)
    if not file_id:
        print(f"Advertencia: No se encontró el ID para el archivo '{file_path}'.")
        return None, []

    file_type = doc.metadata.get("type", "")

    function_summaries = []
    final_node = False  # Valor predeterminado

    if file_type == "py":
        # Procesar archivos Python
        function_summaries = process_functions_in_file(doc, model, relations, node_ids)
        # Generar resumen del archivo
        file_summary_text = generate_file_summary(function_summaries, model, os.path.basename(file_path))
    else:
        # Para otros tipos de archivos
        prompt = f"Por favor, proporciona un resumen del siguiente contenido del archivo '{file_path}':\n\n{doc_content}"
        response = model([HumanMessage(content=prompt)])
        file_summary_text = response.content.strip()
        final_node = True  # Archivos no Python son nodos finales

    # Crear objeto con el ID y guardar el resumen
    file_data = {
        "id": file_id,
        "type": "file",
        "name": os.path.basename(file_path),
        "summary": file_summary_text,
        "code": doc_content,
        "final_node": final_node
    }

    return file_data, function_summaries

def process_directories_and_files(docs, model, relations, node_ids):
    summaries = []
    
    # Inicializar el nodo raíz del directorio
    root_node = DirectoryNode('root', node_ids.get(('root',)))

    # Para cada documento (archivo)
    for doc in docs:
        # Procesar el archivo
        file_data, function_summaries = process_file(doc, model, relations, node_ids)
        if file_data:
            summaries.append(file_data)

            # Obtener la ruta del archivo y los componentes
            file_path = doc.metadata.get("path", "")
            file_path = os.path.normpath(file_path.strip(os.sep))
            file_components = file_path.split(os.sep)
            
            # Construir el árbol de directorios
            current_node = root_node
            dir_components = file_components[:-1]  # Excluir el nombre del archivo
            for i, component in enumerate(dir_components):
                full_dir_components = ('root',) + tuple(dir_components[:i+1])
                dir_id = node_ids.get(full_dir_components, None)
                if component not in current_node.subdirs:
                    current_node.subdirs[component] = DirectoryNode(component, dir_id)
                current_node = current_node.subdirs[component]
            # Ahora current_node es el nodo del directorio donde se encuentra el archivo
            # Agregar el resumen del archivo al nodo del directorio actual
            current_node.file_summaries.append(file_data)
        else:
            print(f"Advertencia: No se pudo procesar el archivo '{doc.metadata.get('path', 'unknown')}'.")
        if function_summaries:
            summaries.extend(function_summaries)  # Añadir funciones al mismo nivel

    # Función recursiva para recorrer y resumir el árbol de directorios
    def traverse_and_summarize_directory(node):
        # Primero, procesar subdirectorios
        subdir_summaries = []
        for subdir_name, subdir_node in node.subdirs.items():
            subdir_data = traverse_and_summarize_directory(subdir_node)
            if subdir_data:
                subdir_summaries.append(subdir_data)
        
        # Preparar los resúmenes de archivos y subdirectorios
        items_summaries = node.file_summaries + subdir_summaries

        if items_summaries:
            # Generar resumen para este directorio
            directory_summary_text = generate_directory_summary(items_summaries, model, node.name)
            directory_data = {
                "id": node.id,
                "type": "directory",
                "name": node.name,
                "summary": directory_summary_text,
                "final_node": False
            }
            summaries.append(directory_data)
            return directory_data
        else:
            # No hay archivos o subdirectorios con resúmenes
            return None

    # Iniciar la travesía desde el nodo raíz
    traverse_and_summarize_directory(root_node)

    return summaries

def save_summary_to_json(summaries, output_file="summaries.json"):
    if os.path.exists(output_file):
        with open(output_file, 'r', encoding='utf-8') as file:
            try:
                data = json.load(file)
            except (json.JSONDecodeError, ValueError):
                print(f"Advertencia: El archivo {output_file} estaba vacío o malformado. Creando un nuevo archivo.")
                data = []
    else:
        data = []

    try:
        json.dumps(summaries)
    except TypeError:
        print(f"Error: No se puede serializar el resumen.")
        return

    data.extend(summaries)

    with open(output_file, 'w', encoding='utf-8') as file:
        json.dump(data, file, indent=4, ensure_ascii=False)

def process_project_structure(docs, model, relations, node_ids, output_file="summaries.json"):
    # Procesar los archivos y directorios filtrados
    summaries = process_directories_and_files(docs, model, relations, node_ids)

    # Guardar resúmenes en el archivo JSON
    save_summary_to_json(summaries, output_file)

    return summaries