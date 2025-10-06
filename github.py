import os
import requests
import chardet
from dotenv import load_dotenv
from langchain_core.documents import Document

load_dotenv()

github_token = os.getenv("GITHUB_TOKEN")

# Función para cargar la lista negra de extensiones, directorios y archivos
def load_blacklist(file_path="blacklist.txt"):
    blacklist_extensions = []
    excluded_dirs = []
    excluded_files = []
    try:
        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue 
                if line.startswith('ext:'):
                    ext = line[4:]
                    if not ext.startswith('.'):
                        ext = '.' + ext
                    blacklist_extensions.append(ext.lower())
                elif line.startswith('dir:'):
                    dir_name = line[4:]
                    excluded_dirs.append(dir_name)
                elif line.startswith('file:'):
                    file_name = line[5:] 
                    excluded_files.append(file_name)
                else:
                    print(f"Línea no reconocida en blacklist: {line}")
            return blacklist_extensions, excluded_dirs, excluded_files
    except FileNotFoundError:
        print(f"No se encontró el archivo de blacklist en {file_path}. Usando una lista negra vacía.")
        return [], [], []

# Cargar la lista negra
BLACKLIST_EXTENSIONS, EXCLUDED_DIRS, EXCLUDED_FILES = load_blacklist()

# Función para determinar si un archivo es legible
def is_readable(file_path, file_size, file_content):
    try:
        MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
        if file_size > MAX_FILE_SIZE:
            print(f"Archivo demasiado grande ignorado: {file_path}")
            return False
        rawdata = file_content.encode('utf-8')[:1024]
        result = chardet.detect(rawdata)
        encoding = result['encoding']
        if encoding:
            return True
        else:
            return False
    except Exception as e:
        print(f"Error al leer el archivo {file_path}: {e}")
        return False

# Función que recupera datos del repositorio desde GitHub
def fetch_github(owner, repo, endpoint="contents", path=""):
    url = f"https://api.github.com/repos/{owner}/{repo}/{endpoint}/{path}"
    headers = {"Authorization": f"Bearer {github_token}"}
    response = requests.get(url, headers=headers)

    if response.status_code == 200:
        data = response.json()
    else:
        print("Failed with status code:", response.status_code)
        return []

    return data

# Función para listar todos los archivos del repositorio
def fetch_github_files(owner, repo, path=""):
    contents = fetch_github(owner, repo, "contents", path)
    files = []

    # Recorremos el contenido de la carpeta
    for content in contents:
        if content["type"] == "dir":
            dir_name = content["name"]
            if dir_name in EXCLUDED_DIRS:
                print(f"Directorio excluido por blacklist: {content['path']}")
                continue
            else:
                # Si es un directorio, hacemos una llamada recursiva para obtener sus archivos.
                files += fetch_github_files(owner, repo, content["path"])
        elif content["type"] == "file":
            file_name = content["name"]
            file_extension = os.path.splitext(file_name)[1].lower()
            # Comprobar si el archivo está en la lista negra por nombre
            if file_name in EXCLUDED_FILES:
                print(f"Archivo excluido por blacklist (nombre de archivo): {content['path']}")
                continue
            # Comprobar si la extensión está en la lista negra
            if file_extension in BLACKLIST_EXTENSIONS:
                print(f"Archivo excluido por blacklist (extensión): {content['path']}")
                continue
            files.append(content)
        else:
            print(f"Tipo desconocido en el contenido: {content['path']}")
            continue

    return files

# Función para cargar los archivos como documentos para el procesamiento en el sistema
def load_files(files):
    docs = []
    for file in files:
        file_url = file["download_url"]
        file_name = file["name"]
        file_extension = os.path.splitext(file_name)[1].lower()

        # Comprobar si el archivo está en la lista negra por nombre
        if file_name in EXCLUDED_FILES:
            print(f"Archivo excluido por blacklist (nombre de archivo): {file['path']}")
            continue

        # Comprobar si la extensión está en la lista negra
        if file_extension in BLACKLIST_EXTENSIONS:
            print(f"Archivo excluido por blacklist (extensión): {file['path']}")
            continue

        try:
            response = requests.get(file_url)
            response.raise_for_status()
            file_content = response.text

            metadata = {
                "path": file["path"],
                "size": len(file_content.encode('utf-8')),
                "type": file_extension.lstrip('.').lower()
            }

            # Verificar si el archivo es legible
            if is_readable(file["path"], metadata["size"], file_content):
                doc = Document(page_content=file_content, metadata=metadata)
                docs.append(doc)
            else:
                print(f"Archivo no legible ignorado: {file['path']}")
        except Exception as e:
            print(f"Error al procesar el archivo {file['path']}: {e}")

    return docs