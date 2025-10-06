import os
import re
import uuid
import json
from collections import defaultdict
from langchain.text_splitter import RecursiveCharacterTextSplitter
import networkx as nx
import matplotlib.pyplot as plt

# Función para dividir los archivos Python en fragmentos
def analyze_python_files(docs):
    python_splitter = RecursiveCharacterTextSplitter.from_language(
        language="python", chunk_size=200, chunk_overlap=0
    )
    structured_docs = []

    for doc in docs:
        if doc.metadata["type"] == "py":  # Solo procesar archivos Python
            # Crear los documentos fragmentados a partir del contenido del archivo
            split_docs = python_splitter.create_documents([doc.page_content])
            # Agregar los metadatos originales a los documentos fragmentados
            for split_doc in split_docs:
                split_doc.metadata = doc.metadata
            structured_docs.extend(split_docs)

    return structured_docs

# Función para analizar relaciones de llamadas entre funciones, clases e imports
def analyze_code_relations(structured_docs):
    relations = {
        "function_calls": defaultdict(list),
        "class_methods": defaultdict(list),
        "imports": defaultdict(list),
        "function_files": {},
        "class_files": {},
        "method_files": {}
    }

    # Expresiones regulares para encontrar definiciones y llamadas a funciones, clases, e imports
    function_call_pattern = re.compile(r"(\w+)\s*\(")
    class_pattern = re.compile(r'class (\w+)')
    method_pattern = re.compile(r'def (\w+)')
    import_pattern = re.compile(r'(?:from (\S+) )?import (\S+)')

    for doc in structured_docs:
        file_path = doc.metadata.get("path", None)

        # Extraer funciones definidas en el fragmento
        defined_functions = method_pattern.findall(doc.page_content)
        # Extraer clases definidas en el fragmento
        defined_classes = class_pattern.findall(doc.page_content)
        # Buscar todas las llamadas a funciones
        called_functions = function_call_pattern.findall(doc.page_content)
        # Buscar imports en el fragmento
        imports = import_pattern.findall(doc.page_content)

        # Asociar funciones definidas con funciones llamadas
        for defined_function in defined_functions:
            relations["function_calls"][defined_function].extend(called_functions)
            relations["function_files"][defined_function] = file_path

        # Asociar clases definidas con sus métodos
        for defined_class in defined_classes:
            class_methods = method_pattern.findall(doc.page_content)
            relations["class_methods"][defined_class].extend(class_methods)
            relations["class_files"][defined_class] = file_path

        # Guardar los imports
        for imp in imports:
            if imp[0]:  # Import con 'from'
                relations["imports"][imp[0]].append(imp[1])
            else:  # Import sin 'from'
                relations["imports"]["global"].append(imp[1])

    return relations

# Función para crear un grafo basado en las relaciones de funciones, clases e imports
def create_graph(docs):
    G = nx.DiGraph()
    node_ids = {}

    # Crear nodo para el directorio raíz
    root_dir_components = ('root',)
    root_dir_id = str(uuid.uuid4())
    node_ids[root_dir_components] = root_dir_id
    G.add_node(root_dir_id, label='root', type="directory", id=root_dir_id)

    # Asignar IDs a archivos y directorios
    for doc in docs:
        file_path = doc.metadata.get("path", None)
        if file_path:
            # Normalizar la ruta del archivo y dividirla en componentes
            file_path = os.path.normpath(file_path.strip(os.sep))
            file_components = file_path.split(os.sep)
            # El nombre del archivo es el último componente
            file_name = file_components[-1]
            # Los componentes del directorio son los anteriores al último
            dir_components = file_components[:-1]
            # Componentes de ruta completos para el archivo (incluyendo 'root')
            full_file_components = ('root',) + tuple(file_components)
            # Asignar ID al archivo si no existe
            if full_file_components not in node_ids:
                file_id = str(uuid.uuid4())
                node_ids[full_file_components] = file_id
                G.add_node(file_id, label=file_name, type="file", file_type=doc.metadata.get("type", ""), id=file_id)
            else:
                file_id = node_ids[full_file_components]

            # Construir la estructura de directorios
            parent_dir_components = ('root',)
            parent_dir_id = root_dir_id
            for component in dir_components:
                current_dir_components = parent_dir_components + (component,)
                # Asignar ID al directorio actual si no existe
                if current_dir_components not in node_ids:
                    current_dir_id = str(uuid.uuid4())
                    node_ids[current_dir_components] = current_dir_id
                    G.add_node(current_dir_id, label=component, type="directory", id=current_dir_id)
                else:
                    current_dir_id = node_ids[current_dir_components]
                # Crear relación entre el directorio padre y el directorio actual
                if not G.has_edge(parent_dir_id, current_dir_id):
                    G.add_edge(parent_dir_id, current_dir_id, label="contains")
                # Actualizar el directorio padre para la siguiente iteración
                parent_dir_components = current_dir_components
                parent_dir_id = current_dir_id
            dir_id = parent_dir_id  # El último directorio en la ruta
            # Relación entre el directorio y el archivo
            if not G.has_edge(dir_id, file_id):
                G.add_edge(dir_id, file_id, label="contains")
        else:
            print(f"Advertencia: El documento no tiene 'path' en los metadatos.")

    return G, node_ids

def update_graph_with_relations(G, relations, node_ids):
    # Añadir nodos y aristas para funciones y sus llamadas
    for function, calls in relations["function_calls"].items():
        # Obtener el file_path de la función
        file_path = relations["function_files"].get(function, None)
        if file_path:
            # Normalizar la ruta y construir los componentes
            file_path = os.path.normpath(file_path.strip(os.sep))
            file_components = file_path.split(os.sep)
            full_file_components = ('root',) + tuple(file_components)
            # Construir una clave única para la función
            function_key = full_file_components + (function,)
            # Asignar ID a la función
            if function_key not in node_ids:
                function_id = str(uuid.uuid4())
                node_ids[function_key] = function_id
                G.add_node(function_id, label=function, type="function", id=function_id)
            else:
                function_id = node_ids[function_key]

            # Relacionar función con su archivo
            file_id = node_ids.get(full_file_components)
            if file_id:
                G.add_edge(file_id, function_id, label="contains")
            else:
                print(f"No se encontró el ID del archivo para la función '{function}' en '{file_path}'.")

            # Procesar llamadas a otras funciones
            for called_function in calls:
                # Suponiendo que las funciones llamadas pueden estar en el mismo archivo
                called_function_key = full_file_components + (called_function,)
                if called_function_key not in node_ids:
                    called_function_id = str(uuid.uuid4())
                    node_ids[called_function_key] = called_function_id
                    G.add_node(called_function_id, label=called_function, type="function", id=called_function_id)
                else:
                    called_function_id = node_ids[called_function_key]
                if function_id != called_function_id:
                    G.add_edge(function_id, called_function_id, label="calls")
        else:
            print(f"No se encontró el archivo que contiene la función '{function}'.")

    # Añadir nodos y aristas para clases y sus métodos
    for class_name, methods in relations["class_methods"].items():
        # Obtener el file_path de la clase
        file_path = relations["class_files"].get(class_name, None)
        if file_path:
            # Normalizar la ruta y construir los componentes
            file_path = os.path.normpath(file_path.strip(os.sep))
            file_components = file_path.split(os.sep)
            full_file_components = ('root',) + tuple(file_components)
            # Construir una clave única para la clase
            class_key = full_file_components + (class_name,)
            # Asignar ID a la clase
            if class_key not in node_ids:
                class_id = str(uuid.uuid4())
                node_ids[class_key] = class_id
                G.add_node(class_id, label=class_name, type="class", id=class_id)
            else:
                class_id = node_ids[class_key]

            # Relacionar clase con su archivo
            file_id = node_ids.get(full_file_components)
            if file_id:
                G.add_edge(file_id, class_id, label="contains")
            else:
                print(f"No se encontró el ID del archivo para la clase '{class_name}' en '{file_path}'.")

            # Procesar métodos de la clase
            for method in methods:
                method_key = class_key + (method,)
                if method_key not in node_ids:
                    method_id = str(uuid.uuid4())
                    node_ids[method_key] = method_id
                    G.add_node(method_id, label=method, type="method", id=method_id)
                else:
                    method_id = node_ids[method_key]
                if class_id != method_id:
                    G.add_edge(class_id, method_id, label="contains")
        else:
            print(f"No se encontró el archivo que contiene la clase '{class_name}'.")

    # Añadir nodos y aristas para los imports
    for module, imports_list in relations["imports"].items():
        # Para simplificar, consideramos los módulos como nombres simples
        module_key = ('module', module)
        if module_key not in node_ids:
            module_id = str(uuid.uuid4())
            node_ids[module_key] = module_id
            G.add_node(module_id, label=module, type="module", id=module_id)
        else:
            module_id = node_ids[module_key]

        for imp in imports_list:
            import_key = ('import', imp)
            if import_key not in node_ids:
                imp_id = str(uuid.uuid4())
                node_ids[import_key] = imp_id
                G.add_node(imp_id, label=imp, type="import", id=imp_id)
            else:
                imp_id = node_ids[import_key]
            if module_id != imp_id:
                G.add_edge(module_id, imp_id, label="imports")

# Función para visualizar el grafo
def visualize_graph(G):
    plt.figure(figsize=(12, 12))
    pos = nx.spring_layout(G, k=0.5)

    # Nodos de diferentes colores según el tipo
    node_colors = []
    for node, attr in G.nodes(data=True):
        if attr['type'] == 'function':
            node_colors.append('skyblue')
        elif attr['type'] == 'class':
            node_colors.append('lightgreen')
        elif attr['type'] == 'method':
            node_colors.append('lightcoral')
        elif attr['type'] == 'file':
            node_colors.append('orange')
        elif attr['type'] == 'directory':
            node_colors.append('pink')
        elif attr['type'] == 'module':
            node_colors.append('violet')
        elif attr['type'] == 'import':
            node_colors.append('lightyellow')
        else:
            node_colors.append('gray')

    nx.draw(G, pos, with_labels=True, node_color=node_colors, node_size=1000,
            edge_color='gray', font_size=8, font_weight='bold', arrows=True)
    edge_labels = nx.get_edge_attributes(G, 'label')
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=8)
    plt.title("Relaciones de código: Funciones, Clases, Archivos y Directorios")
    plt.show()

# Función para guardar las relaciones extraídas en un archivo de texto
def save_relations_to_file(relations, output_file="project_relations.txt"):
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("Relaciones de llamadas entre funciones:\n")
        for function, calls in relations["function_calls"].items():
            calls_str = ', '.join(calls) if calls else 'Ninguna'
            f.write(f"  - Función '{function}' llama a: {calls_str}\n")

        f.write("\nMétodos definidos en las clases:\n")
        for cls, methods in relations["class_methods"].items():
            methods_str = ', '.join(methods) if methods else 'Ninguno'
            f.write(f"  - Clase '{cls}' tiene métodos: {methods_str}\n")

        f.write("\nImports encontrados:\n")
        for module, imports in relations["imports"].items():
            imports_str = ', '.join(imports) if imports else 'Ninguno'
            f.write(f"  - Módulo '{module}' importa: {imports_str}\n")

    print(f"Relaciones guardadas en '{output_file}'")

def save_graph_relations_to_json(G, output_file="graph_relations.json"):
    relations = []

    for source_id, target_id, data in G.edges(data=True):
        relation = {
            "source_id": source_id,
            "target_id": target_id,
            "label": data.get("label", "")
        }
        relations.append(relation)

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(relations, f, indent=4)

    print(f"Relaciones del grafo guardadas en '{output_file}'")

# Función principal para procesar un proyecto y guardar las relaciones
def process_project_with_analysis(files, output_file="project_relations.txt"):
    # Crear el grafo inicial con los archivos y directorios filtrados
    G, node_ids = create_graph(files)

    # Filtrar los archivos Python para el análisis de código
    py_files = [doc for doc in files if doc.metadata.get("type") == "py"]
    structured_docs = analyze_python_files(py_files)

    # Analizar las relaciones de código en los archivos Python
    relations = analyze_code_relations(structured_docs)

    # Actualizar el grafo con las relaciones de código
    update_graph_with_relations(G, relations, node_ids)

    # Guardar las relaciones en un archivo de texto
    save_relations_to_file(relations, output_file)

    # Guardar el grafo en formato GML y JSON
    nx.write_gml(G, "project_relations.gml")
    save_graph_relations_to_json(G, output_file="graph_relations.json")

    # Visualizar el grafo (opcional)
    visualize_graph(G)

    return relations, G, node_ids

def get_children(node_id, G):
    """
    Dado un node_id, devuelve una lista de IDs de los nodos hijos (nodos hacia los que tiene aristas).
    """
    if node_id in G:
        return list(G.successors(node_id))
    else:
        print(f"El nodo con ID {node_id} no existe en el grafo.")
        return []

# Función para obtener los nodos padres de un nodo dado
def get_parents(node_id, G):
    """
    Dado un node_id, devuelve una lista de IDs de los nodos padres (nodos que tienen aristas hacia él).
    """
    if node_id in G:
        return list(G.predecessors(node_id))
    else:
        print(f"El nodo con ID {node_id} no existe en el grafo.")
        return []