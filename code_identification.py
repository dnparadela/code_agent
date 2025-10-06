import json
import os
import networkx as nx
from enum import Enum
from typing import Optional, TypedDict, List, Tuple

from langchain_openai import AzureChatOpenAI
from langchain_core.pydantic_v1 import BaseModel, Field
from langchain.agents import tool
from langchain_core.utils.function_calling import convert_to_openai_function
from langgraph.graph import StateGraph, END
from langchain_core.runnables.config import RunnableConfig
from langchain.prompts import ChatPromptTemplate

class AgentState(TypedDict):
    user_query: str
    current_node_ids: List[str]
    incorrect_nodes: List[str]
    parent_nodes: List[List[str]]
    visited_nodes: set
    found_node: Optional[dict]
    response: Optional[str]
    action_result: Optional[dict]
    child_node_ids: List[str]
    next: str

class ActionEnum(str, Enum):
    FOUND = 'found'
    PROCEED = 'proceed'
    NOT_FOUND = 'not_found'

class DecisionSchema(BaseModel):
    action: ActionEnum = Field(..., description="The action to take: 'found' if the code is found in a final node, 'proceed' to go deeper into a child node, or 'not_found' if the code is not in any child node.")
    node_id: Optional[str] = Field(None, description="The ID of the node to proceed into if action is 'proceed' or 'found'.")

model = AzureChatOpenAI(
    deployment_name='gpt-4o-mini',
    model_name='gpt-4o-mini',
    azure_endpoint='https://vassopenaiswedencentral.openai.azure.com/',
    openai_api_version='2023-05-15',
    openai_api_key='4cafbe3155b046089ea1b4868066b1b6',
    openai_api_type='azure',
    temperature=0
)

with open('graph_relations.json', 'r', encoding='utf-8') as f:
    graph_relations = json.load(f)

with open('summaries.json', 'r', encoding='utf-8') as f:
    summaries = json.load(f)

def build_graph(graph_relations):
    G = nx.DiGraph()
    for relation in graph_relations:
        source_id = relation['source_id']
        target_id = relation['target_id']
        label = relation.get('label', '')
        G.add_edge(source_id, target_id, label=label)
    return G

G = build_graph(graph_relations)

# Crear un diccionario de nodos a partir de summaries.json
node_attributes = {}
for summary in summaries:
    node_id = summary['id']
    node_attributes[node_id] = summary

@tool(args_schema=DecisionSchema)
def decide_action(action: ActionEnum, node_id: Optional[str] = None) -> dict:
    """Decide the next action in the search process."""
    return {'action': action, 'node_id': node_id}

# Convertir la función decide_action para usarla con OpenAI
openai_decide_action = convert_to_openai_function(decide_action)

model_search = model.bind_functions(functions=[openai_decide_action], function_call="auto")

prompt_search = ChatPromptTemplate.from_messages([
    ("system", """You are an assistant expert in code analysis and software project navigation.
                    Your task is to help find specific code locations within a project, based on the user's queries and the summaries of different parts of the project.

                    When responding, you must carefully analyze the user's query and compare its content with the provided summaries of the child nodes.
                    Your goal is to determine which child node is most likely to contain the code the user is searching for.

                    Use the 'decide_action' function to communicate your decision:
                    - If you find that the code being searched for is in one of the child nodes, and that node is a final node (e.g., a file or function), respond by calling 'decide_action' with the action 'found' and provide the 'node_id' of that node.
                    - If you believe that one of the child nodes is likely to contain the code, but further exploration is needed (e.g., the node is a directory), respond by calling 'decide_action' with action 'proceed' and specify the 'node_id' of the child node to proceed into.
                    - If you determine that none of the child nodes contain the code, respond by calling 'decide_action' with the action 'not_found'.

                    **Specific Instructions**:
                    1. Carefully read the user's query to understand exactly what code they are searching for.
                    2. Review the summaries of the child nodes and look for relevant matches with the query.
                    3. Consider function names, file names, descriptions, and any details that might indicate a match.
                    4. Only use the action 'found' when you are certain that the code is located in a final node (file or function).
                    5. If you identify a child node (that is not a final node) where the searched code might be located, use 'decide_action' with action 'proceed' and specify the 'node_id'.
                    6. If you conclude that none of the child nodes contain the code, use 'decide_action' with action 'not_found'.
                    7. Do not provide additional information or perform actions other than those specified.

                    Next, you will receive the user's query and the summaries of the child nodes for your analysis."""),
    ("human",  """The user is searching for code that matches the following query: "{user_query}"
                    Here are the summaries of the child nodes: "{summaries_text}"
                    Remember to follow the instructions and use the 'decide_action' function to obtain the result.""")])

def run_chain_search(prompt_variables):
    prompt = prompt_search.format_prompt(**prompt_variables)
    messages = prompt.to_messages()
    response = model_search.invoke(messages)
    function_call = response.additional_kwargs.get('function_call')
    if function_call:
        function_name = function_call['name']
        arguments_str = function_call['arguments']
        # Parsear los argumentos como JSON
        try:
            arguments = json.loads(arguments_str)
            return arguments  # Debería contener 'action' y opcionalmente 'node_id'
        except json.JSONDecodeError:
            print("Error parsing function call arguments.")
            raise ValueError('Error parsing function call arguments.')
    else:
        # El asistente no hizo una llamada a función
        print("El nodo no devolvió una llamada a función.")
        raise ValueError('El nodo no devolvió una llamada a función.')

def search_node(state: dict) -> dict:
    user_input = state['user_query']
    current_node_ids = state.get('current_node_ids') or []
    incorrect_nodes = state.get('incorrect_nodes') or []
    parent_nodes = state.get('parent_nodes') or []
    visited_nodes = state.get('visited_nodes') or set()

    # Si current_node_ids está vacío, iniciamos desde el nodo raíz
    if not current_node_ids:
        # Encontrar el ID del nodo raíz
        root_node_id = None
        for node_id, attrs in node_attributes.items():
            if attrs.get('type') == 'directory' and attrs.get('name') == 'root':
                root_node_id = node_id
                break
        if not root_node_id:
            print("No se encontró el nodo raíz.")
            state.update({'next': 'final'})
            return state
        current_node_ids = [root_node_id]
        state.update({
            'current_node_ids': current_node_ids,
            'parent_nodes': [],
            'visited_nodes': visited_nodes
        })

    # Obtener los hijos de los nodos actuales
    child_node_ids = []
    for node_id in current_node_ids:
        if node_id in incorrect_nodes:
            continue
        if node_id in visited_nodes:
            continue
        visited_nodes.add(node_id)
        children = list(G.successors(node_id))
        child_node_ids.extend(children)

    # Excluir nodos incorrectos y ya visitados
    child_node_ids = [nid for nid in child_node_ids if nid not in incorrect_nodes and nid not in visited_nodes]

    if not child_node_ids:
        # Si no hay más nodos para explorar, retroceder al nivel anterior
        if not parent_nodes:
            state.update({'next': 'final'})
            return state
        else:
            current_node_ids = parent_nodes.pop()
            state.update({
                'current_node_ids': current_node_ids,
                'parent_nodes': parent_nodes,
                'visited_nodes': visited_nodes,
                'next': 'search_node'
            })
            return state

    # Obtener los summaries de los child nodes
    summaries_text = ""
    for node_id in child_node_ids:
        node_info = node_attributes.get(node_id, {})
        summary = node_info.get('summary', '')
        node_name = node_info.get('name', '')
        node_type = node_info.get('type', '')
        summaries_text += f"Node ID: {node_id}\nName: {node_name}\nType: {node_type}\nSummary: {summary}\n\n"

    # Ejecutar la cadena con los summaries de los child nodes
    prompt_variables = {
        'user_query': user_input,
        'summaries_text': summaries_text
    }
    result = run_chain_search(prompt_variables)

    # Almacenar el resultado y los child_node_ids en el estado
    state.update({
        'action_result': result,
        'child_node_ids': child_node_ids,
        'next': 'handle_action'
    })

    return state

def handle_action(state: dict) -> dict:
    result = state.get('action_result', {})
    action = result.get('action')

    if action == ActionEnum.FOUND.value:
        state['next'] = 'handle_found'
    elif action == ActionEnum.PROCEED.value:
        state['next'] = 'handle_proceed'
    elif action == ActionEnum.NOT_FOUND.value:
        state['next'] = 'handle_not_found'
    else:
        print("Acción no reconocida. Terminando la búsqueda.")
        state.update({'next': 'final'})
    return state

def handle_found(state: dict) -> dict:
    result = state.get('action_result', {})
    node_id = result.get('node_id')
    parent_nodes = state.get('parent_nodes') or []
    current_node_ids = state.get('current_node_ids') or []
    visited_nodes = state.get('visited_nodes') or set()

    if node_id:
        node_info = node_attributes.get(node_id, {})
        if not node_info.get('final_node', False):
            # Añadir current_node_ids a parent_nodes
            parent_nodes.append(current_node_ids)
            state.update({
                'current_node_ids': [node_id],
                'parent_nodes': parent_nodes,
                'visited_nodes': visited_nodes,
                'next': 'search_node'
            })
        else:
            state.update({
                'found_node': node_info,
                'next': 'generate_response'
            })
    else:
        print("No se proporcionó 'node_id' en la acción 'found'.")
        state.update({'next': 'final'})

    return state

def handle_proceed(state: dict) -> dict:
    result = state.get('action_result', {})
    node_id = result.get('node_id')
    child_node_ids = state.get('child_node_ids', [])
    parent_nodes = state.get('parent_nodes') or []
    current_node_ids = state.get('current_node_ids') or []
    visited_nodes = state.get('visited_nodes') or set()

    if node_id and node_id in child_node_ids:
        parent_nodes.append(current_node_ids)
        state.update({
            'current_node_ids': [node_id],
            'parent_nodes': parent_nodes,
            'visited_nodes': visited_nodes,
            'next': 'search_node'
        })
    else:
        print("No se proporcionó un 'node_id' válido en la acción 'proceed'.")
        state.update({'next': 'final'})
    return state

def handle_not_found(state: dict) -> dict:
    current_node_ids = state.get('current_node_ids') or []
    incorrect_nodes = state.get('incorrect_nodes') or []
    parent_nodes = state.get('parent_nodes') or []
    visited_nodes = state.get('visited_nodes') or set()

    # Marcar los current_node_ids como incorrectos
    incorrect_nodes.extend(current_node_ids)
    state.update({'incorrect_nodes': incorrect_nodes})
    # Retroceder al nivel anterior
    if not parent_nodes:
        state.update({'next': 'final'})
    else:
        current_node_ids = parent_nodes.pop()
        state.update({
            'current_node_ids': current_node_ids,
            'parent_nodes': parent_nodes,
            'visited_nodes': visited_nodes,
            'next': 'search_node'
        })
    return state

def build_node_path(node_id):
    path = []
    current_id = node_id
    while True:
        node_info = node_attributes.get(current_id, {})
        node_name = node_info.get('name', '')
        path.insert(0, node_name)
        predecessors = list(G.predecessors(current_id))
        if not predecessors:
            break
        current_id = predecessors[0]
    return os.path.join(*path)

def generate_response(state: dict) -> dict:
    found_node = state.get('found_node', {})
    node_name = found_node.get('name', '')
    node_type = found_node.get('type', '')
    
    # Construir la ruta completa
    node_id = found_node.get('id', '')
    path = build_node_path(node_id)
    
    response = f"Encontré el código que buscas en '{node_name}' ({node_type}).\n\nId: {node_id}\n\nRuta completa: {path}"
    state.update({
        'response': response,
        'next': 'final'
    })
    return state

node_dict = {
    "search_node": search_node,
    "handle_action": handle_action,
    "handle_found": handle_found,
    "handle_proceed": handle_proceed,
    "handle_not_found": handle_not_found,
    "generate_response": generate_response
}

code_identification_graph = StateGraph(AgentState)

# Agregar nodos al flujo de trabajo
for name in node_dict:
    code_identification_graph.add_node(name, node_dict[name])

# Agregar transiciones condicionales
code_identification_graph.add_conditional_edges("search_node", lambda x: x["next"], {
    "handle_action": "handle_action",
    "final": END
})

code_identification_graph.add_conditional_edges("handle_action", lambda x: x["next"], {
    "handle_found": "handle_found",
    "handle_proceed": "handle_proceed",
    "handle_not_found": "handle_not_found",
    "final": END
})

code_identification_graph.add_conditional_edges("handle_found", lambda x: x["next"], {
    "search_node": "search_node",
    "generate_response": "generate_response",
    "final": END
})

code_identification_graph.add_conditional_edges("handle_proceed", lambda x: x["next"], {
    "search_node": "search_node",
    "final": END
})

code_identification_graph.add_conditional_edges("handle_not_found", lambda x: x["next"], {
    "search_node": "search_node",
    "final": END
})

code_identification_graph.add_conditional_edges("generate_response", lambda x: x["next"], {
    "final": END
})

# Establecer el punto de entrada y compilar el agente
code_identification_graph.set_entry_point('search_node')

config = RunnableConfig(recursion_limit=100)
code_identification_agent = code_identification_graph.compile()
