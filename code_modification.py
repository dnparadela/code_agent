import json
import os
from typing import Optional, TypedDict, List, Tuple

from langchain_openai import AzureChatOpenAI
from langchain_core.runnables.config import RunnableConfig
from langgraph.graph import StateGraph, END
from langchain.prompts import ChatPromptTemplate

# Import the code_identification_agent from code_identification.py
from code_identification import code_identification_agent

class CodeModificationState(TypedDict):
    user_query: str
    functionalities: List[str]
    current_functionality: Optional[str]
    recommendations: List[str]
    index: int
    found_node: Optional[dict]
    found_nodes: List[Tuple[str, dict]]
    response: Optional[str]
    multiple: bool
    next: str

model = AzureChatOpenAI(
    deployment_name='gpt-4o-mini',
    model_name='gpt-4o-mini',
    azure_endpoint='https://vassopenaiswedencentral.openai.azure.com/',
    openai_api_version='2023-05-15',
    openai_api_key='4cafbe3155b046089ea1b4868066b1b6',
    openai_api_type='azure',
    temperature=0
)

prompt_extract = ChatPromptTemplate.from_messages([
    ("system", """You are an assistant specializing in code analysis and software project documentation.
        Your task is to extract the key functionalities that the user wants to be explained from their query.

        When responding, you must carefully analyze the user's query to identify all the specific functionalities or features they are interested in.
        Your goal is to produce a list of these functionalities, expressed as short phrases, which can be used to further explore and explain the codebase.

        **Specific Instructions**:
        1. Carefully read the user's query to understand exactly what functionalities they are asking about.
        2. Identify all functionalities, features, or components mentioned explicitly or implicitly in the query.
        3. Express each functionality as a short phrase (e.g., 'user registration', 'login process').
        4. Write only the name of the functionality, without adding additional words. For example, if you detect the user registration functionality, you should express it as 'user registration', not 'user registration functionality'.
        5. Provide the list of functionalities as bullet points, each on a new line.
        6. Do not include any additional text or explanations outside the list.
        7. If you cannot identify any functionalities, write 'No functionalities found.'

        Next, you will receive the user's query for analysis."""),
    ("human", """User's query: "{user_query}"
        Remember to follow the instructions and provide the list of functionalities as bullet points.""")])

def extract_functionalities(user_query: str) -> List[str]:
    prompt = prompt_extract.format_prompt(user_query=user_query)
    messages = prompt.to_messages()
    response = model.invoke(messages)
    content = response.content.strip()

    if 'No functionalities found' in content:
        return []

    functionalities = []
    lines = content.split('\n')
    for line in lines:
        line = line.strip('-•* \t')
        if line:
            functionalities.append(line)
    return functionalities

def parse_query(state: dict) -> dict:
    user_query = state['user_query']
    functionalities = extract_functionalities(user_query)
    state.update({
        'functionalities': functionalities,
        'index': 0,
        'recommendations': [],
        'found_nodes': []})
    
    if functionalities:
        if len(functionalities) > 1:
            state['multiple'] = True
        else:
            state['multiple'] = False
        state['next'] = 'process_functionality'
    else:
        print("No se encontraron funcionalidades en la consulta.")
        state['next'] = 'end'
    return state

def process_functionality(state: dict) -> dict:
    functionalities = state['functionalities']
    index = state['index']
    if index < len(functionalities):
        state['current_functionality'] = functionalities[index]
        state['next'] = 'invoke_code_identification'
    else:
        state['next'] = 'aggregate_recommendations'
    return state

def invoke_code_identification(state: dict) -> dict:
    current_functionality = state['current_functionality']
    code_id_input_state = {'user_query': current_functionality}
    code_id_result = code_identification_agent.invoke(code_id_input_state)
    found_node = code_id_result.get('found_node')
    if found_node:
        state['found_node'] = found_node
        state['found_nodes'].append((current_functionality, found_node))
        state['next'] = 'generate_recommendation'
    else:
        print(f"No se encontró código para la funcionalidad: {current_functionality}")
        state['found_node'] = None
        state['next'] = 'increment_index'
    return state

prompt_generate_recommendation = ChatPromptTemplate.from_messages([ 
    ("system", """You are an assistant specialized in software development and code analysis.
        Your task is to provide detailed recommendations on how to modify specific functionalities in a codebase, based on the provided code snippets, summaries, and node information.

        When responding, you must thoroughly analyze the provided code and summary to produce a clear and complete recommendation on how to implement the requested changes.

        **Specific Instructions**:
        1. Carefully read the functionality that the user wants to modify to understand what changes are required.
        2. Review the node information, including the name, summary, and code, to gather all relevant details.
        3. Provide a step-by-step recommendation on how to modify the functionality, referring to specific parts of the code when necessary.
        4. Use clear and concise language suitable for a developer looking to implement the changes.
        5. Do not include unrelated information or discuss functionalities not requested.

        Next, you will receive the functionality to modify and the associated node information."""),
    ("human", """Functionality to modify: "{functionality}"
        Node Name: {node_name}
        Summary: {node_summary}
        Code: {code}
        Remember to follow the instructions and provide a detailed recommendation on how to modify the functionality.""")])

def generate_recommendation_for_node(found_node: dict, functionality: str) -> str:
    node_summary = found_node.get('summary', '')
    code = found_node.get('code', '')
    node_name = found_node.get('name', '')

    prompt = prompt_generate_recommendation.format_prompt(
        functionality=functionality,
        node_name=node_name,
        node_summary=node_summary,
        code=code
    )
    messages = prompt.to_messages()
    response = model.invoke(messages)
    return response.content.strip()

def generate_recommendation(state: dict) -> dict:
    found_node = state['found_node']
    current_functionality = state['current_functionality']
    recommendation = generate_recommendation_for_node(found_node, current_functionality)
    state['recommendations'].append(recommendation)
    state['next'] = 'increment_index'
    return state

def increment_index(state: dict) -> dict:
    state['index'] += 1
    state['next'] = 'process_functionality'
    return state

def aggregate_recommendations(state: dict) -> dict:
    if state['multiple']:
        state['next'] = 'generate_combined_recommendation'
    else:
        state['response'] = state['recommendations'][0] if state['recommendations'] else "No se generó ninguna recomendación."
        state['next'] = 'end'
    return state

prompt_generate_combined_recommendation = ChatPromptTemplate.from_messages([ 
    ("system", """You are an assistant specialized in software development and code analysis.
        Your task is to provide a comprehensive, step-by-step recommendation on how to modify multiple functionalities in a codebase, based on the provided code snippets, summaries, and node information.

        When responding, you must thoroughly analyze the provided code and summaries to produce a clear and cohesive recommendation on how to implement the requested changes.

        **Specific Instructions**:
        1. Carefully read the functionalities that the user wants to modify to understand what changes are required.
        2. Review the node information for each functionality, including the name, summary, and code, to gather all relevant details.
        3. Provide a **unified, step-by-step recommendation** on how to modify these functionalities and how they relate to each other, referring to specific parts of the code when necessary.
        4. Use clear and concise language suitable for a developer looking to implement the changes.
        5. Do not include unrelated information or discuss functionalities not requested.

        Next, you will receive the functionalities to modify and the associated node information."""),
    ("human", """Functionalities to modify: {functionalities}
        Node Information: {nodes_info}
        Remember to follow the instructions and provide a **detailed combined recommendation** on how to modify the functionalities.""")
])

def generate_combined_recommendation(state: dict) -> dict:
    functionalities = state['functionalities']
    found_nodes = state['found_nodes']
    
    # Prepare the text of functionalities and nodes information
    functionalities_text = ', '.join(functionalities)
    nodes_info = ''
    for func, node in found_nodes:
        node_summary = node.get('summary', '')
        code = node.get('code', '')
        node_name = node.get('name', '')
        nodes_info += f"Functionality: {func}\nNode Name: {node_name}\nSummary: {node_summary}\nCode:\n{code}\n\n"
    
    # Generate the combined recommendation
    prompt = prompt_generate_combined_recommendation.format_prompt(
        functionalities=functionalities_text,
        nodes_info=nodes_info
    )
    messages = prompt.to_messages()
    response = model.invoke(messages)
    state['response'] = response.content.strip()
    state['next'] = 'end'
    return state

node_dict_code_modification = {
    'parse_query': parse_query,
    'process_functionality': process_functionality,
    'invoke_code_identification': invoke_code_identification,
    'generate_recommendation': generate_recommendation,
    'increment_index': increment_index,
    'aggregate_recommendations': aggregate_recommendations,
    'generate_combined_recommendation': generate_combined_recommendation
}

code_modification_graph = StateGraph(CodeModificationState)

for name in node_dict_code_modification:
    code_modification_graph.add_node(name, node_dict_code_modification[name])

code_modification_graph.add_conditional_edges('parse_query', lambda x: x['next'], {
    'process_functionality': 'process_functionality',
    'end': END
})

code_modification_graph.add_conditional_edges('process_functionality', lambda x: x['next'], {
    'invoke_code_identification': 'invoke_code_identification',
    'aggregate_recommendations': 'aggregate_recommendations'
})

code_modification_graph.add_conditional_edges('invoke_code_identification', lambda x: x['next'], {
    'generate_recommendation': 'generate_recommendation',
    'increment_index': 'increment_index'
})

code_modification_graph.add_conditional_edges('generate_recommendation', lambda x: x['next'], {
    'increment_index': 'increment_index'
})

code_modification_graph.add_conditional_edges('increment_index', lambda x: x['next'], {
    'process_functionality': 'process_functionality'
})

code_modification_graph.add_conditional_edges('aggregate_recommendations', lambda x: x['next'], {
    'generate_combined_recommendation': 'generate_combined_recommendation',
    'end': END
})

code_modification_graph.add_conditional_edges('generate_combined_recommendation', lambda x: x['next'], {
    'end': END
})

code_modification_graph.set_entry_point('parse_query')

config = RunnableConfig(recursion_limit=50)
code_modification_agent = code_modification_graph.compile()
