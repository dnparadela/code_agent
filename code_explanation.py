import json
import os
from typing import Optional, TypedDict, List, Tuple

from langchain_openai import AzureChatOpenAI
from langchain_core.runnables.config import RunnableConfig
from langgraph.graph import StateGraph, END
from langchain.prompts import ChatPromptTemplate

# Import the code_identification_agent from code_identification.py
from code_identification import code_identification_agent

class ExplainCodeState(TypedDict):
    user_query: str
    functionalities: List[str]
    current_functionality: Optional[str]
    explanations: List[str]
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
        'explanations': [],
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
        state['next'] = 'aggregate_explanations'
    return state

def invoke_code_identification(state: dict) -> dict:
    current_functionality = state['current_functionality']
    code_id_input_state = {'user_query': current_functionality}
    code_id_result = code_identification_agent.invoke(code_id_input_state)
    found_node = code_id_result.get('found_node')
    if found_node:
        state['found_node'] = found_node
        state['found_nodes'].append((current_functionality, found_node))
        state['next'] = 'generate_explanation'
    else:
        print(f"No se encontró código para la funcionalidad: {current_functionality}")
        state['found_node'] = None
        state['next'] = 'increment_index'
    return state

prompt_generate_explanation = ChatPromptTemplate.from_messages([
    ("system", """You are an assistant specializing in software development and code analysis.
        Your task is to provide detailed explanations of how specific functionalities are implemented in a codebase, based on the provided code snippets, summaries, and node information.

        When responding, you must thoroughly analyze the code and summary provided to produce a clear and comprehensive explanation of how the functionality works.

        **Specific Instructions**:
        1. Carefully read the functionality requested by the user to understand what needs to be explained.
        2. Review the node information, including the name, summary, and code, to gather all relevant details.
        3. Provide a step-by-step explanation of how the functionality is implemented, referencing specific parts of the code when necessary.
        4. Use clear and concise language suitable for a developer seeking to understand the implementation.
        5. Do not include any unrelated information or discuss functionalities not requested.

        Next, you will receive the functionality to explain and the associated node information."""),
    ("human", """Functionality to explain: "{functionality}"
        Node Name: {node_name}
        Summary: {node_summary}
        Code:{code}
        Remember to follow the instructions and provide a detailed explanation of how the functionality is implemented.""")])

def generate_explanation_for_node(found_node: dict, functionality: str) -> str:
    node_summary = found_node.get('summary', '')
    code = found_node.get('code', '')
    node_name = found_node.get('name', '')

    prompt = prompt_generate_explanation.format_prompt(
        functionality=functionality,
        node_name=node_name,
        node_summary=node_summary,
        code=code
    )
    messages = prompt.to_messages()
    response = model.invoke(messages)
    return response.content.strip()

def generate_explanation(state: dict) -> dict:
    found_node = state['found_node']
    current_functionality = state['current_functionality']
    explanation = generate_explanation_for_node(found_node, current_functionality)
    state['explanations'].append(explanation)
    state['next'] = 'increment_index'
    return state

def increment_index(state: dict) -> dict:
    state['index'] += 1
    state['next'] = 'process_functionality'
    return state

def aggregate_explanations(state: dict) -> dict:
    if state.get('multiple', False):
        state['next'] = 'generate_combined_explanation'
    else:
        explanations = state['explanations']
        final_response = explanations[0] if explanations else ''
        state['response'] = final_response
        state['next'] = 'end'
    return state

prompt_generate_combined_explanation = ChatPromptTemplate.from_messages([
    ("system", """You are an assistant specializing in software development and code analysis.
        Your task is to provide a comprehensive, step-by-step explanation of how multiple functionalities are implemented in a codebase, based on the provided code snippets, summaries, and node information.

        When responding, you must thoroughly analyze the code and summaries provided to produce a clear and cohesive explanation of how the functionalities work together.

        **Specific Instructions**:
        1. Carefully read the functionalities requested by the user to understand what needs to be explained.
        2. Review the node information for each functionality, including the name, summary, and code, to gather all relevant details.
        3. Provide a **step-by-step, unified explanation** of how these functionalities are implemented and how they relate to each other, referencing specific parts of the code when necessary.
        4. Use clear and concise language suitable for a developer seeking to understand the implementation.
        5. Do not include any unrelated information or discuss functionalities not requested.

        Next, you will receive the functionalities to explain and the associated node information."""),
    ("human", """Functionalities to explain: {functionalities}
        Node Information: {nodes_info}
        Remember to follow the instructions and provide a **detailed combined explanation** of how the functionalities are implemented.""")
])

def generate_combined_explanation(state: dict) -> dict:
    functionalities = state['functionalities']
    found_nodes = state['found_nodes']
    
    functionalities_text = ', '.join(functionalities)
    nodes_info = ''
    for func, node in found_nodes:
        node_summary = node.get('summary', '')
        code = node.get('code', '')
        node_name = node.get('name', '')
        nodes_info += f"Functionality: {func}\nNode Name: {node_name}\nSummary: {node_summary}\nCode:\n{code}\n\n"
    
    prompt = prompt_generate_combined_explanation.format_prompt(
        functionalities=functionalities_text,
        nodes_info=nodes_info
    )
    messages = prompt.to_messages()
    response = model.invoke(messages)
    state['response'] = response.content.strip()
    state['next'] = 'end'
    return state

node_dict_explain_code = {
    'parse_query': parse_query,
    'process_functionality': process_functionality,
    'invoke_code_identification': invoke_code_identification,
    'generate_explanation': generate_explanation,
    'increment_index': increment_index,
    'aggregate_explanations': aggregate_explanations,
    'generate_combined_explanation': generate_combined_explanation
}

explain_code_graph = StateGraph(ExplainCodeState)

for name in node_dict_explain_code:
    explain_code_graph.add_node(name, node_dict_explain_code[name])

explain_code_graph.add_conditional_edges('parse_query', lambda x: x['next'], {
    'process_functionality': 'process_functionality',
    'end': END
})

explain_code_graph.add_conditional_edges('process_functionality', lambda x: x['next'], {
    'invoke_code_identification': 'invoke_code_identification',
    'aggregate_explanations': 'aggregate_explanations'
})

explain_code_graph.add_conditional_edges('invoke_code_identification', lambda x: x['next'], {
    'generate_explanation': 'generate_explanation',
    'increment_index': 'increment_index'
})

explain_code_graph.add_conditional_edges('generate_explanation', lambda x: x['next'], {
    'increment_index': 'increment_index'
})

explain_code_graph.add_conditional_edges('increment_index', lambda x: x['next'], {
    'process_functionality': 'process_functionality'
})

explain_code_graph.add_conditional_edges('aggregate_explanations', lambda x: x['next'], {
    'generate_combined_explanation': 'generate_combined_explanation',
    'end': END
})

explain_code_graph.add_conditional_edges('generate_combined_explanation', lambda x: x['next'], {
    'end': END
})

explain_code_graph.set_entry_point('parse_query')

config = RunnableConfig(recursion_limit=70)
explain_code_agent = explain_code_graph.compile()
